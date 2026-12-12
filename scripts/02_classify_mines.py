"""Stage 1 + Stage 2 on SYNTHETIC B-scans: AE gate (clean vs anomaly) + classifier of anomaly type.

Compared systems (same data, same gate, same folds, same seeds):
  AE+KAN   (proposed)        AE+MLP (parameter-matched)      AE+SVM (RBF)      AE+RF
  CNN-e2e  (no AE, one network classifies raw patches into clean / clutter / mine types)

Protocols: --protocol kfold  : profile-grouped stratified K-fold (patches of one B-scan never split)
           --protocol loso   : leave-one-soil-out (generalisation to an unseen soil)

  python scripts/02_classify_mines.py --synth data/synth --protocol kfold --seeds 3
"""
import argparse, os, sys, time, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd, torch
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from gprkan import preprocess as pp
from gprkan.config import *
from gprkan.data import load_synth, label_synth_patches, group_kfold
from gprkan.train import train_ae, train_classifier, predict
from gprkan.features import ae_outputs, feature_matrix, Standardizer
from gprkan.models import KAN, matched_mlp, SmallCNN, HybridCNN, DualAutoencoder, count_params
from gprkan.efficiency import flops, latency_ms

ap = argparse.ArgumentParser()
ap.add_argument("--synth", default="data/synth")
ap.add_argument("--protocol", default="kfold", choices=["kfold", "loso"])
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--variant", default="A1")
ap.add_argument("--channels", type=int, default=1, choices=[1, 3])
ap.add_argument("--with-m14", action="store_true")
ap.add_argument("--epochs-ae", type=int, default=60)
ap.add_argument("--epochs-clf", type=int, default=150)
ap.add_argument("--epochs-cnn", type=int, default=40)
ap.add_argument("--gate-fpr", type=float, default=0.05, help="target false-alarm rate of the AE gate on held-out clean patches")
ap.add_argument("--kan-hidden", type=int, default=16)
ap.add_argument("--out", default="results/classify")
ap.add_argument("--device", default="cpu")
ap.add_argument("--tvg-alpha", type=float, default=TVG_ALPHA, help="0 disables the time-varying gain")
ap.add_argument("--depth-max", type=int, default=DEPTH_SAMPLES, help="keep only the first N depth samples")
ap.add_argument("--hybrid", action="store_true",
                help="also run CNN+KAN hybrids (end-to-end and behind the AE gate) with MLP / linear heads")
ap.add_argument("--kan-grid", type=int, default=10, help="KAN spline grid intervals (CNN+KAN hybrids)")
ap.add_argument("--lr-cnn", type=float, default=2e-3, help="learning rate of the CNN / CNN+head models")
ap.add_argument("--batch-clf", type=int, default=128, help="batch size of the CNN / CNN+head models")
ap.add_argument("--batch-ae", type=int, default=64, help="batch size of the autoencoder (at least 3000 steps either way)")
ap.add_argument("--ae-cache", default=None,
                help="folder to store / reuse trained AEs (key: data settings, variant, protocol, seed, fold); "
                     "the AE does not depend on classifier hyperparameters, so sensitivity runs can share it")
ap.add_argument("--two-stage-only", action="store_true",
                help="train only the AE gate and AEgate+CNN+KAN/MLP (hyperparameter sensitivity runs)")
a = ap.parse_args()
if a.two_stage_only:
    a.hybrid = True
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

OBJ = DEFAULT_MINE_CLASSES + (["M14"] if a.with_m14 else [])
CLASSES = ["clean"] + OBJ                      # label ids 0..K ; stage-2 label = id-1
K = len(OBJ)

D = load_synth(a.synth)
keep = np.isin(D["cls"], CLASSES)
print("sources:", set(D["source"]), "| scenes kept", keep.sum(), "of", len(keep))
if {"dummy", "fake"} & set(D["source"]):
    print("!! WARNING: dummy (non-physical) test data - pipeline test only, do not report these numbers !!")
x_all, soil, cls, cx = D["x"][keep], D["soil"][keep], D["cls"][keep], D["cx"][keep]
xp, dead = pp.preprocess_profiles(x_all, a.tvg_alpha)
xp = xp[:, :a.depth_max]
H = int(np.ceil(xp.shape[1] / 16) * 16)                   # AE needs depth divisible by 16
P, prof, start = pp.extract_patches(xp, dead, SYNTH_PATCH_W, SYNTH_PATCH_STEP)
P = pp.pad_depth(P, H)                         # (M,H,W)
y = label_synth_patches(prof, start, SYNTH_PATCH_W, cls, cx, CLASSES)
ok = y >= 0
P, prof, start, y = P[ok], prof[ok], start[ok], y[ok]
print("patches", len(P), "class counts", dict(zip(CLASSES, np.bincount(y, minlength=len(CLASSES)))))

n_prof = len(x_all)
prof_cls = np.array([CLASSES.index(c) for c in cls])
if a.protocol == "kfold":
    folds = group_kfold(np.arange(n_prof), a.folds, seed=0, stratify=prof_cls * 10 + soil)
    prof_folds = [(tr, te) for tr, te in folds]
else:
    prof_folds = [(np.flatnonzero(soil != s["id"]), np.flatnonzero(soil == s["id"])) for s in SOILS
                  if (soil == s["id"]).any()]


def make_channels(p, scale):
    return pp.make_channels(pp.normalize(p, scale), a.channels)


def pipeline_metrics(y_true, y_pred, gate_score, soil_te):
    f1 = f1_score(y_true, y_pred, average="macro", labels=list(range(K + 1)), zero_division=0)
    clean = y_true == 0
    far = float((y_pred[clean] != 0).mean()) if clean.any() else np.nan
    rec = float((y_pred[~clean] != 0).mean())
    type_acc = float((y_pred[~clean] == y_true[~clean]).mean())
    per = {f"f1_{CLASSES[c]}": f1_score(y_true == c, y_pred == c, zero_division=0) for c in range(K + 1)}
    return dict(macro_f1=f1, false_alarm=far, detection_recall=rec, type_acc_on_objects=type_acc, **per)


rows, soil_rows, conf = [], [], {}
for seed in range(a.seeds):
    for fi, (ptr, pte) in enumerate(prof_folds):
        t0 = time.time()
        m_tr, m_te = np.isin(prof, ptr), np.isin(prof, pte)
        Ptr, ytr, Pte, yte = P[m_tr], y[m_tr], P[m_te], y[m_te]
        soil_te = soil[prof[m_te]]
        # --- AE only on clean training scenes; 20 % of clean training scenes held out to set the gate threshold
        rng = np.random.RandomState(seed * 100 + fi)
        clean_scenes = np.array([p for p in ptr if cls[p] == "clean"])
        rng.shuffle(clean_scenes)
        nv = max(1, int(0.2 * len(clean_scenes)))
        val_sc, ae_sc = clean_scenes[:nv], clean_scenes[nv:]
        scale = pp.fit_scale(P[np.isin(prof, ae_sc)])
        A_tr = make_channels(P[np.isin(prof, ae_sc) & (y == 0)], scale)
        A_val = make_channels(P[np.isin(prof, val_sc) & (y == 0)], scale)
        Xtr_all, Xte_all = make_channels(Ptr, scale), make_channels(Pte, scale)
        ck = None
        if a.ae_cache:
            os.makedirs(a.ae_cache, exist_ok=True)
            ck = os.path.join(a.ae_cache, f"{os.path.basename(os.path.normpath(a.synth))}_{a.protocol}{a.folds}_"
                              f"{a.variant}_c{a.channels}_t{a.tvg_alpha}_d{a.depth_max}_e{a.epochs_ae}"
                              f"{'' if a.batch_ae == 64 else f'_b{a.batch_ae}'}_s{seed}_f{fi}.pt")
        if ck and os.path.exists(ck):
            ae = DualAutoencoder(a.variant, a.channels).to(a.device)
            ae.load_state_dict(torch.load(ck, map_location=a.device)); ae.eval()
        else:
            ae = train_ae(A_tr, a.variant, a.epochs_ae, batch=a.batch_ae, seed=seed, device=a.device)
            if ck:
                torch.save(ae.state_dict(), ck)
        o_val = ae_outputs(ae, A_val, a.device)
        thr = float(np.quantile(o_val["score"], 1 - a.gate_fpr))
        o_tr, o_te = ae_outputs(ae, Xtr_all, a.device), ae_outputs(ae, Xte_all, a.device)
        Ftr, Fte = feature_matrix(o_tr), feature_matrix(o_te)
        gate_te = o_te["score"] > thr
        auc_gate = roc_auc_score(yte > 0, o_te["score"]) if len(set(yte > 0)) == 2 else np.nan
        # --- stage-2 training data: object patches of the training scenes
        obj = ytr > 0
        sc = Standardizer().fit(Ftr[obj])
        Xo, yo = sc(Ftr[obj]), ytr[obj] - 1
        Xte_f = sc(Fte)
        fdim = Xo.shape[1]
        stage2, e2e = {}, {}
        if not a.two_stage_only:
            models = {}
            kan = KAN([fdim, a.kan_hidden, K]); n_kan = count_params(kan)
            models["AE+KAN"] = train_classifier(kan, Xo, yo, a.epochs_clf, lr=5e-3, seed=seed, device=a.device)
            mlp = matched_mlp(fdim, K, n_kan)
            models["AE+MLP"] = train_classifier(mlp, Xo, yo, a.epochs_clf, lr=2e-3, seed=seed, device=a.device)
            svm = SVC(C=10, gamma="scale", class_weight="balanced").fit(Xo, yo)
            rf = RandomForestClassifier(300, class_weight="balanced", random_state=seed, n_jobs=-1).fit(Xo, yo)
            stage2 = {n: np.argmax(predict(m, Xte_f, a.device), 1) for n, m in models.items()}
            stage2["AE+SVM"], stage2["AE+RF"] = svm.predict(Xte_f), rf.predict(Xte_f)
            # --- end-to-end CNN baseline on raw patches (clean + objects, K+1 classes)
            cnn = SmallCNN(Xtr_all.shape[1], K + 1)
            cnn = train_classifier(cnn, Xtr_all, ytr, a.epochs_cnn, lr=a.lr_cnn, batch=a.batch_clf, seed=seed, device=a.device)
            e2e["CNN-e2e"] = np.argmax(predict(cnn, Xte_all, a.device), 1)
        hyb = dict(kan_hidden=a.kan_hidden, grid_size=a.kan_grid)
        clf = dict(lr=a.lr_cnn, batch=a.batch_clf, seed=seed, device=a.device)
        if a.hybrid and not a.two_stage_only:
            # end-to-end hybrids: raw patch -> CNN features -> head (clean + K object classes)
            for h in ("kan", "mlp", "linear"):
                hm = HybridCNN(Xtr_all.shape[1], K + 1, head=h, **hyb)
                hm = train_classifier(hm, Xtr_all, ytr, a.epochs_cnn, **clf)
                e2e[f"CNN+{h.upper()}"] = np.argmax(predict(hm, Xte_all, a.device), 1)
        if a.hybrid:
            # two-stage hybrids: AE gate decides clean / anomaly, CNN+head classifies the anomaly type
            for h in ("kan", "mlp"):
                hm = HybridCNN(Xtr_all.shape[1], K, head=h, **hyb)
                hm = train_classifier(hm, Xtr_all[obj], ytr[obj] - 1, a.epochs_cnn, **clf)
                stage2[f"AEgate+CNN+{h.upper()}"] = np.argmax(predict(hm, Xte_all, a.device), 1)
        preds = {n: np.where(gate_te, s2 + 1, 0) for n, s2 in stage2.items()}
        preds.update(e2e)
        for name, yp in preds.items():
            m = pipeline_metrics(yte, yp, o_te["score"], soil_te)
            ob = yte > 0                                      # stage-2 in isolation (oracle gate)
            if name in stage2:
                s2 = stage2[name][ob]
                m["oracle_macro_f1"] = f1_score(yte[ob] - 1, s2, average="macro", labels=list(range(K)), zero_division=0)
            else:
                yo_ = np.where(e2e[name][ob] == 0, -1, e2e[name][ob] - 1)
                m["oracle_macro_f1"] = f1_score(yte[ob] - 1, yo_, average="macro", labels=list(range(K)), zero_division=0)
            rows.append(dict(model=name, seed=seed, fold=fi, protocol=a.protocol, gate_auc=auc_gate, gate_thr=thr, **m))
            for s in np.unique(soil_te):
                mm = soil_te == s
                soil_rows.append(dict(model=name, seed=seed, fold=fi, soil=SOIL_NAMES[s],
                                      macro_f1=f1_score(yte[mm], yp[mm], average="macro", labels=list(range(K + 1)), zero_division=0),
                                      false_alarm=float((yp[mm & (yte == 0)] != 0).mean()) if (mm & (yte == 0)).any() else np.nan,
                                      detection_recall=float((yp[mm & (yte > 0)] != 0).mean()) if (mm & (yte > 0)).any() else np.nan))
            conf[name] = conf.get(name, 0) + confusion_matrix(yte, yp, labels=list(range(K + 1)))
        print(f"seed{seed} fold{fi}: " + "  ".join(f"{r['model']}={r['macro_f1']:.3f}" for r in rows[-len(preds):]) + f"  ({time.time()-t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(a.out + "_rows.csv", index=False)

df, ds = pd.DataFrame(rows), pd.DataFrame(soil_rows)
df.to_csv(a.out + "_rows.csv", index=False); ds.to_csv(a.out + "_by_soil.csv", index=False)
cols = ["macro_f1", "oracle_macro_f1", "false_alarm", "detection_recall", "type_acc_on_objects"]
summ = df.groupby("model")[cols].agg(["mean", "std"]).round(3)
print("\n=== overall (mean/std over folds x seeds) ===\n", summ.to_string())
summ.to_csv(a.out + "_summary.csv")
by_soil = ds.groupby(["soil", "model"])[["macro_f1", "false_alarm", "detection_recall"]].mean().round(3)
by_soil.to_csv(a.out + "_by_soil_summary.csv")
print("\n=== by soil (macro-F1) ===\n", by_soil["macro_f1"].unstack("model").to_string())
for n, c in conf.items():
    pd.DataFrame(c, index=[f"true_{c_}" for c_ in CLASSES], columns=[f"pred_{c_}" for c_ in CLASSES]).to_csv(f"{a.out}_confusion_{n.replace('+','_')}.csv")

if a.two_stage_only:
    sys.exit(0)

# --- efficiency table (single patch, CPU, 1 thread)
ex1 = torch.zeros(1, a.channels, H, SYNTH_PATCH_W)
ae_m = DualAutoencoder(a.variant, a.channels); fe = torch.zeros(1, fdim)
eff = []
for name, m, e in (("AE (dual-pass)", ae_m, ex1), ("KAN head", kan, fe), ("MLP head (matched)", mlp, fe), ("CNN-e2e", cnn, ex1)):
    eff.append(dict(block=name, params=count_params(m), flops=int(flops(m, e)), latency_ms=latency_ms(m, e)))
eff = pd.DataFrame(eff)
eff.loc[len(eff)] = dict(block="AE+KAN total", params=eff.params[0] + eff.params[1], flops=eff.flops[0] + eff.flops[1], latency_ms=eff.latency_ms[0] + eff.latency_ms[1])
eff.loc[len(eff)] = dict(block="AE+MLP total", params=eff.params[0] + eff.params[2], flops=eff.flops[0] + eff.flops[2], latency_ms=eff.latency_ms[0] + eff.latency_ms[2])
if a.hybrid:
    for h in ("kan", "mlp"):
        m = HybridCNN(a.channels, K, head=h, kan_hidden=a.kan_hidden, grid_size=a.kan_grid)
        r = dict(block=f"CNN+{h.upper()} (stage 2)", params=count_params(m), flops=int(flops(m, ex1)), latency_ms=latency_ms(m, ex1))
        eff.loc[len(eff)] = r
        eff.loc[len(eff)] = dict(block=f"AEgate+CNN+{h.upper()} total", params=eff.params[0] + r["params"],
                                 flops=eff.flops[0] + r["flops"], latency_ms=eff.latency_ms[0] + r["latency_ms"])
eff.to_csv(a.out + "_efficiency.csv", index=False)
print("\n=== efficiency ===\n", eff.to_string())
