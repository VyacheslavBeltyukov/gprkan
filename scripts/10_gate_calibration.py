"""Why does the AE gate fail on an unseen soil? Anomaly-score scale shift and per-site threshold calibration (LOSO).

Reproduces the gate of 02_classify_mines.py --protocol loso exactly (same patches, same split of clean training
scenes, same seeds, same AE training), then for every held-out soil:
  * transferred threshold T (95 % quantile of A on held-out clean scenes of the five TRAINING soils):
    false-alarm rate and detection recall on the test soil (as in the paper);
  * scale shift: median / 95 % quantile of A on clean patches of the test soil, divided by T;
  * site calibration: T_site = 95 % quantile of A on the clean patches of n_cal clean B-scans of the TEST soil
    (no labels of objects are used); these scenes are removed from the evaluation; repeated over random draws.
Also dumps all per-patch scores for the distribution figure.

  python scripts/10_gate_calibration.py --device cuda --seeds 3
Writes results/gate_calibration/{rows.csv,summary.csv,scores.csv}.
"""
import argparse, os, sys
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gprkan import preprocess as pp
from gprkan.config import *
from gprkan.data import load_synth, label_synth_patches
from gprkan.models import DualAutoencoder
from gprkan.train import train_ae
from gprkan.features import ae_outputs

ap = argparse.ArgumentParser()
ap.add_argument("--synth", default="data/synth")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--variant", default="A1")
ap.add_argument("--epochs-ae", type=int, default=60)
ap.add_argument("--gate-fpr", type=float, default=0.05)
ap.add_argument("--n-cal", nargs="+", type=int, default=[1, 2, 3])
ap.add_argument("--draws", type=int, default=20)
ap.add_argument("--device", default="cpu")
ap.add_argument("--out", default="results/gate_calibration")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
cache = os.path.join(a.out, "ae_cache"); os.makedirs(cache, exist_ok=True)

CLASSES = ["clean"] + DEFAULT_MINE_CLASSES
D = load_synth(a.synth)
keep = np.isin(D["cls"], CLASSES)
x_all, soil, cls, cx = D["x"][keep], D["soil"][keep], D["cls"][keep], D["cx"][keep]
xp, dead = pp.preprocess_profiles(x_all, TVG_ALPHA)
H = int(np.ceil(xp.shape[1] / 16) * 16)
P, prof, start = pp.extract_patches(xp, dead, SYNTH_PATCH_W, SYNTH_PATCH_STEP)
P = pp.pad_depth(P, H)
y = label_synth_patches(prof, start, SYNTH_PATCH_W, cls, cx, CLASSES)
ok = y >= 0
P, prof, y = P[ok], prof[ok], y[ok]
folds = [(np.flatnonzero(soil != s["id"]), np.flatnonzero(soil == s["id"])) for s in SOILS if (soil == s["id"]).any()]


def chans(p, scale):
    return pp.make_channels(pp.normalize(p, scale), 1)


def far_rec(score, yy, thr):
    c = yy == 0
    return float((score[c] > thr).mean()), float((score[~c] > thr).mean())


rows, dumps = [], []
for seed in range(a.seeds):
    for fi, (ptr, pte) in enumerate(folds):
        rng = np.random.RandomState(seed * 100 + fi)            # identical to 02_classify_mines.py
        clean_scenes = np.array([p for p in ptr if cls[p] == "clean"])
        rng.shuffle(clean_scenes)
        nv = max(1, int(0.2 * len(clean_scenes)))
        val_sc, ae_sc = clean_scenes[:nv], clean_scenes[nv:]
        scale = pp.fit_scale(P[np.isin(prof, ae_sc)])
        A_tr = chans(P[np.isin(prof, ae_sc) & (y == 0)], scale)
        A_val = chans(P[np.isin(prof, val_sc) & (y == 0)], scale)
        ck = os.path.join(cache, f"loso_{a.variant}_e{a.epochs_ae}_s{seed}_f{fi}.pt")
        if os.path.exists(ck):
            ae = DualAutoencoder(a.variant, 1).to(a.device); ae.load_state_dict(torch.load(ck, map_location=a.device))
        else:
            ae = train_ae(A_tr, a.variant, a.epochs_ae, seed=seed, device=a.device); torch.save(ae.state_dict(), ck)
        T = float(np.quantile(ae_outputs(ae, A_val, a.device)["score"], 1 - a.gate_fpr))
        m_te = np.isin(prof, pte)
        s_te = ae_outputs(ae, chans(P[m_te], scale), a.device)["score"]
        y_te, pr_te = y[m_te], prof[m_te]
        s_val = ae_outputs(ae, A_val, a.device)["score"]
        sname = SOILS[int(soil[pte[0]])]["name"]
        for v in s_val:
            dumps.append(dict(seed=seed, test_soil=sname, group="train_clean_val", score=v / T))
        for v, yy in zip(s_te, y_te):
            dumps.append(dict(seed=seed, test_soil=sname, group="test_" + CLASSES[yy], score=v / T))
        far, rec = far_rec(s_te, y_te, T)
        cl = s_te[y_te == 0]
        rows.append(dict(seed=seed, test_soil=sname, method="transferred", n_cal=0, draw=0,
                         gate_auc=roc_auc_score(y_te > 0, s_te), thr_ratio=1.0, false_alarm=far, recall=rec,
                         clean_median_over_T=float(np.median(cl) / T), clean_q95_over_T=float(np.quantile(cl, .95) / T)))
        test_clean_sc = np.array([p for p in pte if cls[p] == "clean"])
        r2 = np.random.RandomState(1000 + seed * 100 + fi)
        for n in a.n_cal:
            for d in range(a.draws):
                cal = r2.choice(test_clean_sc, n, replace=False)
                mc = np.isin(pr_te, cal)
                Ts = float(np.quantile(s_te[mc], 1 - a.gate_fpr))
                far, rec = far_rec(s_te[~mc], y_te[~mc], Ts)
                rows.append(dict(seed=seed, test_soil=sname, method="site_calibrated", n_cal=n, draw=d,
                                 thr_ratio=Ts / T, false_alarm=far, recall=rec))
        print(f"seed{seed} {sname:12s} T-transfer: FA={rows[-1 - a.draws * len(a.n_cal)]['false_alarm']:.3f} "
              f"rec={rows[-1 - a.draws * len(a.n_cal)]['recall']:.3f} | site(n={a.n_cal[-1]}): FA={far:.3f} rec={rec:.3f}",
              flush=True)

R = pd.DataFrame(rows)
R.to_csv(os.path.join(a.out, "rows.csv"), index=False)
pd.DataFrame(dumps).to_csv(os.path.join(a.out, "scores.csv"), index=False)
S = (R.groupby(["test_soil", "method", "n_cal"])[["gate_auc", "thr_ratio", "false_alarm", "recall",
                                                  "clean_median_over_T", "clean_q95_over_T"]].mean().round(3))
S.to_csv(os.path.join(a.out, "summary.csv"))
pd.set_option("display.width", 200)
print(S.to_string())
print(R.groupby(["method", "n_cal"])[["false_alarm", "recall"]].mean().round(3).to_string())
