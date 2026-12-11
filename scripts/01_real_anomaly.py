"""Stage 1 on REAL data: can the dual autoencoder trained only on clean soil flag profiles with objects?

Protocol (no leakage): the 12 clean profiles are split into 2 contiguous blocks (cross-fitting).
For each fold the AE is trained on clean patches of ONE block, then scores (a) the held-out clean
block and (b) every object profile. A clean profile therefore always gets a score from a model that
never saw it. Object-profile scores are averaged over the two models.
Labels are per PROFILE (weak) -> main metric is profile-level ROC-AUC (max patch score per profile).

Usage:  python scripts/01_real_anomaly.py --npy data/20170621_deg0_HHVV.npy
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.decomposition import PCA
from gprkan import preprocess as pp
from gprkan.config import *
from gprkan.data import load_real
from gprkan.train import train_ae
from gprkan.features import ae_outputs
from gprkan.models import DualAutoencoder, count_params
from gprkan.efficiency import flops, latency_ms

ap = argparse.ArgumentParser()
ap.add_argument("--npy", default="data/20170621_deg0_HHVV.npy")
ap.add_argument("--variants", nargs="+", default=["A1", "A2", "A3"])
ap.add_argument("--channels", type=int, default=1, choices=[1, 3])
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--epochs", type=int, default=80)
ap.add_argument("--out", default="results/real_anomaly.csv")
ap.add_argument("--device", default="cpu")
ap.add_argument("--tvg-alpha", type=float, default=TVG_ALPHA, help="0 disables the time-varying gain")
ap.add_argument("--depth-max", type=int, default=DEPTH_SAMPLES,
                help="keep only the first N depth samples (objects are shallow, deep soil clutter dominates)")
a = ap.parse_args()
os.makedirs(os.path.dirname(a.out), exist_ok=True)

x, gt, param = load_real(a.npy)
print("profiles", x.shape, "clean", (gt == 0).sum(), "with objects", (gt == 1).sum())
xp, dead = pp.preprocess_profiles(x, a.tvg_alpha)
xp = xp[:, :a.depth_max]
H = int(np.ceil(xp.shape[1] / 16) * 16)                   # AE needs depth divisible by 16
print(f"TVG alpha {a.tvg_alpha}, depth samples {xp.shape[1]} -> patch height {H}")
clean_idx = np.flatnonzero(gt == 0)
blocks = [clean_idx[: len(clean_idx) // 2], clean_idx[len(clean_idx) // 2:]]
print("clean blocks:", [b.tolist() for b in blocks])


def patchify(idx, scale):
    xs = pp.pad_depth(pp.normalize(xp[idx], scale), H)
    P, I, S = pp.extract_patches(xs, dead[idx], REAL_PATCH_W, REAL_PATCH_STEP)
    return pp.make_channels(P, a.channels), idx[I]          # map back to global profile index


def profile_max(scores, prof, n):
    out = np.full(n, np.nan)
    for p in np.unique(prof):
        out[p] = scores[prof == p].max()
    return out


def evaluate(name, variant, seed, prof_score, patch_score, patch_prof, extra):
    pos = gt == 1
    valid = ~np.isnan(prof_score)
    y, s = gt[valid], prof_score[valid]
    auc = roc_auc_score(y, s); apr = average_precision_score(y, s)
    fpr, tpr, _ = roc_curve(y, s)
    tpr5 = float(np.interp(0.05, fpr, tpr)) if len(fpr) > 1 else np.nan
    pl = gt[patch_prof]
    pauc = roc_auc_score(pl, patch_score)
    return dict(method=name, variant=variant, seed=seed, auc_profile=auc, ap_profile=apr,
                tpr_at_fpr5=tpr5, auc_patch_weak=pauc, **extra)


rows = []
n = len(x)
for variant in a.variants:
    for seed in range(a.seeds):
        t0 = time.time()
        sc_z = np.zeros((2, n)) * np.nan; sc_r = np.zeros((2, n)) * np.nan
        sc_pca = np.zeros((2, n)) * np.nan; sc_en = np.zeros((2, n)) * np.nan
        patch_store = {k: [] for k in ("z", "r", "pca", "en", "prof")}
        for f in range(2):
            train_prof, held_prof = blocks[f], blocks[1 - f]
            scale = pp.fit_scale(xp[train_prof])
            Ptr, _ = patchify(train_prof, scale)
            test_prof = np.concatenate([held_prof, np.flatnonzero(gt == 1)])
            Pte, prof_te = patchify(test_prof, scale)
            ae = train_ae(Ptr, variant, a.epochs, seed=seed, device=a.device)
            o = ae_outputs(ae, Pte, a.device)
            pca = PCA(n_components=min(20, len(Ptr) - 1), random_state=seed).fit(Ptr[:, 0].reshape(len(Ptr), -1))
            flat = Pte[:, 0].reshape(len(Pte), -1)
            pca_err = ((flat - pca.inverse_transform(pca.transform(flat))) ** 2).mean(1)
            energy = np.abs(Pte[:, 0]).mean((1, 2))
            sc_z[f] = profile_max(o["score"], prof_te, n); sc_r[f] = profile_max(o["recon"], prof_te, n)
            sc_pca[f] = profile_max(pca_err, prof_te, n); sc_en[f] = profile_max(energy, prof_te, n)
            for k, v in (("z", o["score"]), ("r", o["recon"]), ("pca", pca_err), ("en", energy)):
                patch_store[k].append(v)
            patch_store["prof"].append(prof_te)
        # object profiles: mean over both folds; clean profiles: the single fold in which they were held out
        def combine(sc):
            return np.nanmean(sc, axis=0)
        prof = np.concatenate(patch_store["prof"])
        ae_info = DualAutoencoder(variant, a.channels)
        ex = torch.zeros(1, a.channels, H, REAL_PATCH_W)
        extra = dict(params=count_params(ae_info), flops=flops(ae_info, ex), latency_ms=latency_ms(ae_info, ex, runs=50))
        for name, sc, key in (("AE dual: z-drift A(x)", sc_z, "z"), ("AE: recon MSE", sc_r, "r"),
                              ("PCA recon error", sc_pca, "pca"), ("Energy (mean |x|)", sc_en, "en")):
            ps = np.concatenate(patch_store[key])
            rows.append(evaluate(name, variant, seed, combine(sc), ps, prof, extra if key in ("z", "r") else {}))
        print(f"{variant} seed{seed}: " + "  ".join(f"{r['method']}={r['auc_profile']:.3f}" for r in rows[-4:]) + f"  ({time.time()-t0:.0f}s)")
        pd.DataFrame(rows).to_csv(a.out, index=False)

df = pd.DataFrame(rows)
summ = df.groupby(["method", "variant"])[["auc_profile", "ap_profile", "tpr_at_fpr5", "auc_patch_weak"]].agg(["mean", "std"]).round(3)
print(summ.to_string())
summ.to_csv(a.out.replace(".csv", "_summary.csv"))
