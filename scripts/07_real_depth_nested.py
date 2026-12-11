"""Real data: choose the depth window WITHOUT looking at test labels (nested cross-validation).

Outer loop: 3 folds of contiguous profile blocks (adjacent survey lines are 1.6 cm apart and strongly
correlated, so random splits would leak). Clean and object profiles are blocked separately so every
fold has both. Inner loop (outer-training profiles only): the clean training profiles are split into two
contiguous halves; for each candidate depth the AE is trained on one half and scored on the other half +
the training object profiles (and vice versa); the depth with the best inner profile-level ROC-AUC is
selected. The AE is then retrained on all clean training profiles at that depth and scores the outer
test profiles. Scores of all outer folds are pooled into one ROC-AUC per seed.

For reference the same outer folds are also evaluated at every FIXED depth (depth sweep, no selection).

  python scripts/07_real_depth_nested.py --device cuda --seeds 3
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from gprkan import preprocess as pp
from gprkan.config import *
from gprkan.data import load_real
from gprkan.train import train_ae
from gprkan.features import ae_outputs

ap = argparse.ArgumentParser()
ap.add_argument("--npy", default="data/20170621_deg0_HHVV.npy")
ap.add_argument("--depths", nargs="+", type=int, default=[32, 48, 64, 96, 128, 170])
ap.add_argument("--variant", default="A1")
ap.add_argument("--tvg-alpha", type=float, default=TVG_ALPHA)
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--folds", type=int, default=3)
ap.add_argument("--device", default="cpu")
ap.add_argument("--out", default="results/real_depth_nested")
a = ap.parse_args()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

x, gt, _ = load_real(a.npy)
xp_full, dead = pp.preprocess_profiles(x, a.tvg_alpha)
n = len(x)
clean, objs = np.flatnonzero(gt == 0), np.flatnonzero(gt == 1)
outer = [(np.concatenate([np.setdiff1d(clean, c), np.setdiff1d(objs, o)]), np.concatenate([c, o]))
         for c, o in zip(np.array_split(clean, a.folds), np.array_split(objs, a.folds))]
print("outer test blocks:", [te.tolist() for _, te in outer])


def scores(train_clean, test_idx, depth, seed):
    """Train AE on clean profiles `train_clean` at `depth`; return max patch A(x) per test profile."""
    xp = xp_full[:, :depth]
    H = int(np.ceil(depth / 16) * 16)
    scale = pp.fit_scale(xp[train_clean])

    def patches(idx):
        P, I, _ = pp.extract_patches(pp.pad_depth(pp.normalize(xp[idx], scale), H), dead[idx], REAL_PATCH_W, REAL_PATCH_STEP)
        return pp.make_channels(P, 1), idx[I]
    Ptr, _ = patches(train_clean)
    Pte, prof = patches(test_idx)
    ae = train_ae(Ptr, a.variant, 80, seed=seed, device=a.device)
    s = ae_outputs(ae, Pte, a.device)["score"]
    return np.array([s[prof == p].max() for p in test_idx])


rows, sel = [], []
for seed in range(a.seeds):
    pooled = {"nested": np.full(n, np.nan), **{d: np.full(n, np.nan) for d in a.depths}}
    for fi, (tr, te) in enumerate(outer):
        t0 = time.time()
        tr_clean, tr_obj = tr[gt[tr] == 0], tr[gt[tr] == 1]
        halves = np.array_split(tr_clean, 2)
        inner_auc = {}
        for d in a.depths:
            aucs = []
            for h in range(2):
                fit, held = halves[h], halves[1 - h]
                test = np.concatenate([held, tr_obj])
                aucs.append(roc_auc_score(gt[test], scores(fit, test, d, seed)))
            inner_auc[d] = float(np.mean(aucs))
        best = max(inner_auc, key=inner_auc.get)
        for d in a.depths:                                     # fixed-depth reference on the outer fold
            pooled[d][te] = scores(tr_clean, te, d, seed)
        pooled["nested"][te] = pooled[best][te]                # same model as the fixed run at the chosen depth
        sel.append(dict(seed=seed, fold=fi, chosen_depth=best, **{f"inner_auc_{d}": v for d, v in inner_auc.items()}))
        print(f"seed{seed} fold{fi}: inner AUC " + " ".join(f"{d}:{v:.3f}" for d, v in inner_auc.items())
              + f" -> depth {best}  ({time.time() - t0:.0f}s)", flush=True)
    for k, s in pooled.items():
        rows.append(dict(seed=seed, setting="nested (depth chosen in inner CV)" if k == "nested" else f"fixed depth {k}",
                         depth=np.nan if k == "nested" else k, auc_profile=roc_auc_score(gt, s)))

R, S = pd.DataFrame(rows), pd.DataFrame(sel)
R.to_csv(a.out + "_auc.csv", index=False); S.to_csv(a.out + "_selection.csv", index=False)
summ = R.groupby("setting", sort=False)["auc_profile"].agg(["mean", "std"]).round(3)
print("\n", summ.to_string()); print("\nchosen depths:", S.chosen_depth.value_counts().to_dict())
summ.to_csv(a.out + "_summary.csv")

fixed = R[R.depth.notna()].groupby("depth")["auc_profile"].agg(["mean", "std"])
nest = R[R.depth.isna()]["auc_profile"]
fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.errorbar(fixed.index, fixed["mean"], yerr=fixed["std"], fmt="-o", capsize=3, label="fixed depth window")
ax.axhspan(nest.mean() - nest.std(), nest.mean() + nest.std(), color="C1", alpha=0.2)
ax.axhline(nest.mean(), color="C1", label=f"nested CV choice ({nest.mean():.3f})")
ax.axhline(0.5, color="gray", lw=0.6)
ax.set_xlabel("depth window, samples"); ax.set_ylabel("profile-level ROC-AUC"); ax.legend(fontsize=8)
fig.tight_layout(); os.makedirs("results/figures", exist_ok=True)
fig.savefig("results/figures/real_depth_nested.png", dpi=150)
print("saved results/figures/real_depth_nested.png")
