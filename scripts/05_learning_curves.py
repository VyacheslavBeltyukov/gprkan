"""Learning curves (loss per epoch) for the models of the article, on the same splits as 02_classify_mines.py.

Synthetic data, k-fold folds of seed 0:
  * dual AE: train loss on clean training patches, validation loss on held-out clean scenes (the gate set);
  * stage-2 CNN+KAN and CNN+MLP: train / held-out-fold loss and accuracy on object patches.
Real data: dual AE on the clean profiles of block 0, validation = clean profiles of block 1.

  python scripts/05_learning_curves.py --device cuda
Writes results/curves/*.csv and results/figures/learning_curves.png.
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gprkan import preprocess as pp
from gprkan.config import *
from gprkan.data import load_synth, load_real, label_synth_patches, group_kfold
from gprkan.train import train_ae, train_classifier
from gprkan.models import HybridCNN

ap = argparse.ArgumentParser()
ap.add_argument("--synth", default="data/synth")
ap.add_argument("--npy", default="data/20170621_deg0_HHVV.npy")
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--variant", default="A1")
ap.add_argument("--epochs-cnn", type=int, default=40)
ap.add_argument("--real-depth-max", type=int, default=64)
ap.add_argument("--device", default="cpu")
ap.add_argument("--out", default="results/curves")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
os.makedirs("results/figures", exist_ok=True)
seed = 0

# ---------------- synthetic: same preprocessing / folds as 02_classify_mines.py (defaults)
CLASSES = ["clean"] + DEFAULT_MINE_CLASSES
K = len(CLASSES) - 1
D = load_synth(a.synth)
keep = np.isin(D["cls"], CLASSES)
x_all, soil, cls, cx = D["x"][keep], D["soil"][keep], D["cls"][keep], D["cx"][keep]
xp, dead = pp.preprocess_profiles(x_all)
H = int(np.ceil(xp.shape[1] / 16) * 16)
P, prof, start = pp.extract_patches(xp, dead, SYNTH_PATCH_W, SYNTH_PATCH_STEP)
P = pp.pad_depth(P, H)
y = label_synth_patches(prof, start, SYNTH_PATCH_W, cls, cx, CLASSES)
ok = y >= 0
P, prof, y = P[ok], prof[ok], y[ok]
prof_cls = np.array([CLASSES.index(c) for c in cls])
folds = group_kfold(np.arange(len(x_all)), a.folds, seed=0, stratify=prof_cls * 10 + soil)

rows = []
for fi, (ptr, pte) in enumerate(folds):
    rng = np.random.RandomState(seed * 100 + fi)                    # same gate split as 02
    clean_scenes = np.array([p for p in ptr if cls[p] == "clean"])
    rng.shuffle(clean_scenes)
    nv = max(1, int(0.2 * len(clean_scenes)))
    val_sc, ae_sc = clean_scenes[:nv], clean_scenes[nv:]
    scale = pp.fit_scale(P[np.isin(prof, ae_sc)])
    ch = lambda p: pp.make_channels(pp.normalize(p, scale), 1)
    A_tr, A_val = ch(P[np.isin(prof, ae_sc) & (y == 0)]), ch(P[np.isin(prof, val_sc) & (y == 0)])
    hist = []
    train_ae(A_tr, a.variant, 60, seed=seed, device=a.device, history=hist, val=A_val)
    rows += [dict(data="synthetic", model=f"AE {a.variant}", fold=fi, **h) for h in hist]
    m_tr, m_te = np.isin(prof, ptr), np.isin(prof, pte)
    otr, ote = m_tr & (y > 0), m_te & (y > 0)
    Xo, yo, Xv, yv = ch(P[otr]), y[otr] - 1, ch(P[ote]), y[ote] - 1
    for h in ("kan", "mlp"):
        hist = []
        hm = HybridCNN(1, K, head=h)
        train_classifier(hm, Xo, yo, a.epochs_cnn, lr=2e-3, seed=seed, device=a.device, history=hist, val=(Xv, yv))
        rows += [dict(data="synthetic", model=f"CNN+{h.upper()} (stage 2)", fold=fi, **r) for r in hist]
    print(f"fold {fi} done", flush=True)

# ---------------- real data: AE on clean block 0, validation on clean block 1
x, gt, _ = load_real(a.npy)
xr, deadr = pp.preprocess_profiles(x)
xr = xr[:, :a.real_depth_max]
Hr = int(np.ceil(xr.shape[1] / 16) * 16)
clean_idx = np.flatnonzero(gt == 0)
blocks = [clean_idx[: len(clean_idx) // 2], clean_idx[len(clean_idx) // 2:]]
for f in range(2):
    tr, va = blocks[f], blocks[1 - f]
    sc = pp.fit_scale(xr[tr])
    pr = lambda idx: pp.make_channels(pp.extract_patches(pp.pad_depth(pp.normalize(xr[idx], sc), Hr), deadr[idx],
                                                         REAL_PATCH_W, REAL_PATCH_STEP)[0], 1)
    hist = []
    train_ae(pr(tr), a.variant, 80, seed=seed, device=a.device, history=hist, val=pr(va))
    rows += [dict(data="real", model=f"AE {a.variant}", fold=f, **h) for h in hist]
print("real done", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(a.out, "learning_curves.csv"), index=False)

# ---------------- figure: mean over folds, band = min..max
panels = [("synthetic", f"AE {a.variant}", "loss", "AE, synthetic (clean patches)"),
          ("real", f"AE {a.variant}", "loss", "AE, real data (clean profiles)"),
          ("synthetic", "CNN+KAN (stage 2)", "loss", "Stage 2: cross-entropy"),
          ("synthetic", "CNN+KAN (stage 2)", "acc", "Stage 2: accuracy")]
fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
for k, (dset, model, kind, title) in enumerate(panels):
    models = [model] if model.startswith("AE") else ["CNN+KAN (stage 2)", "CNN+MLP (stage 2)"]
    for mi, mname in enumerate(models):
        g = df[(df.data == dset) & (df.model == mname)]
        for split, ls in (("train", "-"), ("val", "--")):
            col = f"{split}_{kind}"
            if col not in g:
                continue
            t = g.groupby("step")[col].agg(["mean", "min", "max"])
            lab = f"{mname.split(' ')[0]} {split}" if len(models) > 1 else split
            line, = ax[k].plot(t.index, t["mean"], ls, color=f"C{mi}", label=lab)
            ax[k].fill_between(t.index, t["min"], t["max"], color=line.get_color(), alpha=0.15)
    ax[k].set_title(title, fontsize=10); ax[k].set_xlabel("optimizer steps")
    if kind == "loss" and model.startswith("AE"):
        ax[k].set_yscale("log")
    ax[k].legend(fontsize=7)
fig.tight_layout()
fig.savefig("results/figures/learning_curves.png", dpi=150)
print("saved results/figures/learning_curves.png")
