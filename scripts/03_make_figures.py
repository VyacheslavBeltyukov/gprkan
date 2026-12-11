"""Figures for the article from the CSVs written by 01/02 scripts (+ example synthetic B-scans).

  python scripts/03_make_figures.py --synth data/synth --classify results/classify --real results/real_anomaly.csv
"""
import argparse, glob, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gprkan import preprocess as pp

ap = argparse.ArgumentParser()
ap.add_argument("--synth", default="data/synth")
ap.add_argument("--classify", default="results/classify", help="prefix used by 02_classify_mines.py --out")
ap.add_argument("--real", default="results/real_anomaly.csv")
ap.add_argument("--out", default="results/figures")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, name), dpi=150)
    plt.close(fig)
    print("saved", name)


# 1. one preprocessed B-scan per class (first soil found)
files = sorted(glob.glob(os.path.join(a.synth, "*.npz")))
if files:
    pick = {}
    for f in files:
        z = np.load(f, allow_pickle=True)
        pick.setdefault(str(z["cls"]), f)
    order = [c for c in ["clean", "clutter", "AT", "AP", "BAP", "M14"] if c in pick]
    fig, ax = plt.subplots(1, len(order), figsize=(3 * len(order), 3.6), squeeze=False)
    for j, c in enumerate(order):
        z = np.load(pick[c], allow_pickle=True)
        xp, _ = pp.preprocess_profiles(z["data"][None].astype(np.float64))
        v = np.abs(xp).max()
        ax[0, j].imshow(xp[0], aspect="auto", cmap="seismic", vmin=-v, vmax=v)
        if c != "clean":
            ax[0, j].axvline(float(z["cx_trace"]), color="k", ls="--", lw=0.8)
        ax[0, j].set_title(f"{c} ({z['soil_name']})", fontsize=9)
        ax[0, j].set_xlabel("trace"); ax[0, j].set_ylabel("sample" if j == 0 else "")
    save(fig, "bscan_examples.png")

# 2. confusion matrices (row-normalised)
conf = sorted(glob.glob(a.classify + "_confusion_*.csv"))
if conf:
    fig, ax = plt.subplots(1, len(conf), figsize=(3.4 * len(conf), 3.9), squeeze=False)
    for j, f in enumerate(conf):
        c = pd.read_csv(f, index_col=0)
        m = c.values / np.maximum(c.values.sum(1, keepdims=True), 1)
        ax[0, j].imshow(m, cmap="Blues", vmin=0, vmax=1)
        lab = [s.replace("true_", "") for s in c.index]
        ax[0, j].set_xticks(range(len(lab)), lab, rotation=45, fontsize=7)
        ax[0, j].set_yticks(range(len(lab)), lab if j == 0 else [""] * len(lab), fontsize=7)
        for r in range(len(lab)):
            for q in range(len(lab)):
                ax[0, j].text(q, r, f"{m[r, q]:.2f}", ha="center", va="center", fontsize=6,
                              color="white" if m[r, q] > 0.5 else "black")
        ax[0, j].set_title(os.path.basename(f).split("_confusion_")[1][:-4].replace("_", "+"), fontsize=9)
    save(fig, "confusion.png")

# 3. macro-F1 by soil and model
bs = a.classify + "_by_soil_summary.csv"
if os.path.exists(bs):
    d = pd.read_csv(bs).pivot(index="soil", columns="model", values="macro_f1")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    d.plot.bar(ax=ax, width=0.8)
    ax.set_ylabel("macro-F1"); ax.set_ylim(0, 1); ax.legend(fontsize=7, ncol=5); ax.tick_params(axis="x", rotation=20)
    save(fig, "f1_by_soil.png")

# 4. real data: profile-level AUC per method / AE variant
if os.path.exists(a.real):
    r = pd.read_csv(a.real)
    g = r.groupby(["method", "variant"])["auc_profile"].agg(["mean", "std"]).unstack("variant")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    g["mean"].plot.barh(ax=ax, xerr=g["std"], width=0.8)
    ax.set_xlabel("profile-level ROC-AUC (real data)"); ax.set_xlim(0.4, 1); ax.axvline(0.5, color="gray", lw=0.6)
    save(fig, "real_auc.png")
