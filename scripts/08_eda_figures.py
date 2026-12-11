"""Exploratory-analysis and diagnostic figures (no training).

  python scripts/08_eda_figures.py --soil-table results/soil_table.csv --by-soil results/hybrid/kfold_by_soil_summary.csv

  eda_real_profiles.png   real data: clean vs object profiles before / after preprocessing
  eda_real_depth.png      real data: mean |amplitude| vs depth sample for clean / object profiles, with and
                          without TVG, and their ratio (where objects differ from clean soil)
  eda_synth_soils.png     the same AT scene geometry in the six soils
  soil_vs_quality.png     per-soil attenuation / permittivity vs macro-F1 of each system
"""
import argparse, glob, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gprkan import preprocess as pp
from gprkan.config import SOIL_NAMES
from gprkan.data import load_real

ap = argparse.ArgumentParser()
ap.add_argument("--npy", default="data/20170621_deg0_HHVV.npy")
ap.add_argument("--synth", default="data/synth")
ap.add_argument("--soil-table", default="results/soil_table.csv")
ap.add_argument("--by-soil", default="results/hybrid/kfold_by_soil_summary.csv")
ap.add_argument("--out", default="results/figures")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(a.out, name), dpi=150); plt.close(fig); print("saved", name)


# ---------- real data
x, gt, _ = load_real(a.npy)
dead = pp.dead_trace_mask(x)
xb = pp.remove_background(pp.fill_dead_traces(x, dead), dead)          # no gain
xt = pp.apply_tvg(xb)                                                  # gain as in the author's preprocessing
ci, oi = np.flatnonzero(gt == 0)[2], 50
fig, ax = plt.subplots(2, 3, figsize=(13, 6.5))
for r, i in enumerate((ci, oi)):
    for c, (img, t) in enumerate(((x[i], "raw"), (xb[i], "background removed"), (xt[i], "background removed + TVG"))):
        v = np.percentile(np.abs(img), 99)
        ax[r, c].imshow(img, aspect="auto", cmap="seismic", vmin=-v, vmax=v)
        ax[r, c].set_title(f"profile {i} ({'clean' if gt[i] == 0 else 'with objects'}): {t}", fontsize=9)
        ax[r, c].set_xlabel("trace"); ax[r, c].set_ylabel("depth sample")
save(fig, "eda_real_profiles.png")

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for k, (arr, t) in enumerate(((xb, "no gain"), (xt, "with TVG"))):
    prof = np.abs(arr).mean(2)                                         # (profiles, depth)
    for lab, m, col in (("clean", gt == 0, "C0"), ("with objects", gt == 1, "C3")):
        mu, sd = prof[m].mean(0), prof[m].std(0)
        ax[k].plot(mu, color=col, label=lab); ax[k].fill_between(range(len(mu)), mu - sd, mu + sd, color=col, alpha=0.2)
    ax[k].set_title(f"mean |amplitude| per depth sample, {t}", fontsize=9); ax[k].set_xlabel("depth sample"); ax[k].legend(fontsize=8)
prof = np.abs(xb).mean(2)
ratio = prof[gt == 1].mean(0) / prof[gt == 0].mean(0)
ax[2].plot(ratio, color="k"); ax[2].axhline(1, color="gray", lw=0.6)
ax[2].set_title("object / clean mean amplitude ratio", fontsize=9); ax[2].set_xlabel("depth sample")
save(fig, "eda_real_depth.png")

# ---------- synthetic: one class in the six soils
files = sorted(glob.glob(os.path.join(a.synth, "*_AT_000.npz")))
if files:
    fig, ax = plt.subplots(1, len(files), figsize=(3 * len(files), 3.4))
    for j, f in enumerate(files):
        z = np.load(f, allow_pickle=True)
        xp, _ = pp.preprocess_profiles(z["data"][None].astype(np.float64))
        v = np.percentile(np.abs(xp), 99.5)
        ax[j].imshow(xp[0], aspect="auto", cmap="seismic", vmin=-v, vmax=v)
        ax[j].axvline(float(z["cx_trace"]), color="k", ls="--", lw=0.7)
        ax[j].set_title(f"{z['soil_name']}\nAT, depth {float(z['depth_m']) * 100:.0f} cm", fontsize=9); ax[j].set_xlabel("trace")
    save(fig, "eda_synth_soils.png")

# ---------- soil physics vs per-soil quality
if os.path.exists(a.soil_table) and os.path.exists(a.by_soil):
    st = pd.read_csv(a.soil_table)
    st = st[st.mv_point == "mid"].set_index("soil")
    bs = pd.read_csv(a.by_soil)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, (col, lab) in enumerate((("atten_dB_per_m", "attenuation at mid moisture, dB/m"),
                                    ("eps_real", "relative permittivity eps' at mid moisture"))):
        for mi, model in enumerate([m for m in ["AEgate+CNN+KAN", "AEgate+CNN+MLP", "CNN-e2e", "AE+KAN"] if m in set(bs.model)]):
            g = bs[bs.model == model].set_index("soil").reindex(SOIL_NAMES)
            xs = st.loc[SOIL_NAMES, col].to_numpy()
            ax[k].plot(xs, g.macro_f1.to_numpy(), "o", color=f"C{mi}", label=model)
            r = np.corrcoef(xs, g.macro_f1.to_numpy())[0, 1]
            ax[k].annotate(f"r={r:+.2f}", (0.02, 0.05 + 0.07 * mi), xycoords="axes fraction", color=f"C{mi}", fontsize=8)
        for s in SOIL_NAMES:
            ax[k].annotate(s, (st.loc[s, col], ax[k].get_ylim()[1]), fontsize=6, rotation=90, va="top", ha="center", color="gray")
        ax[k].set_xlabel(lab); ax[k].set_ylabel("macro-F1 on that soil")
    ax[0].legend(fontsize=7, loc="lower left", bbox_to_anchor=(0.25, 0))
    save(fig, "soil_vs_quality.png")
