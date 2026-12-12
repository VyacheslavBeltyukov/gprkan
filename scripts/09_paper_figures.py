"""Figures 2-8 of the revised article, in Ukrainian or English, print-friendly (grayscale-safe markers / hatching).

  python scripts/09_paper_figures.py --lang ua
  python scripts/09_paper_figures.py --lang en

Reads only files that the other scripts write (no training):
  fig2  synthetic B-scans: five classes in one soil; the same AT scene type in the six soils  <- data/synth
  fig3  real data: object/clean amplitude ratio vs depth with the TVG gain; ROC-AUC vs depth window (fixed and nested CV)
        <- data/20170621_deg0_HHVV.npy, results/real_depth_nested_auc.csv
  fig4  learning curves: dual AE (synthetic and real), stage-2 CNN+KAN vs CNN+MLP  <- results/curves/learning_curves.csv
  fig6  confusion matrices of CNN and AEgate+CNN+KAN (k-fold, LOSO)  <- results/hybrid/*_confusion_*.csv
  fig7  causes of errors of AE-gate + CNN+KAN: error decomposition; gate ROC-AUC vs false alarm / recall per unseen soil
        <- results/hybrid/*_confusion_AEgate_CNN_KAN.csv, results/hybrid/loso_rows.csv, loso_by_soil_summary.csv
  fig5  hyperparameter sensitivity  <- results/sensitivity/summary.csv
  fig8  anomaly-score scale per unseen soil and per-site threshold calibration  <- results/gate_calibration/*.csv
Output: results/figures/paper_<lang>/fig2..fig8.png (600 dpi)
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gprkan.config import SOIL_NAMES

ap = argparse.ArgumentParser()
ap.add_argument("--lang", default="ua", choices=["ua", "en"])
ap.add_argument("--npy", default="data/20170621_deg0_HHVV.npy")
ap.add_argument("--out", default=None)
a = ap.parse_args()
out = a.out or os.path.join("results", "figures", f"paper_{a.lang}")
os.makedirs(out, exist_ok=True)

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "axes.linewidth": 0.6, "lines.linewidth": 1.0, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
CM = 1 / 2.54
UA = a.lang == "ua"
T = (lambda ua, en: ua if UA else en)
SOIL_UA = {"dry_sandy": "суха\nпіщана", "dry_humus": "суха\nгумусна", "dry_limy": "суха\nвапняна",
           "humid_sandy": "волога\nпіщана", "humid_humus": "волога\nгумусна", "humid_limy": "волога\nвапняна"}
SOIL_EN = {"dry_sandy": "dry\nsandy", "dry_humus": "dry\nhumus", "dry_limy": "dry\nlimestone",
           "humid_sandy": "wet\nsandy", "humid_humus": "wet\nhumus", "humid_limy": "wet\nlimestone"}
SOIL = SOIL_UA if UA else SOIL_EN


def panel(ax, s):
    ax.annotate(s, xy=(0.5, 0), xycoords="axes fraction", xytext=(0, -27), textcoords="offset points",
                ha="center", va="top", fontsize=9)


def save(fig, name):
    if UA:   # Ukrainian decimal comma on numeric (non-log) axes
        from matplotlib.ticker import FuncFormatter, ScalarFormatter
        for ax_ in fig.axes:
            for axis in (ax_.xaxis, ax_.yaxis):
                if isinstance(axis.get_major_formatter(), ScalarFormatter):
                    axis.set_major_formatter(FuncFormatter(lambda v, pos: ("%g" % round(v, 6)).replace(".", ",")))
    fig.savefig(os.path.join(out, name), dpi=600, bbox_inches="tight"); plt.close(fig); print("saved", os.path.join(out, name))


# ---------------------------------------------------------------- fig 2: synthetic B-scans
import glob
from gprkan import preprocess as pp
SYN = "data/synth"
if glob.glob(os.path.join(SYN, "*.npz")):
    def bscan(ax, f, title):
        z = np.load(f, allow_pickle=True)
        xp, _ = pp.preprocess_profiles(z["data"][None].astype(np.float64))
        v = np.percentile(np.abs(xp), 99.5)
        ax.imshow(xp[0], aspect="auto", cmap="gray", vmin=-v, vmax=v, extent=(0, 70, 170, 0))
        if str(z["cls"]) != "clean":
            ax.axvline(float(z["cx_trace"]), color="w", ls="--", lw=0.5)
        ax.set_title(title, fontsize=7); ax.tick_params(labelsize=6)
        return z
    fig = plt.figure(figsize=(16.5 * CM, 11.0 * CM))
    sub = fig.subfigures(2, 1, hspace=0.12)
    top = sub[0].subplots(1, 5, sharey=True)
    CLS_T = {"clean": T("чистий ґрунт", "clean soil"), "clutter": T("клатер", "clutter"), "AT": "AT", "AP": "AP", "BAP": "BAP"}
    for j, c in enumerate(["clean", "clutter", "AT", "AP", "BAP"]):
        f = os.path.join(SYN, f"dry_sandy_{c}_000.npz")
        z = np.load(f, allow_pickle=True)
        d = "" if c == "clean" else (", %.0f " % (float(z["depth_m"]) * 100)) + T("см", "cm")
        bscan(top[j], f, CLS_T[c] + d)
        top[j].set_xlabel(T("траса", "trace"), fontsize=7)
    top[0].set_ylabel(T("відлік", "sample"), fontsize=7)
    sub[0].text(0.5, -0.07, "а)" if UA else "a)", ha="center", va="top", fontsize=9, transform=sub[0].transSubfigure)
    bot = sub[1].subplots(1, 6, sharey=True)
    for j, sn in enumerate(SOIL_NAMES):
        f = os.path.join(SYN, f"{sn}_AT_000.npz")
        z = np.load(f, allow_pickle=True)
        bscan(bot[j], f, SOIL[sn].replace("\n", " ") + "\n" + ("AT, %.0f " % (float(z["depth_m"]) * 100)) + T("см", "cm"))
        bot[j].set_xlabel(T("траса", "trace"), fontsize=7)
    bot[0].set_ylabel(T("відлік", "sample"), fontsize=7)
    sub[1].text(0.5, -0.07, "б)" if UA else "b)", ha="center", va="top", fontsize=9, transform=sub[1].transSubfigure)
    save(fig, "fig2_bscans.png")

# ---------------------------------------------------------------- fig 3: real data, preprocessing
if os.path.exists(a.npy):
    from gprkan import preprocess as pp
    from gprkan.data import load_real
    x, gt, _ = load_real(a.npy)
    dead = pp.dead_trace_mask(x)
    xb = pp.remove_background(pp.fill_dead_traces(x, dead), dead)
    prof = np.abs(xb).mean(2)
    ratio = prof[gt == 1].mean(0) / prof[gt == 0].mean(0)
    k = np.arange(len(ratio))
    nested = pd.read_csv("results/real_depth_nested_auc.csv")
    fx = nested[nested.setting.str.startswith("fixed")].groupby("depth").auc_profile.agg(["mean", "std"])
    ns = nested[nested.setting.str.startswith("nested")].groupby("seed").auc_profile.mean()

    fig, ax = plt.subplots(1, 2, figsize=(16.5 * CM, 5.2 * CM))
    ax[0].plot(k, ratio, "k-", label=T("відношення амплітуд «з об’єктами / чисті»", "amplitude ratio objects / clean"))
    ax[0].axhline(1, color="gray", lw=0.5)
    ax[0].set_xlabel(T("номер відліку за глибиною k", "depth sample k")); ax[0].set_ylabel(T("відношення амплітуд", "amplitude ratio"))
    tw = ax[0].twinx()
    tw.plot(k, np.exp(0.015 * k), "k--", lw=0.8, label=T("підсилення TVG exp(0,015k)", "TVG gain exp(0.015k)"))
    tw.set_ylabel(T("підсилення TVG", "TVG gain"))
    h1, l1 = ax[0].get_legend_handles_labels(); h2, l2 = tw.get_legend_handles_labels()
    ax[0].legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    panel(ax[0], "а)" if UA else "a)")
    ax[1].errorbar(fx.index, fx["mean"], yerr=fx["std"], fmt="ko-", ms=3, capsize=2,
                   label=T("фіксоване вікно", "fixed window"))
    m, s = ns.mean(), nested[nested.setting.str.startswith("nested")].auc_profile.std()
    ax[1].axhspan(m - s, m + s, color="0.85", lw=0)
    ax[1].axhline(m, color="k", ls="--", lw=0.8, label=T(f"вкладена CV: {m:.3f}".replace(".", ","), f"nested CV: {m:.3f}"))
    ax[1].axhline(0.5, color="gray", ls=":", lw=0.6)
    ax[1].set_xlabel(T("вікно глибини, відліків", "depth window, samples")); ax[1].set_ylabel("ROC-AUC")
    ax[1].set_xticks(fx.index); ax[1].legend(loc="lower left", frameon=False)
    panel(ax[1], "б)" if UA else "b)")
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig3_real_depth.png")

# ---------------------------------------------------------------- fig 3: learning curves
lc = pd.read_csv("results/curves/learning_curves.csv")
fig, ax = plt.subplots(1, 2, figsize=(16.5 * CM, 5.0 * CM))
for (data, ls, mk) in (("synthetic", "-", None), ("real", "--", None)):
    g = lc[(lc.data == data) & (lc.model.str.startswith("AE"))].groupby("step")[["train_loss", "val_loss"]].mean()
    lab = T("синтетика", "synthetic") if data == "synthetic" else T("реальні дані", "real data")
    ax[0].plot(g.index, g.train_loss, color="k", ls=ls, label=f"{lab}, " + T("навчання", "train"))
    ax[0].plot(g.index, g.val_loss, color="0.55", ls=ls, label=f"{lab}, " + T("відкладені чисті", "held-out clean"))
ax[0].axvline(500, color="gray", ls=":", lw=0.6)
ax[0].set_yscale("log"); ax[0].set_xlabel(T("крок оптимізатора", "optimizer step")); ax[0].set_ylabel(T("втрата AE", "AE loss"))
ax[0].legend(frameon=False, fontsize=6.5)
panel(ax[0], "а)" if UA else "a)")
for model, col in (("CNN+KAN (stage 2)", "k"), ("CNN+MLP (stage 2)", "0.55")):
    g = lc[(lc.data == "synthetic") & (lc.model == model)].groupby("step")[["train_loss", "val_loss"]].mean()
    name = model.split(" ")[0]
    ax[1].plot(g.index, g.train_loss, color=col, ls="-", label=f"{name}, " + T("навчання", "train"))
    ax[1].plot(g.index, g.val_loss, color=col, ls="--", label=f"{name}, " + T("тестовий фолд", "test fold"))
ax[1].set_yscale("log"); ax[1].set_xlabel(T("крок оптимізатора", "optimizer step")); ax[1].set_ylabel(T("крос-ентропія", "cross-entropy"))
ax[1].legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
panel(ax[1], "б)" if UA else "b)")
fig.tight_layout(w_pad=2.5)
save(fig, "fig4_learning_curves.png")

# ---------------------------------------------------------------- fig 6: confusion matrices
LAB = [T("чист.", "clean"), T("клат.", "clut."), "AT", "AP", "BAP"]
fig, ax = plt.subplots(1, 4, figsize=(16.5 * CM, 4.6 * CM))
for j, (m, proto, ttl) in enumerate((("CNN-e2e", "kfold", "CNN, k-fold"), ("CNN-e2e", "loso", "CNN, LOSO"),
                                     ("AEgate_CNN_KAN", "kfold", "AEgate+CNN+KAN, k-fold"),
                                     ("AEgate_CNN_KAN", "loso", "AEgate+CNN+KAN, LOSO"))):
    c = pd.read_csv(f"results/hybrid/{proto}_confusion_{m}.csv", index_col=0).to_numpy()
    r = c / c.sum(1, keepdims=True)
    ax[j].imshow(r, cmap="Greys", vmin=0, vmax=1.6)
    for i in range(5):
        for k in range(5):
            if c[i, k]:
                ax[j].text(k, i, str(c[i, k]), ha="center", va="center", fontsize=5.5, color="k")
    ax[j].set_xticks(range(5)); ax[j].set_xticklabels(LAB, fontsize=5.5)
    ax[j].set_yticks(range(5)); ax[j].set_yticklabels(LAB if j == 0 else [], fontsize=5.5)
    ax[j].set_title(ttl, fontsize=6.5)
    ax[j].set_xlabel(T("прогноз", "predicted"), fontsize=6.5)
    panel(ax[j], "абвг"[j] + ")" if UA else "abcd"[j] + ")")
ax[0].set_ylabel(T("істинний клас", "true class"), fontsize=6.5)
fig.tight_layout(w_pad=0.6)
save(fig, "fig6_confusion.png")

# ---------------------------------------------------------------- fig 7: causes of errors
fig, ax = plt.subplots(1, 2, figsize=(16.5 * CM, 5.4 * CM), gridspec_kw={"width_ratios": [1, 2.2]})
cats = [T("хибні тривоги\nгейта", "gate false\nalarms"), T("пропуски\nгейта", "gate\nmisses"), T("неправильний\nтип", "wrong\ntype")]
hatch = ["", "////", "...."]
for j, proto in enumerate(("kfold", "loso")):
    c = pd.read_csv(f"results/hybrid/{proto}_confusion_AEgate_CNN_KAN.csv", index_col=0).to_numpy()
    fa, miss = c[0, 1:].sum(), c[1:, 0].sum()
    wrong = c[1:, 1:].sum() - np.trace(c[1:, 1:])
    vals = np.array([fa, miss, wrong])
    bottom = 0
    for v, h, lab in zip(vals, hatch, cats):
        ax[0].bar(j, v, bottom=bottom, color="white", edgecolor="k", hatch=h, lw=0.6, label=lab if j == 0 else None)
        small = v / vals.sum() < 0.15
        ax[0].text(j + ((0.45 if j else -0.45) if small else 0), bottom + v / 2, f"{100 * v / vals.sum():.0f} %",
                   ha=("left" if j else "right") if small else "center", va="center", fontsize=6.5,
                   bbox=None if small else dict(fc="white", ec="none", pad=0.5))
        bottom += v
ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["k-fold", "LOSO"]); ax[0].set_ylabel(T("кількість помилок", "number of errors"))
ax[0].legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0))
ax[0].set_xlim(-0.95, 1.9)
panel(ax[0], "а)" if UA else "a)")
rows = pd.read_csv("results/hybrid/loso_rows.csv")
rows = rows[rows.model == "AEgate+CNN+KAN"]
bs = pd.read_csv("results/hybrid/loso_by_soil_summary.csv")
bs = bs[bs.model == "AEgate+CNN+KAN"].set_index("soil").reindex(SOIL_NAMES)
auc = rows.groupby("fold").gate_auc.mean().to_numpy()   # LOSO fold i = soil SOIL_NAMES[i]
xs = np.arange(len(SOIL_NAMES)); w = 0.26
ax[1].bar(xs - w, auc, w, color="0.3", label=T("ROC-AUC гейта", "gate ROC-AUC"))
ax[1].bar(xs, bs.false_alarm, w, color="white", edgecolor="k", lw=0.6, label=T("частка хибних тривог", "false-alarm rate"))
ax[1].bar(xs + w, bs.detection_recall, w, color="white", edgecolor="k", hatch="////", lw=0.6, label=T("повнота виявлення", "detection recall"))
ax[1].set_xticks(xs); ax[1].set_xticklabels([SOIL[s] for s in SOIL_NAMES], fontsize=7)
ax[1].set_ylim(0, 1.3); ax[1].legend(frameon=False, ncol=3, loc="upper center", fontsize=6.5)
panel(ax[1], "б)" if UA else "b)")
fig.tight_layout(w_pad=1.0)
save(fig, "fig7_error_causes.png")

# ---------------------------------------------------------------- fig 5: sensitivity
sm = pd.read_csv("results/sensitivity/summary.csv")
default = {"learning rate": "2e-3", "batch size": "128", "AE latent (A1 x16 / A2 x32 / A3 x64)": "A1",
           "KAN grid G": "10", "KAN hidden width": "16", "AE batch size": "64", "TVG coefficient": "0.015"}
order = {"learning rate": ["5e-4", "1e-3", "2e-3", "5e-3"], "batch size": ["32", "64", "128", "256"],
         "AE latent (A1 x16 / A2 x32 / A3 x64)": ["A1", "A2", "A3"], "KAN grid G": ["5", "10", "20"],
         "KAN hidden width": ["8", "16", "32"], "AE batch size": ["32", "64", "128"], "TVG coefficient": ["0", "0.015"]}
titles = {"learning rate": T("lr, ×10⁻³", "lr, ×10⁻³"), "batch size": T("пакет класиф.", "clf. batch"),
          "AE latent (A1 x16 / A2 x32 / A3 x64)": T("стиснення AE", "AE compression"),
          "KAN grid G": T("сітка KAN G", "KAN grid G"), "KAN hidden width": T("ширина KAN", "KAN width"),
          "AE batch size": T("пакет AE", "AE batch"), "TVG coefficient": T("TVG", "TVG")}
base = sm[sm.config == "default"].set_index("model")
fig, ax = plt.subplots(1, 7, figsize=(16.5 * CM, 4.8 * CM), sharey=True)
for j, p in enumerate(order):
    for model, col, mk in (("AEgate+CNN+KAN", "k", "o"), ("AEgate+CNN+MLP", "0.55", "s")):
        ys, es = [], []
        for v in order[p]:
            r = base.loc[model] if v == default[p] else sm[(sm.param == p) & (sm.value.astype(str) == v) & (sm.model == model)].iloc[0]
            ys.append(r.macro_f1); es.append(r.macro_f1_std)
        xs = np.arange(len(ys)) + (0.08 if col != "k" else -0.08)
        ax[j].errorbar(xs, ys, yerr=es, fmt=mk + "-", color=col, ms=3, capsize=1.5, lw=0.8,
                       label=("CNN+KAN" if "KAN" in model else "CNN+MLP"))
    labs = order[p] if p != "AE latent (A1 x16 / A2 x32 / A3 x64)" else ["×16", "×32", "×64"]
    if p == "learning rate": labs = [T("0,5", "0.5"), "1", "2", "5"]
    labs = [T("немає", "off") if l == "0" else l.replace(".", ",") if UA and l == "0.015" else l for l in labs]
    labs = [l.replace("e-", "·10⁻").replace("2·10⁻3", "2·10⁻³").replace("·10⁻3", "·10⁻³").replace("·10⁻4", "·10⁻⁴") for l in labs]
    ax[j].set_xticks(range(len(labs))); ax[j].set_xticklabels(labs, fontsize=6.5)
    ax[j].set_title(titles[p], fontsize=7.5)
    dpos = order[p].index(default[p]); ax[j].axvline(dpos, color="gray", ls=":", lw=0.6)
ax[0].set_ylabel("macro-F1 (k-fold)"); ax[4].legend(frameon=False, fontsize=6.5, loc="lower center")
fig.tight_layout(w_pad=0.4)
save(fig, "fig5_sensitivity.png")

# ---------------------------------------------------------------- fig 8: anomaly-score scale, per-site calibration
if os.path.exists("results/gate_calibration/scores.csv"):
    sc = pd.read_csv("results/gate_calibration/scores.csv")
    cr = pd.read_csv("results/gate_calibration/rows.csv")
    fig, ax = plt.subplots(1, 2, figsize=(16.5 * CM, 5.6 * CM), gridspec_kw={"width_ratios": [1.5, 1]})
    xs = np.arange(len(SOIL_NAMES)); w = 0.26
    groups = (("test_clean", T("чисті (тест. ґрунт)", "clean (test soil)"), "white", ""),
              ("test_clutter", T("клатер", "clutter"), "0.8", ""),
              ("mine", T("міни", "mines"), "0.45", ""))
    for gi, (g, lab, col, h) in enumerate(groups):
        data = []
        for sn in SOIL_NAMES:
            d = sc[sc.test_soil == sn]
            v = d[d.group.isin(["test_AT", "test_AP", "test_BAP"])].score if g == "mine" else d[d.group == g].score
            data.append(np.log10(np.clip(v.to_numpy(), 1e-3, None)))
        bp = ax[0].boxplot(data, positions=xs + (gi - 1) * w, widths=w * 0.85, patch_artist=True, showfliers=False,
                           whis=(5, 95), medianprops=dict(color="k", lw=0.8), boxprops=dict(lw=0.5),
                           whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5))
        for b in bp["boxes"]:
            b.set_facecolor(col)
        ax[0].plot([], [], "s", color=col, mec="k", mew=0.5, label=lab)
    ax[0].axhline(0, color="k", ls="--", lw=0.7, label=T("перенесений поріг T", "transferred threshold T"))
    ax[0].set_xticks(xs); ax[0].set_xticklabels([SOIL[s] for s in SOIL_NAMES], fontsize=6.5)
    ax[0].set_ylabel(T("lg(A / T)", "log10(A / T)"))
    ax[0].legend(frameon=False, fontsize=6, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handletextpad=0.4)
    panel(ax[0], "а)" if UA else "a)")
    tr = cr[cr.method == "transferred"].groupby("test_soil")[["false_alarm", "recall"]].mean().reindex(SOIL_NAMES)
    n3 = cr[(cr.method == "site_calibrated") & (cr.n_cal == cr.n_cal.max())].groupby("test_soil")[["false_alarm", "recall"]].mean().reindex(SOIL_NAMES)
    ax[1].plot(xs, tr.false_alarm, "ko--", ms=3, label=T("хибні тривоги, поріг T", "false alarms, threshold T"))
    ax[1].plot(xs, n3.false_alarm, "ko-", ms=3, mfc="white", label=T("хибні тривоги, калібрування", "false alarms, calibrated"))
    ax[1].plot(xs, tr.recall, "s--", color="0.5", ms=3, label=T("повнота, поріг T", "recall, threshold T"))
    ax[1].plot(xs, n3.recall, "s-", color="0.5", mfc="white", ms=3, label=T("повнота, калібрування", "recall, calibrated"))
    ax[1].set_xticks(xs); ax[1].set_xticklabels([SOIL[s] for s in SOIL_NAMES], fontsize=6.5)
    ax[1].set_ylim(-0.03, 1.03)
    ax[1].legend(frameon=False, fontsize=5.8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    panel(ax[1], "б)" if UA else "b)")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig8_gate_scale.png")
