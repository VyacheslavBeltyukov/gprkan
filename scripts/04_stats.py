"""Statistics on the per-fold results written by 02_classify_mines.py (*_rows.csv): no new training.

For every model: mean, std and a 95 % bootstrap CI over (fold x seed) runs.
For a fixed family of paired comparisons: Wilcoxon signed-rank with Holm correction and the
Nadeau-Bengio corrected resampled t-test, which accounts for the overlap of training sets between
folds (plain std / t-tests over folds are too optimistic because the runs are not independent).

  python scripts/04_stats.py --rows results/hybrid/kfold_rows.csv results/hybrid/loso_rows.csv --out results/stats

--fold-mean: first average the initialisations (seeds) inside every fold, then test the per-fold means
(n = number of folds: 5 for k-fold, 6 for LOSO). This removes the dependence between seeds of the same fold;
with n = 5 the smallest possible two-sided Wilcoxon p-value is 0.0625. Output: comparisons_foldmean.csv.
"""
import argparse, os
import numpy as np, pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--rows", nargs="+", default=["results/hybrid/kfold_rows.csv", "results/hybrid/loso_rows.csv"])
ap.add_argument("--metrics", nargs="+", default=["macro_f1", "oracle_macro_f1"])
ap.add_argument("--boot", type=int, default=10000)
ap.add_argument("--out", default="results/stats")
ap.add_argument("--fold-mean", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

# comparison family (only pairs whose models are present in a file are tested)
PAIRS = [("AEgate+CNN+KAN", "AEgate+CNN+MLP"), ("AEgate+CNN+KAN", "AE+KAN"), ("AEgate+CNN+KAN", "CNN-e2e"),
         ("CNN+KAN", "CNN+MLP"), ("CNN+KAN", "CNN-e2e"), ("AE+KAN", "AE+MLP")]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def nb_ttest(diff, test_train_ratio):
    """Nadeau & Bengio (2003) corrected resampled t-test."""
    J = len(diff)
    var = diff.var(ddof=1)
    if var == 0:
        return np.nan, 1.0
    t = diff.mean() / np.sqrt((1 / J + test_train_ratio) * var)
    return t, 2 * stats.t.sf(abs(t), J - 1)


rng = np.random.default_rng(0)
summ, comp = [], []
for f in a.rows:
    d = pd.read_csv(f)
    if a.fold_mean:
        d = d.groupby(["model", "fold", "protocol"], as_index=False)[a.metrics].mean().assign(seed=0)
    proto = d["protocol"].iloc[0]
    tag = os.path.basename(f).replace("_rows.csv", "")
    n_folds = d["fold"].nunique()
    ratio = 1 / (n_folds - 1)                 # |test| / |train| in scenes for K-fold and leave-one-soil-out
    for m in a.metrics:
        for model, g in d.groupby("model"):
            v = g[m].to_numpy()
            bs = rng.choice(v, (a.boot, len(v))).mean(1)
            summ.append(dict(file=tag, protocol=proto, metric=m, model=model, n_runs=len(v), mean=v.mean(),
                             std=v.std(ddof=1), ci95_lo=np.percentile(bs, 2.5), ci95_hi=np.percentile(bs, 97.5)))
        rows = []
        for x, y in PAIRS:
            if not {x, y} <= set(d["model"]):
                continue
            gx = d[d.model == x].sort_values(["seed", "fold"])[m].to_numpy()
            gy = d[d.model == y].sort_values(["seed", "fold"])[m].to_numpy()
            diff = gx - gy
            p_w = stats.wilcoxon(gx, gy).pvalue if (diff != 0).any() else 1.0
            t, p_nb = nb_ttest(diff, ratio)
            bs = rng.choice(diff, (a.boot, len(diff))).mean(1)
            rows.append(dict(file=tag, protocol=proto, metric=m, model_a=x, model_b=y, mean_diff=diff.mean(),
                             diff_ci95_lo=np.percentile(bs, 2.5), diff_ci95_hi=np.percentile(bs, 97.5),
                             wins=int((diff > 0).sum()), losses=int((diff < 0).sum()),
                             p_wilcoxon=p_w, p_nadeau_bengio=p_nb))
        if rows:
            r = pd.DataFrame(rows)
            r["p_wilcoxon_holm"] = holm(r["p_wilcoxon"])
            r["p_nb_holm"] = holm(r["p_nadeau_bengio"].fillna(1.0))
            comp.append(r)

S = pd.DataFrame(summ).round(4)
C = pd.concat(comp).round(4)
sfx = "_foldmean" if a.fold_mean else ""
S.to_csv(os.path.join(a.out, f"summary_ci{sfx}.csv"), index=False)
C.to_csv(os.path.join(a.out, f"comparisons{sfx}.csv"), index=False)
pd.set_option("display.width", 250)
print(S.to_string(index=False))
print()
print(C[["file", "metric", "model_a", "model_b", "mean_diff", "diff_ci95_lo", "diff_ci95_hi", "wins", "losses",
         "p_wilcoxon", "p_wilcoxon_holm", "p_nadeau_bengio", "p_nb_holm"]].to_string(index=False))
