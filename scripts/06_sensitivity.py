"""One-at-a-time hyperparameter sensitivity of the two-stage system AEgate+CNN+KAN (and the MLP head beside it).

Each configuration changes ONE value from the default and runs
  02_classify_mines.py --two-stage-only --protocol kfold
on the same folds and seeds. Finished configurations are skipped, so the run can be resumed.

  python scripts/06_sensitivity.py --device cuda --seeds 2
Writes results/sensitivity/<config>_rows.csv, results/sensitivity/summary.csv, results/figures/sensitivity.png.
"""
import argparse, os, subprocess, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--synth", default="data/synth")
ap.add_argument("--seeds", type=int, default=2)
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--device", default="cpu")
ap.add_argument("--out", default="results/sensitivity")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

DEFAULT = {"--lr-cnn": "2e-3", "--batch-clf": "128", "--variant": "A1", "--kan-grid": "10", "--kan-hidden": "16",
           "--batch-ae": "64", "--tvg-alpha": "0.015"}
GRID = {"--lr-cnn": ["5e-4", "1e-3", "5e-3"], "--batch-clf": ["32", "64", "256"], "--variant": ["A2", "A3"],
        "--kan-grid": ["5", "20"], "--kan-hidden": ["8", "32"],
        "--batch-ae": ["32", "128"], "--tvg-alpha": ["0"]}
NAMES = {"--lr-cnn": "learning rate", "--batch-clf": "batch size", "--variant": "AE latent (A1 x16 / A2 x32 / A3 x64)",
         "--kan-grid": "KAN grid G", "--kan-hidden": "KAN hidden width", "--batch-ae": "AE batch size",
         "--tvg-alpha": "TVG coefficient"}

configs = [("default", None, None)] + [(f"{k.strip('-')}={v}", k, v) for k, vs in GRID.items() for v in vs]
script = os.path.join(os.path.dirname(__file__), "02_classify_mines.py")
for name, k, v in configs:
    prefix = os.path.join(a.out, name.replace("=", "_"))
    if os.path.exists(prefix + "_summary.csv"):
        print("skip", name); continue
    args = dict(DEFAULT)
    if k:
        args[k] = v
    cmd = [sys.executable, script, "--synth", a.synth, "--protocol", "kfold", "--folds", str(a.folds),
           "--seeds", str(a.seeds), "--two-stage-only", "--device", a.device, "--out", prefix,
           "--ae-cache", os.path.join(a.out, "ae_cache")]
    for kk, vv in args.items():
        cmd += [kk, vv]
    print("run", name, flush=True)
    with open(prefix + ".log", "w") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)

rows = []
for name, k, v in configs:
    d = pd.read_csv(os.path.join(a.out, name.replace("=", "_")) + "_rows.csv")
    for model, g in d.groupby("model"):
        rows.append(dict(config=name, param=NAMES.get(k, "default"), value=v if k else "default", model=model,
                         macro_f1=g.macro_f1.mean(), macro_f1_std=g.macro_f1.std(),
                         oracle_f1=g.oracle_macro_f1.mean(), oracle_f1_std=g.oracle_macro_f1.std(),
                         false_alarm=g.false_alarm.mean(), gate_auc=g.gate_auc.mean()))
S = pd.DataFrame(rows).round(4)
S.to_csv(os.path.join(a.out, "summary.csv"), index=False)
print(S.to_string(index=False))

# figure: one panel per parameter, default value included, KAN vs MLP head (oracle F1) + gate macro-F1
fig, ax = plt.subplots(1, len(GRID), figsize=(3.4 * len(GRID), 3.4), sharey=True)
for j, (k, vs) in enumerate(GRID.items()):
    vals = sorted([DEFAULT[k]] + vs, key=lambda s: float(s) if s[0].isdigit() else s)
    for mi, model in enumerate(["AEgate+CNN+KAN", "AEgate+CNN+MLP"]):
        for metric, ls in (("oracle_f1", "-o"), ("macro_f1", "--s")):
            ys, es = [], []
            for v in vals:
                r = S[(S.model == model) & ((S.value == v) & (S.param == NAMES[k]) |
                                            (S.config == "default") & (v == DEFAULT[k]))].iloc[0]
                ys.append(r[metric]); es.append(r[metric + "_std"])
            ax[j].errorbar(range(len(vals)), ys, yerr=es, fmt=ls, color=f"C{mi}", capsize=2, ms=4,
                           label=f"{model.split('+')[-1]} {'oracle' if metric == 'oracle_f1' else 'pipeline'}")
    ax[j].set_xticks(range(len(vals)), vals); ax[j].set_title(NAMES[k], fontsize=9)
ax[0].set_ylabel("macro-F1 (k-fold)"); ax[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig("results/figures/sensitivity.png", dpi=150)
print("saved results/figures/sensitivity.png")
