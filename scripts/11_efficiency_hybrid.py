"""Parameters, FLOPs and CPU latency (1 thread, single 176x32 patch) of every system in Table 3.

No training needed: cost does not depend on the weights. Uses the same helpers as 02_classify_mines.py.
Usage:  python scripts/11_efficiency_hybrid.py --out results/efficiency_all.csv
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd, torch
from gprkan.models import DualAutoencoder, SmallCNN, HybridCNN, KAN, matched_mlp, count_params
from gprkan.efficiency import flops, latency_ms

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/efficiency_all.csv")
ap.add_argument("--runs", type=int, default=500)
a = ap.parse_args()
torch.manual_seed(0)
x = torch.randn(1, 1, 176, 32)


def row(name, m, ex=x):
    return dict(system=name, params=count_params(m), flops=int(flops(m, ex)), latency_ms=latency_ms(m, ex, runs=a.runs))


ae = DualAutoencoder("A1")
rows = [row("AE (dual-pass, A1)", ae),
        row("CNN e2e (linear head)", SmallCNN(1, 5)),
        row("CNN + linear head (LayerNorm), e2e", HybridCNN(1, 5, head="linear")),
        row("CNN + MLP head, e2e", HybridCNN(1, 5, head="mlp")),
        row("CNN + KAN head, e2e", HybridCNN(1, 5, head="kan")),
        row("CNN + MLP head, stage 2 (K=4)", HybridCNN(1, 4, head="mlp")),
        row("CNN + KAN head, stage 2 (K=4)", HybridCNN(1, 4, head="kan"))]
f30 = torch.randn(1, 30)
rows += [row("KAN head on 30 AE features", KAN([30, 16, 4], 10), f30),
         row("MLP head on 30 AE features", matched_mlp(30, 4, count_params(KAN([30, 16, 4], 10))), f30)]
df = pd.DataFrame(rows).set_index("system")
for h in ("KAN", "MLP"):                      # two-stage: AE on every patch + stage-2 classifier (upper bound: every patch passes the gate)
    s = df.loc[f"CNN + {h} head, stage 2 (K=4)"]
    df.loc[f"AEgate + CNN+{h} (total, all patches pass)"] = [df.loc["AE (dual-pass, A1)", "params"] + s.params,
                                                             df.loc["AE (dual-pass, A1)", "flops"] + s.flops,
                                                             df.loc["AE (dual-pass, A1)", "latency_ms"] + s.latency_ms]
df.reset_index().to_csv(a.out, index=False)
print(df.to_string())
