"""PIPELINE TEST ONLY (unit-test data): fast numpy hyperbola generator in the same .npz format as the gprMax conversion.
Results obtained on this data are NOT physical and must never be reported in the article."""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from gprkan.config import SOILS, SYNTH_TRACES, SYNTH_TRACE_STEP_M, DEPTH_SAMPLES

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/dummy_test_data"); ap.add_argument("--per-class", type=int, default=8)
ap.add_argument("--clean", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
rng = np.random.RandomState(a.seed)
T, D = SYNTH_TRACES, DEPTH_SAMPLES
# class: (amplitude, half-width in m, depth range, extra vertical streak)
CL = dict(clutter=(0.35, 0.05, (0.03, 0.15), False), AT=(1.0, 0.16, (0.05, 0.15), False),
          AP=(0.55, 0.05, (0.02, 0.10), False), BAP=(0.55, 0.05, (0.03, 0.10), True), M14=(0.3, 0.03, (0.02, 0.08), False))


def ricker(t, f):
    a = (np.pi * f * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


n = 0
for s in SOILS:
    eps = 3 + 25 * np.mean([s["w_min"], s["w_max"]]) + 6 * s["clay"]
    v = 0.3 / np.sqrt(eps)                          # m/ns
    atten = 0.8 + 3 * (s["S"] > 0.5)
    t_ax = np.linspace(0, 12, D)                    # ns
    for cls in ["clean"] + list(CL):
        for j in range(a.clean if cls == "clean" else a.per_class):
            B = np.zeros((D, T))
            for tr in range(T):                     # ground reflection + noise
                B[:, tr] += 1.0 * ricker(t_ax - 1.5, 0.9) + 0.5 * ricker(t_ax - 5.5 - 0.2 * np.sin(tr / 15), 0.9)
            B += rng.randn(D, T) * 0.03 + 0.04 * rng.randn(D, 1)
            cx_tr, depth = -1.0, 0.0
            if cls != "clean":
                amp, hw, (d0, d1), streak = CL[cls]
                depth = rng.uniform(d0, d1); cx_tr = rng.uniform(20, T - 20)
                for tr in range(T):
                    dx = (tr - cx_tr) * SYNTH_TRACE_STEP_M
                    t0 = 1.5 + 2 * (np.sqrt((depth + hw) ** 2 + dx ** 2)) / v
                    B[:, tr] += amp * np.exp(-atten * (depth + hw)) * 3 * ricker(t_ax - t0, 0.9) * (1 + 0.2 * rng.randn())
                    if streak and abs(dx) < 0.01:
                        B[:, tr] += 0.5 * ricker(t_ax - (1.5 + 2 * 0.03 / v), 0.9)
            np.savez_compressed(os.path.join(a.out, f"{s['name']}_{cls}_{j:03d}.npz"), data=B.astype(np.float32),
                                soil_id=s["id"], soil_name=s["name"], cls=cls, cx_trace=cx_tr, depth_m=depth,
                                source="dummy", seed=n)
            n += 1
print("wrote", n, "dummy test scenes to", a.out)
