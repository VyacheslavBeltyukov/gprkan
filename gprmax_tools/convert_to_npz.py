"""Convert merged gprMax 4.x outputs (*_merged.h5) to compact .npz (depth 170 x traces 70) for the gprkan pipeline.
Needs h5py + numpy + scipy (use the gprMax env), exchange is via npz so the torch env stays separate.

  python gprmax_tools/convert_to_npz.py --inputs gprmax_tools/inputs --out data/synth
"""
import argparse, glob, json, os
import numpy as np, h5py
from scipy.signal import resample

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", default="gprmax_tools/inputs")
ap.add_argument("--out", default="data/synth")
ap.add_argument("--samples", type=int, default=170)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
n = 0
for jf in sorted(glob.glob(os.path.join(a.inputs, "*.json"))):
    meta = json.load(open(jf)); base = jf[:-5]
    mf = base + "_merged.h5"
    if not os.path.exists(mf):
        continue
    with h5py.File(mf, "r") as h:
        ez = np.array(h["rxs/rx1/Ez"])               # (iterations, traces)
    ez = resample(ez, a.samples, axis=0).astype(np.float32)
    np.savez_compressed(os.path.join(a.out, meta["name"] + ".npz"), data=ez, soil_id=meta["soil_id"],
                        soil_name=meta["soil_name"], cls=meta["cls"], cx_trace=meta["cx_trace"],
                        depth_m=meta["depth_m"], source="gprmax", seed=meta["seed"])
    n += 1
print("converted", n, "scenes ->", a.out)
