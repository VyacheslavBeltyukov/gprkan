"""Run all gprMax inputs (B-scan = N traces + merge). Run INSIDE the gprMax environment.

  python gprmax_tools/run_batch.py --inputs gprmax_tools/inputs --jobs 3 --threads 4 [--gpu 0]

Written for gprMax 4.x (outputs are *.h5, merge tool is gprMax.toolboxes.Utilities.outputfiles_merge).
Skips scenes that already have a *_merged.h5. 70 traces x ~0.8 s is ~1 min per B-scan on 6 CPU threads.
"""
import argparse, glob, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", default="gprmax_tools/inputs")
ap.add_argument("--gpu", type=int, default=None)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--n", type=int, default=70)
ap.add_argument("--jobs", type=int, default=1, help="scenes simulated in parallel")
ap.add_argument("--threads", type=int, default=None, help="OpenMP threads per scene")
a = ap.parse_args()

files = [f for f in sorted(glob.glob(os.path.join(a.inputs, "*.in")))[: a.limit]
         if not os.path.exists(f[:-3] + "_merged.h5")]
env = dict(os.environ)
if a.threads:
    env["OMP_NUM_THREADS"] = str(a.threads)


def run(f):
    base = f[:-3]
    log = open(base + ".log", "w")
    cmd = [sys.executable, "-m", "gprMax", f, "-n", str(a.n)]
    if a.gpu is not None:
        cmd += ["-gpu", str(a.gpu)]
    subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    subprocess.run([sys.executable, "-m", "gprMax.toolboxes.Utilities.outputfiles_merge", base, "--remove-files"],
                   check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    log.close()
    os.remove(base + ".log")
    return f


t0 = time.time()
print(f"{len(files)} scenes to simulate", flush=True)
with ThreadPoolExecutor(a.jobs) as ex:
    futs = {ex.submit(run, f): f for f in files}
    for i, fu in enumerate(as_completed(futs)):
        f = futs[fu]
        try:
            fu.result()
            el = time.time() - t0
            print(f"[{i + 1}/{len(files)}] {os.path.basename(f)}  ({el / 60:.1f} min, "
                  f"ETA {el / (i + 1) * (len(files) - i - 1) / 60:.0f} min)", flush=True)
        except subprocess.CalledProcessError:
            print(f"[{i + 1}/{len(files)}] FAILED {os.path.basename(f)} - see {f[:-3]}.log", flush=True)
