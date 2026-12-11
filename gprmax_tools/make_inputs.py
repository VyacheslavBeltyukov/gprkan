"""Generate gprMax 2D (TMz) input files: 6 soils x object classes x random geometries.

Run in ANY python (needs only numpy). Output: gprmax_tools/inputs/*.in and *.json (ground truth).
NOTE: the mine models (sizes, materials) are simplified 2-D cross-sections and are ASSUMPTIONS
to be replaced by values from the literature / the real mine specifications before publication.
Check command syntax against the installed gprMax version (docs.gprmax.com) - see README.
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gprkan.config import SOILS

DX = 0.004
DOMAIN = (1.6, 0.7)          # x, y (m)
GROUND_Y = 0.5               # soil occupies y in [0, GROUND_Y]
N_TRACES, STEP = 70, 0.02
X0 = 0.1
ANT_Y = 0.58
TIME_WINDOW = 12e-9
FREQ = 900e6

MATS = """#material: 3.0 0.0 1.0 0.0 plastic
#material: 3.0 1e-9 1.0 0.0 explosive
#material: 7.0 0.001 1.0 0.0 stone
"""


def box(x1, y1, x2, y2, m):
    return f"#box: {x1:.4f} {y1:.4f} 0 {x2:.4f} {y2:.4f} {DX} {m}\n"


def cyl(x, y, r, m):
    return f"#cylinder: {x:.4f} {y:.4f} 0 {x:.4f} {y:.4f} {DX} {r:.4f} {m}\n"


def object_block(cls, cx, top_depth, rng):
    """Return (gprMax commands, info). Coordinates: y = GROUND_Y - depth."""
    s = ""
    yt = GROUND_Y - top_depth
    if cls == "AT":                      # anti-tank: large plastic case, explosive fill, central metal fuze
        w, h = rng.uniform(0.26, 0.32), rng.uniform(0.09, 0.12)
        s += box(cx - w / 2, yt - h, cx + w / 2, yt, "plastic")
        s += box(cx - w / 2 + 0.02, yt - h + 0.015, cx + w / 2 - 0.02, yt - 0.015, "explosive")
        s += box(cx - 0.02, yt - 0.03, cx + 0.02, yt - 0.005, "pec")
    elif cls in ("AP", "BAP"):           # anti-personnel (BAP: + vertical metal trip wire to near the surface)
        w, h = rng.uniform(0.07, 0.10), rng.uniform(0.035, 0.05)
        s += box(cx - w / 2, yt - h, cx + w / 2, yt, "plastic")
        s += box(cx - w / 2 + 0.01, yt - h + 0.008, cx + w / 2 - 0.01, yt - 0.008, "explosive")
        s += box(cx - 0.005, yt - 0.012, cx + 0.005, yt, "pec")
        if cls == "BAP":
            wire_top = GROUND_Y - 0.01
            s += box(cx - 0.002, yt, cx + 0.002, wire_top, "pec")
    elif cls == "M14":                   # small, almost metal-free plastic AP
        w, h = 0.056, 0.04
        s += box(cx - w / 2, yt - h, cx + w / 2, yt, "plastic")
        s += box(cx - 0.002, yt - 0.008, cx + 0.002, yt, "pec")
    elif cls == "clutter":
        if rng.rand() < 0.6:             # stone
            r = rng.uniform(0.02, 0.05)
            s += cyl(cx, yt - r, r, "stone")
        else:                            # air void
            w, h = rng.uniform(0.04, 0.08), rng.uniform(0.03, 0.05)
            s += box(cx - w / 2, yt - h, cx + w / 2, yt, "free_space")
    return s


DEPTH_RANGE = dict(AT=(0.05, 0.15), AP=(0.02, 0.10), BAP=(0.03, 0.10), M14=(0.02, 0.08), clutter=(0.03, 0.15))


def make_one(soil, cls, seed, name):
    rng = np.random.RandomState(seed)
    cx = rng.uniform(X0 + 0.55, X0 + (N_TRACES - 1) * STEP - 0.55)    # keep object away from scan ends
    depth = rng.uniform(*DEPTH_RANGE[cls]) if cls != "clean" else 0.0
    soil_cmd = (f"#soil_peplinski: {soil['sand']} {soil['clay']} {soil['rho_b']} {soil['rho_s']} "
                f"{soil['w_min']} {soil['w_max']} soil\n")
    txt = f"""#title: {name}
#domain: {DOMAIN[0]} {DOMAIN[1]} {DX}
#dx_dy_dz: {DX} {DX} {DX}
#time_window: {TIME_WINDOW}
{MATS}{soil_cmd}#fractal_box: 0 0 0 {DOMAIN[0]} {GROUND_Y} {DX} 1.5 1 1 1 50 soil soilbox {seed}
{object_block(cls, cx, depth, rng) if cls != 'clean' else ''}#waveform: ricker 1 {FREQ:.0f} wave
#hertzian_dipole: z {X0} {ANT_Y} 0 wave
#rx: {X0 + 0.0} {ANT_Y} 0
#src_steps: {STEP} 0 0
#rx_steps: {STEP} 0 0
"""
    meta = dict(name=name, soil_id=soil["id"], soil_name=soil["name"], cls=cls, cx_m=cx,
                cx_trace=(cx - X0) / STEP, depth_m=depth, seed=seed, n_traces=N_TRACES,
                time_window=TIME_WINDOW, ground_y=GROUND_Y, ant_y=ANT_Y)
    return txt, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="gprmax_tools/inputs")
    ap.add_argument("--per-class", type=int, default=10, help="B-scans per (soil, class)")
    ap.add_argument("--clean", type=int, default=12, help="clean B-scans per soil")
    ap.add_argument("--classes", nargs="+", default=["clutter", "AT", "AP", "BAP"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    k = a.seed * 100000
    n = 0
    for soil in SOILS:
        plan = [("clean", a.clean)] + [(c, a.per_class) for c in a.classes]
        for cls, cnt in plan:
            for j in range(cnt):
                k += 1
                name = f"{soil['name']}_{cls}_{j:03d}"
                txt, meta = make_one(soil, cls, k, name)
                open(os.path.join(a.out, name + ".in"), "w").write(txt)
                json.dump(meta, open(os.path.join(a.out, name + ".json"), "w"), indent=1)
                n += 1
    print(f"wrote {n} input files to {a.out}")
