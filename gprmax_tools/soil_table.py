"""Physical properties of the six simulated soils, computed with the SAME Peplinski implementation gprMax uses
(gprMax/materials.py, PeplinskiSoil.calculate_properties; Peplinski et al., IEEE TGRS 33(3), 1995,
doi:10.1109/36.387598). Run in the gprMax environment:

  python gprmax_tools/soil_table.py --out results/soil_table.csv

Columns: water fraction mv, relative permittivity eps' (real part as gprMax builds it), effective conductivity,
wave speed v = c / sqrt(eps'), wavelength at the 900 MHz centre frequency and at ~2.5 GHz (upper band edge of a
900 MHz Ricker), FDTD cells per wavelength for dx = 4 mm, low-loss attenuation and two-way time to 0.25 m.
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gprkan.config import SOILS
from gprMax.materials import calculate_water_properties

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/soil_table.csv")
ap.add_argument("--dx", type=float, default=0.004)
a = ap.parse_args()

C0, EPS0, MU0 = 299792458.0, 8.8541878128e-12, 4e-7 * np.pi
watereri, waterer, watertau, _ = calculate_water_properties(25, 0)
w = 2 * np.pi * 1.3e9
erealw = watereri + (waterer - watereri) / (1 + (w * watertau) ** 2)


def peplinski(S, C, rb, rs, mv):
    """eps' and effective conductivity exactly as gprMax PeplinskiSoil.calculate_properties."""
    al = 0.65
    es = (1.01 + 0.44 * rs) ** 2 - 0.062
    b1 = 1.2748 - 0.519 * S - 0.152 * C
    b2 = 1.33797 - 0.603 * S - 0.166 * C
    sigf = 0.0467 + 0.2204 * rb - 0.411 * S + 0.6614 * C
    er = (1 + (rb / rs) * (es ** al - 1) + mv ** b1 * erealw ** al - mv) ** (1 / al)
    er = 1.15 * er - 0.68
    sig = mv ** (b2 / al) * (sigf * (rs - rb)) / (rs * mv)
    return er, sig


rows = []
for s in SOILS:
    for tag, mv in (("min", s["w_min"]), ("mid", 0.5 * (s["w_min"] + s["w_max"])), ("max", s["w_max"])):
        er, sig = peplinski(s["sand"], s["clay"], s["rho_b"], s["rho_s"], mv)
        v = C0 / np.sqrt(er)
        att = sig / 2 * np.sqrt(MU0 / (EPS0 * er)) * 8.686          # dB/m, low-loss approximation
        rows.append(dict(soil=s["name"], S_index=s["S"], sand=s["sand"], clay=s["clay"], rho_b=s["rho_b"],
                         mv_point=tag, mv=round(mv, 3), eps_real=er, sigma_S_per_m=sig, v_cm_per_ns=v / 1e7,
                         lambda_900MHz_cm=v / 900e6 * 100, lambda_2p5GHz_cm=v / 2.5e9 * 100,
                         cells_per_lambda_2p5GHz=v / 2.5e9 / a.dx, atten_dB_per_m=att,
                         twt_to_0p25m_ns=2 * 0.25 / v * 1e9))
T = pd.DataFrame(rows).round(3)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
T.to_csv(a.out, index=False)
pd.set_option("display.width", 250)
print(T.to_string(index=False))
