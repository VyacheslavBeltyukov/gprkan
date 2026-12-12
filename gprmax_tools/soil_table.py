"""Physical properties of the six simulated soils, computed with the SAME Peplinski implementation gprMax uses
(gprMax/materials.py, PeplinskiSoil.calculate_properties; Peplinski et al., IEEE TGRS 33(3), 1995,
doi:10.1109/36.387598). Run in the gprMax environment:

  python gprmax_tools/soil_table.py --out results/soil_table.csv

gprMax turns every moisture bin into a one-pole Debye material: eps_inf = eps' - mv^(b2/a) * d_eps_water,
d_eps = mv^(b2/a) * d_eps_water, tau = tau_water (25 C, zero salinity), plus the effective conductivity sigma.
Columns: water fraction mv, static eps' (as gprMax builds it), effective conductivity, complex permittivity at 900 MHz
(eps'_900, eps''_900 = Debye water relaxation + conductivity), wave speed and wavelength, FDTD cells per wavelength
for dx = 4 mm, attenuation at 900 MHz from the full complex permittivity (atten_dB_per_m) and, for reference, the
conductivity-only low-loss value used in the first draft (atten_sigma_only_dB_per_m), two-way time to 0.25 m.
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
    """eps', effective conductivity and Debye d_eps exactly as gprMax PeplinskiSoil.calculate_properties."""
    al = 0.65
    es = (1.01 + 0.44 * rs) ** 2 - 0.062
    b1 = 1.2748 - 0.519 * S - 0.152 * C
    b2 = 1.33797 - 0.603 * S - 0.166 * C
    sigf = 0.0467 + 0.2204 * rb - 0.411 * S + 0.6614 * C
    er = (1 + (rb / rs) * (es ** al - 1) + mv ** b1 * erealw ** al - mv) ** (1 / al)
    er = 1.15 * er - 0.68
    sig = mv ** (b2 / al) * (sigf * (rs - rb)) / (rs * mv)
    deps = mv ** (b2 / al) * (waterer - watereri)
    return er, sig, deps


rows = []
for s in SOILS:
    for tag, mv in (("min", s["w_min"]), ("mid", 0.5 * (s["w_min"] + s["w_max"])), ("max", s["w_max"])):
        er, sig, deps = peplinski(s["sand"], s["clay"], s["rho_b"], s["rho_s"], mv)
        wf = 2 * np.pi * 900e6
        eps_c = (er - deps) + deps / (1 + 1j * wf * watertau) - 1j * sig / (wf * EPS0)   # gprMax Debye material
        k = wf / C0 * np.sqrt(eps_c)                                  # complex wavenumber, Im < 0 = loss
        v = wf / k.real
        att = -k.imag * 8.686                                         # dB/m at 900 MHz, full complex permittivity
        att_sig = sig / 2 * np.sqrt(MU0 / (EPS0 * er)) * 8.686        # conductivity only, low-loss (first draft)
        rows.append(dict(soil=s["name"], S_index=s["S"], sand=s["sand"], clay=s["clay"], rho_b=s["rho_b"],
                         mv_point=tag, mv=round(mv, 3), eps_real=er, sigma_S_per_m=sig,
                         eps_real_900MHz=eps_c.real, eps_imag_900MHz=-eps_c.imag, v_cm_per_ns=v / 1e7,
                         lambda_900MHz_cm=v / 900e6 * 100, lambda_2p5GHz_cm=v / 2.5e9 * 100,
                         cells_per_lambda_2p5GHz=v / 2.5e9 / a.dx, atten_dB_per_m=att,
                         atten_sigma_only_dB_per_m=att_sig,
                         twt_to_0p25m_ns=2 * 0.25 / v * 1e9))
T = pd.DataFrame(rows).round(3)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
T.to_csv(a.out, index=False)
pd.set_option("display.width", 250)
print(T.to_string(index=False))
