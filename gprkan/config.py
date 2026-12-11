"""Shared constants: soil table (Peplinski parameters), class names, preprocessing defaults.

The six soils reproduce the soil conditions (S = 0 ... 1) of the magnetometer
Mine_Dataset used in the first paper. The Peplinski parameters are a PROPOSED
starting point (typical literature ranges) and must be validated/cited before
publication.
"""

SOILS = [
    # id, name,             S,   moisture, composition, sand, clay, rho_b, rho_s, w_min, w_max
    dict(id=0, name="dry_sandy",   S=0.0, moisture="dry",   comp="sandy", sand=0.85, clay=0.05, rho_b=1.6, rho_s=2.66, w_min=0.01, w_max=0.05),
    dict(id=1, name="dry_humus",   S=0.2, moisture="dry",   comp="humus", sand=0.40, clay=0.10, rho_b=1.2, rho_s=2.66, w_min=0.02, w_max=0.08),
    dict(id=2, name="dry_limy",    S=0.4, moisture="dry",   comp="limy",  sand=0.40, clay=0.15, rho_b=1.5, rho_s=2.71, w_min=0.02, w_max=0.06),
    dict(id=3, name="humid_sandy", S=0.6, moisture="humid", comp="sandy", sand=0.85, clay=0.05, rho_b=1.6, rho_s=2.66, w_min=0.15, w_max=0.25),
    dict(id=4, name="humid_humus", S=0.8, moisture="humid", comp="humus", sand=0.40, clay=0.10, rho_b=1.2, rho_s=2.66, w_min=0.25, w_max=0.35),
    dict(id=5, name="humid_limy",  S=1.0, moisture="humid", comp="limy",  sand=0.40, clay=0.15, rho_b=1.5, rho_s=2.71, w_min=0.15, w_max=0.25),
]
SOIL_NAMES = [s["name"] for s in SOILS]

# object classes present in synthetic data
ALL_CLASSES = ["clean", "clutter", "AT", "AP", "BAP", "M14"]
DEFAULT_MINE_CLASSES = ["clutter", "AT", "AP", "BAP"]   # + "M14" via --with-m14

# preprocessing (as in the author's notebook)
DEPTH_SAMPLES = 170
DEPTH_PADDED = 176
TVG_ALPHA = 0.015

# real-data patching (profile has 440 traces)
REAL_PATCH_W, REAL_PATCH_STEP = 32, 17
# synthetic patching (profile has 70 traces)
SYNTH_PATCH_W, SYNTH_PATCH_STEP = 32, 12
SYNTH_TRACES = 70
SYNTH_TRACE_STEP_M = 0.02
