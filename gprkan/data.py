"""Dataset loading, patch labelling and splitting."""
import glob, os
import numpy as np
from .config import *
from . import preprocess as pp


def load_real(path):
    """Real dataset 20170621_deg0_HHVV.npy: dict(data=(66,170,440), ground_truth=(66,), param=...).
    ground_truth: 0 = clean soil profile (12), 1 = profile with buried object(s) (54).
    NOTE: the label is per profile, not per trace -> patch labels from object profiles are WEAK."""
    d = np.load(path, allow_pickle=True).item()
    return d["data"].astype(np.float64), d["ground_truth"].astype(int), d["param"]


def load_synth(folder):
    """Load all *.npz written by gprmax_tools/convert_to_npz.py (or scripts/make_dummy_data_for_tests.py, test data only)."""
    files = sorted(glob.glob(os.path.join(folder, "*.npz")))
    if not files:
        raise FileNotFoundError(f"no .npz in {folder}")
    X, soil, cls, cx, depth, src = [], [], [], [], [], []
    for f in files:
        z = np.load(f, allow_pickle=True)
        X.append(z["data"]); soil.append(int(z["soil_id"])); cls.append(str(z["cls"]))
        cx.append(float(z["cx_trace"])); depth.append(float(z["depth_m"])); src.append(str(z["source"]))
    return dict(x=np.stack(X).astype(np.float64), soil=np.array(soil), cls=np.array(cls),
                cx=np.array(cx), depth=np.array(depth), source=np.array(src), files=files)


def label_synth_patches(profile_idx, start, width, cls, cx, classes):
    """Patch label: 'clean' profile -> 0; object profile -> class id if the object centre lies in the
    middle half of the window, else -1 (ambiguous, ignored). classes = ['clean', ...]."""
    y = np.full(len(profile_idx), -1, int)
    for k, (i, s) in enumerate(zip(profile_idx, start)):
        c = cls[i]
        if c not in classes:
            continue
        if c == "clean":
            y[k] = 0
        elif s + width * 0.25 <= cx[i] < s + width * 0.75:
            y[k] = classes.index(c)
    return y


def group_kfold(groups, k, seed=0, stratify=None):
    """Return list of (train_idx, test_idx) over sample indices, never splitting a group.
    `groups` : group id per sample. `stratify` : label per GROUP-first-occurrence (optional)."""
    rng = np.random.RandomState(seed)
    ug = np.unique(groups)
    if stratify is not None:
        # stratify by group label: deal groups of each label round-robin into folds
        lab = {g: stratify[np.flatnonzero(groups == g)[0]] for g in ug}
        fold_of = {}
        for l in sorted(set(lab.values())):
            gs = [g for g in ug if lab[g] == l]
            rng.shuffle(gs)
            for j, g in enumerate(gs):
                fold_of[g] = j % k
    else:
        perm = rng.permutation(ug)
        fold_of = {g: j % k for j, g in enumerate(perm)}
    f = np.array([fold_of[g] for g in groups])
    return [(np.flatnonzero(f != j), np.flatnonzero(f == j)) for j in range(k)]
