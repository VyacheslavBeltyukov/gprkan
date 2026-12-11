"""GPR preprocessing (numpy only). Profiles are arrays of shape (N, depth, traces)."""
import numpy as np
from .config import DEPTH_PADDED, TVG_ALPHA


def dead_trace_mask(x):
    """True where a trace (all depth samples) is exactly zero. x: (N, D, T) -> (N, T)."""
    return np.abs(x).max(axis=1) == 0


def fill_dead_traces(x, dead):
    """Replace dead traces by the nearest alive trace of the same profile (copy)."""
    x = x.copy()
    for i in range(x.shape[0]):
        d = dead[i]
        if not d.any():
            continue
        alive = np.flatnonzero(~d)
        if alive.size == 0:
            continue
        for t in np.flatnonzero(d):
            x[i, :, t] = x[i, :, alive[np.abs(alive - t).argmin()]]
    return x


def remove_background(x, dead=None):
    """Subtract the mean trace of every profile (removes direct wave / flat reflections)."""
    if dead is None:
        return x - x.mean(axis=2, keepdims=True)
    out = np.empty_like(x)
    for i in range(x.shape[0]):
        keep = ~dead[i] if (~dead[i]).any() else np.ones(x.shape[2], bool)
        out[i] = x[i] - x[i][:, keep].mean(axis=1, keepdims=True)
    return out


def apply_tvg(x, alpha=TVG_ALPHA):
    """Time-varying gain exp(alpha * k) along depth axis (axis 1)."""
    gain = np.exp(alpha * np.arange(x.shape[1]))[None, :, None]
    return x * gain


def fit_scale(x):
    """Max |x| over the (training) data -> divisor mapping data into [-1, 1]."""
    return float(np.abs(x).max()) or 1.0


def normalize(x, scale):
    return np.clip(x / scale, -1.0, 1.0)


def pad_depth(x, to=DEPTH_PADDED):
    pad = to - x.shape[1]
    if pad < 0:
        return x[:, :to]
    return np.pad(x, ((0, 0), (0, pad), (0, 0)), mode="edge")


def preprocess_profiles(x, tvg_alpha=TVG_ALPHA):
    """dead-trace fill -> background removal -> TVG. Returns (x, dead). Scaling is done later."""
    dead = dead_trace_mask(x)
    x = fill_dead_traces(x, dead)
    x = remove_background(x, dead)
    x = apply_tvg(x, tvg_alpha)
    return x.astype(np.float32), dead


def extract_patches(x, dead, width, step, max_dead_frac=0.25):
    """Sliding windows along the trace axis.

    Returns patches (M, depth, width), profile index (M,), start trace (M,).
    Windows with more than `max_dead_frac` dead traces are dropped.
    """
    P, I, S = [], [], []
    N, D, T = x.shape
    for i in range(N):
        for s in range(0, T - width + 1, step):
            if dead[i, s:s + width].mean() > max_dead_frac:
                continue
            P.append(x[i, :, s:s + width]); I.append(i); S.append(s)
    return np.stack(P).astype(np.float32), np.array(I), np.array(S)


def make_channels(patches, n_channels=1):
    """1 channel: amplitude. 3 channels: amplitude, envelope (Hilbert), horizontal gradient."""
    if n_channels == 1:
        return patches[:, None]
    from scipy.signal import hilbert
    env = np.abs(hilbert(patches, axis=1)).astype(np.float32)
    env = np.clip(env, 0, 1)
    gx = np.gradient(patches, axis=2).astype(np.float32)
    gx = np.clip(gx * 4, -1, 1)
    return np.stack([patches, env, gx], axis=1)
