"""Stage 7a: explainability metrics that need no PyTorch (attribution share, T-wave masking, bootstrap).

Three questions, kept separate on purpose
  1. WHERE does the attribution fall?   -> attribution_share(): fraction of |attribution| inside the T-wave
     windows, compared with CHANCE = the fraction of the recording the T-windows occupy.
  2. Does REMOVING the T-wave change the prediction?  -> mask_signal() flattens each T-wave (straight line
     between the samples just before and after it). Compared with a CONTROL that flattens the same amount
     of signal somewhere else (not T, not QRS). If the control changes the prediction as much, then the
     change says "the model dislikes any edit", not "the model uses the T-wave".
  3. Are the attributions a property of the TRAINED model?  (sanity checks, in explain.py, need PyTorch.)

What these cannot show: a high T-wave share and a large masking effect are evidence that the model uses the
T-wave region, which is physiologically plausible for potassium. They do not prove the model is right, and
they do not prove causation. Attribution methods are approximations; say so in the paper.

All arrays are (C, T): channels (leads) by time. A T-wave mask is (T,) boolean and is applied to every
channel (for the 12-lead model the Lead II windows are used for all leads, as in the feature baseline).
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import spearmanr, wilcoxon


# --------------------------------------------------------------------------------------------
# 1. attribution share
# --------------------------------------------------------------------------------------------
def attribution_share(attr: np.ndarray, mask: np.ndarray) -> dict:
    """attr (C, T) or (T,), mask (T,) bool. share = sum|attr| inside mask / sum|attr| overall."""
    a = np.abs(np.asarray(attr, dtype=float))
    a = a[None, :] if a.ndim == 1 else a
    mask = np.asarray(mask, dtype=bool)
    if a.shape[1] != mask.shape[0]:
        raise ValueError("attr and mask must have the same time length")
    total = a.sum()
    chance = float(mask.mean())
    if total <= 0 or not mask.any():
        return {"share": np.nan, "chance": chance, "ratio": np.nan}
    share = float(a[:, mask].sum() / total)
    return {"share": share, "chance": chance, "ratio": share / chance if chance > 0 else np.nan}


# --------------------------------------------------------------------------------------------
# 2. masking
# --------------------------------------------------------------------------------------------
def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous True runs as inclusive (start, end) pairs."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return []
    d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def mask_signal(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Flatten every masked run: replace it by a straight line between the sample before and the sample after.
    x (C, T) -> new array (x is not modified). Runs touching an end are held at the one available value."""
    x = np.asarray(x, dtype=float)
    out = x.copy()
    T = x.shape[1]
    for a, b in _runs(mask):
        left, right = max(a - 1, 0), min(b + 1, T - 1)
        n = b - a + 1
        if a == 0 and b == T - 1:
            out[:, a:b + 1] = 0.0
        elif a == 0:
            out[:, a:b + 1] = x[:, [right]]
        elif b == T - 1:
            out[:, a:b + 1] = x[:, [left]]
        else:
            w = np.linspace(0, 1, n + 2)[1:-1]
            out[:, a:b + 1] = x[:, [left]] * (1 - w) + x[:, [right]] * w
    return out


def qrs_mask(r_peaks: np.ndarray, n: int, fs: float, half_width_s: float = 0.08) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    hw = int(round(half_width_s * fs))
    for r in np.asarray(r_peaks, dtype=int):
        m[max(r - hw, 0): min(r + hw + 1, n)] = True
    return m


def control_mask(tmask: np.ndarray, qrs: np.ndarray, rng: np.random.Generator, tries: int = 300) -> np.ndarray | None:
    """A mask with the SAME shape/size as the T-wave mask, circularly shifted so it overlaps neither the
    T-waves nor the QRS complexes. None if no such shift exists (very fast heart rates)."""
    tmask, qrs = np.asarray(tmask, bool), np.asarray(qrs, bool)
    forbidden = tmask | qrs
    n = len(tmask)
    for s in rng.integers(1, n, size=tries):
        cand = np.roll(tmask, int(s))
        if not (cand & forbidden).any():
            return cand
    return None


def masking_summary(delta_t: np.ndarray, delta_c: np.ndarray) -> dict:
    """delta_* = prediction after masking minus prediction before (mEq/L), one entry per ECG, paired."""
    dt, dc = np.abs(np.asarray(delta_t, float)), np.abs(np.asarray(delta_c, float))
    ok = np.isfinite(dt) & np.isfinite(dc)
    dt, dc = dt[ok], dc[ok]
    out = {"n": int(len(dt)), "mean_abs_change_twave": float(dt.mean()) if len(dt) else np.nan,
           "mean_abs_change_control": float(dc.mean()) if len(dc) else np.nan}
    out["ratio"] = out["mean_abs_change_twave"] / out["mean_abs_change_control"] if len(dt) and dc.mean() > 0 else np.nan
    out["frac_twave_larger"] = float((dt > dc).mean()) if len(dt) else np.nan
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # all-zero differences
            out["wilcoxon_p"] = float(wilcoxon(dt, dc, alternative="greater").pvalue)
    except ValueError:                                   # all differences zero / too few pairs
        out["wilcoxon_p"] = np.nan
    return out


# --------------------------------------------------------------------------------------------
# sanity-check helper and bootstrap
# --------------------------------------------------------------------------------------------
def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation of |a| and |b| (flattened). 1 = identical ranking of important samples."""
    x, y = np.abs(np.asarray(a, float)).ravel(), np.abs(np.asarray(b, float)).ravel()
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).correlation)


def cluster_bootstrap_ci(values: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 0,
                         level: float = 0.95) -> tuple[float, float, float]:
    """Mean of `values` with a percentile bootstrap CI that resamples whole PATIENTS (groups), because one
    patient can contribute several ECGs. Returns (mean, lo, hi). NaN values are dropped first."""
    v, g = np.asarray(values, float), np.asarray(groups)
    ok = np.isfinite(v)
    v, g = v[ok], g[ok]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    ids, inv = np.unique(g, return_inverse=True)
    sums, counts = np.bincount(inv, weights=v), np.bincount(inv)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(v.mean()), float(lo), float(hi)
