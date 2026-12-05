"""Stage 2a: signal cleaning (filtering, resampling, fixed length) and lead selection.

Design choices (explained briefly):
* Filtering is ZERO-PHASE (forward + backward). A normal filter delays the signal by a frequency-
  dependent amount, which would shift and distort the T-wave. Zero-phase keeps timing intact.
* We filter at the ORIGINAL sampling rate, then resample (so the 40 Hz low-pass also acts as the
  anti-aliasing filter).
* We do NOT scale each ECG to unit amplitude: T-wave height in millivolts is exactly the kind of
  information we want to keep. Any global scaling is learned from the training set later (Stage 5).
"""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from .data.base import LEAD_NAMES

# The three input configurations compared in RQ1.
LEAD_CONFIGS: dict[str, list[str]] = {
    "12lead": list(LEAD_NAMES),
    "I": ["I"],
    "II": ["II"],
}


def bandpass(x: np.ndarray, fs: float, low_hz: float = 0.5, high_hz: float = 40.0, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass along axis 0 (time). Works on (n,) or (n, leads)."""
    if not 0 < low_hz < high_hz < fs / 2:
        raise ValueError(f"Need 0 < low ({low_hz}) < high ({high_hz}) < Nyquist ({fs / 2}) Hz.")
    sos = butter(order, [low_hz, high_hz], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=0)


def highpass(x: np.ndarray, fs: float, cutoff_hz: float, order: int = 4) -> np.ndarray:
    """Zero-phase high-pass (used by the noise estimate in quality.py)."""
    if not 0 < cutoff_hz < fs / 2:
        raise ValueError("High-pass cutoff must be below Nyquist.")
    sos = butter(order, cutoff_hz, btype="high", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=0)


def resample(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Polyphase resampling along axis 0. Rates must be whole numbers (e.g. 100/250/500 Hz)."""
    if int(fs_in) != fs_in or int(fs_out) != fs_out:
        raise ValueError("Sampling rates must be whole numbers.")
    fs_in, fs_out = int(fs_in), int(fs_out)
    if fs_in == fs_out:
        return x
    g = gcd(fs_in, fs_out)
    return resample_poly(x, fs_out // g, fs_in // g, axis=0)


def fix_length(x: np.ndarray, n: int) -> np.ndarray:
    """Crop (keep the start) or zero-pad (at the end) along axis 0 to exactly n samples."""
    if x.shape[0] >= n:
        return x[:n]
    pad = [(0, n - x.shape[0])] + [(0, 0)] * (x.ndim - 1)
    return np.pad(x, pad)


def select_leads(x: np.ndarray, lead_config: str, lead_names: list[str] = LEAD_NAMES) -> np.ndarray:
    """Pick the leads of a configuration from an array whose LAST axis is the 12 leads.

    "12lead" -> all 12, "I" -> Lead I only, "II" -> Lead II only. Output keeps a lead axis
    (shape (..., 1) for single leads) so the model code is the same for every configuration.
    """
    if lead_config not in LEAD_CONFIGS:
        raise ValueError(f"Unknown lead config '{lead_config}'. Use one of {list(LEAD_CONFIGS)}.")
    idx = [lead_names.index(l) for l in LEAD_CONFIGS[lead_config]]
    return x[..., idx]


def preprocess_record(raw: np.ndarray, fs_in: float, pcfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Clean one raw ECG (n, 12) in mV -> (clean (T, 12) float32 at target_fs, non-finite-lead mask).

    Order: replace NaN/inf by 0 (remembering which leads had them) -> band-pass at native rate
    -> resample -> fix length. Leads that contained NaN are flagged so quality screening can reject them.
    """
    raw = np.asarray(raw, dtype=np.float64)
    nonfinite = ~np.isfinite(raw).all(axis=0)
    x = np.where(np.isfinite(raw), raw, 0.0)

    bp = pcfg["bandpass"]
    x = bandpass(x, fs_in, bp["low_hz"], bp["high_hz"], bp["order"])
    x = resample(x, fs_in, pcfg["target_fs"])
    x = fix_length(x, int(round(pcfg["target_fs"] * pcfg["duration_s"])))
    return x.astype(np.float32), nonfinite
