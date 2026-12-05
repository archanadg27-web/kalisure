"""Stage 2c: T-wave window detection (neurokit2) with validation and a labelled fallback.

What we need for later stages
  * Stage 4: T-wave amplitude / slope / QT features  -> needs onset, peak, offset per beat
  * Stage 7: masking test + attribution share         -> needs a True/False mask of "inside a T-wave"

How it works
  1. A *delineator* finds R peaks and T-wave onset/peak/offset per beat. The default one calls
     neurokit2 (nk.ecg_peaks + nk.ecg_delineate, DWT method). Delineators are pluggable, which is
     how the tests exercise all the logic below without needing neurokit2.
  2. Each beat's T-wave is VALIDATED (right order, after the R peak, before the next R peak,
     plausible duration). A beat that fails gets a rough fallback window instead, and is marked
     `from_fallback=True`. Always report the fallback share: if it is high, the delineation is not
     trustworthy on that data and the T-wave results (RQ3) should be treated with caution.
  3. If the delineator crashes or finds nothing, everything falls back and `note` says why.

Run detection on ONE lead at a time (the lead the model will use), so a Lead I model never uses
information from another lead.

The fallback window is a textbook approximation (T-wave between ~0.15*sqrt(RR) and ~0.37*sqrt(RR)
after the R peak, Bazett-style scaling). It is NOT a measurement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .quality import simple_r_peaks

# delineator(sig_1d, fs) -> dict with arrays (all same length, one entry per R peak):
#   r_peaks (int), qrs_onsets / t_onsets / t_peaks / t_offsets (float, NaN where not found)
Delineator = Callable[[np.ndarray, float], dict]

_DEFAULTS = {"min_duration_s": 0.08, "max_duration_s": 0.60, "min_onset_after_r_s": 0.04, "method": "dwt"}


@dataclass
class TWaveResult:
    fs: float
    n_samples: int
    r_peaks: np.ndarray            # (beats,) int
    qrs_onsets: np.ndarray         # (beats,) float, NaN if unavailable (needed for QT in Stage 4)
    t_onsets: np.ndarray           # (beats,) int
    t_peaks: np.ndarray            # (beats,) int
    t_offsets: np.ndarray          # (beats,) int
    from_fallback: np.ndarray      # (beats,) bool, True = rough fallback window, not a delineation
    method: str                    # "neurokit2-<method>" | "custom" | "fallback-only"
    note: str = ""                 # why a fallback happened (e.g. an exception message)

    @property
    def n_beats(self) -> int:
        return len(self.r_peaks)

    @property
    def fallback_fraction(self) -> float:
        return float(self.from_fallback.mean()) if self.n_beats else float("nan")

    def mask(self) -> np.ndarray:
        """Boolean array (n_samples,): True inside any beat's [t_onset, t_offset] (inclusive)."""
        m = np.zeros(self.n_samples, dtype=bool)
        for on, off in zip(self.t_onsets, self.t_offsets):
            m[on: off + 1] = True
        return m


# ------------------------------------------------------------------------------------------
# Delineators
# ------------------------------------------------------------------------------------------
def make_neurokit_delineator(method: str = "dwt") -> Delineator:
    """Delineator backed by neurokit2. Needs `pip install neurokit2`."""
    import neurokit2 as nk  # imported here so the rest of KaliSure works without it

    def delineate(sig: np.ndarray, fs: float) -> dict:
        sig = np.asarray(sig, dtype=np.float64)
        _, info = nk.ecg_peaks(sig, sampling_rate=int(fs), method="neurokit")
        r = np.asarray(info["ECG_R_Peaks"], dtype=int)
        nan = np.full(len(r), np.nan)
        out = {"r_peaks": r, "qrs_onsets": nan, "t_onsets": nan, "t_peaks": nan, "t_offsets": nan}
        if len(r) < 2:
            return out
        _, waves = nk.ecg_delineate(sig, r, sampling_rate=int(fs), method=method, show=False)

        def arr(key: str) -> np.ndarray:
            v = waves.get(key)
            a = np.full(len(r), np.nan) if v is None else np.asarray(v, dtype=float)
            return a if len(a) == len(r) else np.full(len(r), np.nan)   # misaligned -> unusable

        out.update(qrs_onsets=arr("ECG_R_Onsets"), t_onsets=arr("ECG_T_Onsets"),
                   t_peaks=arr("ECG_T_Peaks"), t_offsets=arr("ECG_T_Offsets"))
        return out

    return delineate


def fallback_delineator(sig: np.ndarray, fs: float) -> dict:
    """No T-wave delineation at all: own R-peak finder, every T-wave left for the fallback window."""
    r = simple_r_peaks(sig, fs)
    nan = np.full(len(r), np.nan)
    return {"r_peaks": r, "qrs_onsets": nan, "t_onsets": nan, "t_peaks": nan, "t_offsets": nan}


# ------------------------------------------------------------------------------------------
# Main function
# ------------------------------------------------------------------------------------------
def _fallback_window(sig: np.ndarray, r: int, rr_s: float, fs: float, n: int):
    """Rough T-window for one beat. Returns (onset, peak, offset) ints or None if it doesn't fit."""
    rr_s = float(np.clip(rr_s, 0.3, 2.0))
    on = int(r + 0.15 * np.sqrt(rr_s) * fs)
    off = int(r + 0.37 * np.sqrt(rr_s) * fs)
    off = min(off, n - 1)
    if off - on < 3 or on >= n:
        return None
    seg = sig[on: off + 1] - sig[on]
    return on, on + int(np.argmax(np.abs(seg))), off


def detect_twave_windows(sig: np.ndarray, fs: float, tcfg: dict | None = None,
                         delineator: Delineator | None = None) -> TWaveResult:
    """Detect T-wave windows in ONE lead (1-D, already filtered, at `fs` Hz)."""
    tcfg = {**_DEFAULTS, **(tcfg or {})}
    sig = np.asarray(sig, dtype=np.float64)
    n = len(sig)

    if delineator is None:
        delineator = make_neurokit_delineator(tcfg["method"])
        method = f"neurokit2-{tcfg['method']}"
    else:
        method = "fallback-only" if delineator is fallback_delineator else "custom"

    note = ""
    try:
        d = delineator(sig, fs)
        r = np.asarray(d["r_peaks"], dtype=int)
    except Exception as e:  # any delineator failure -> use fallback, but say so
        note = f"delineator failed: {type(e).__name__}: {e}"
        d, r = None, np.array([], dtype=int)

    if len(r) < 2:                       # delineator gave nothing usable -> own R peaks
        if not note:
            note = "delineator found fewer than 2 R peaks; used own R-peak finder"
        r = simple_r_peaks(sig, fs)
        d = None
        method = "fallback-only"

    nan = np.full(len(r), np.nan)

    def get(key: str) -> np.ndarray:
        if d is None:
            return nan
        a = np.asarray(d.get(key, nan), dtype=float)
        return a if len(a) == len(r) else nan

    qrs_on, t_on, t_pk, t_off = get("qrs_onsets"), get("t_onsets"), get("t_peaks"), get("t_offsets")
    rr_med = float(np.median(np.diff(r)) / fs) if len(r) > 1 else 0.8

    rows = []                            # (r, qrs_on, onset, peak, offset, from_fallback)
    for i, ri in enumerate(r):
        nxt = r[i + 1] if i + 1 < len(r) else n
        on, pk, off = t_on[i], t_pk[i], t_off[i]
        valid = (
            np.isfinite([on, pk, off]).all()
            and ri + tcfg["min_onset_after_r_s"] * fs <= on <= pk <= off < nxt
            and tcfg["min_duration_s"] <= (off - on) / fs <= tcfg["max_duration_s"]
            and off < n
        )
        if valid:
            rows.append((ri, qrs_on[i], int(on), int(pk), int(off), False))
            continue
        rr = (nxt - ri) / fs if i + 1 < len(r) else rr_med
        fb = _fallback_window(sig, ri, rr, fs, n)
        if fb is not None:
            rows.append((ri, qrs_on[i], fb[0], fb[1], fb[2], True))

    def col(j, dtype):
        return np.array([row[j] for row in rows], dtype=dtype)

    return TWaveResult(
        fs=fs, n_samples=n, r_peaks=col(0, int), qrs_onsets=col(1, float),
        t_onsets=col(2, int), t_peaks=col(3, int), t_offsets=col(4, int),
        from_fallback=col(5, bool), method=method, note=note,
    )
