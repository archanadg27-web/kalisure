"""Stage 4a: hand-crafted T-wave features for the baseline model.

For every ECG and every lead we compute ONE number per feature (the median over beats):

  t_amp        T-peak height above the isoelectric reference (mV, signed: negative = inverted T)
  t_abs_amp    |t_amp|
  t_area       area of the T-wave window above the reference (mV*s)
  t_width      T onset -> T offset (s)                       [delineated beats only]
  t_up         steepest rise towards the T peak (mV/s)       [delineated beats only]
  t_down       steepest fall after the T peak (mV/s)         [delineated beats only]
  t_rise_frac  (peak - onset) / (offset - onset): 0.5 = symmetric  [delineated beats only]
  qt, qtc      QRS onset -> T offset (s) and Bazett-corrected   [delineated beats with a QRS onset]
  r_amp        R-peak height above the reference (mV)
  t_r_ratio    t_amp / r_amp (empty if the R wave is tiny)
  hr           heart rate from this lead's own R peaks (bpm)

"Delineated beats only" = beats where neurokit2 itself found the T-wave. Beats that got the rough
fallback window (see twave.py) still contribute amplitude/area, but NOT timing/slope/QT, because those
would just echo the fallback's textbook assumptions.

Lead independence (important for RQ1): features of Lead I use ONLY Lead I (its own R peaks and
T-wave windows); features of Lead II use ONLY Lead II. The other ten leads are measured inside the
T-wave windows found on the reference lead (II), because delineating all 12 leads separately is
slow; this means only the 12-lead configuration ever sees "Lead II timing on another lead".

Units: mV, seconds, mV/s. Amplitudes are NOT normalised on purpose: absolute T-wave height is
the signal. Missing values stay as NaN (the models handle them).
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .data.base import LEAD_NAMES
from .twave import Delineator, TWaveResult, detect_twave_windows
from .utils import resolve_path

FEATURE_NAMES = ["t_amp", "t_abs_amp", "t_area", "t_width", "t_up", "t_down", "t_rise_frac",
                 "qt", "qtc", "r_amp", "t_r_ratio", "hr"]
FEATURES_VERSION = 1


def _nanmedian(values: list) -> float:
    a = np.asarray(values, dtype=float)
    if a.size == 0 or np.isnan(a).all():
        return float("nan")
    return float(np.nanmedian(a))


def lead_features(sig: np.ndarray, fs: float, res: TWaveResult, fcfg: dict) -> dict:
    """Features of one lead from T-wave windows `res` (see module docstring)."""
    sig = np.asarray(sig, dtype=np.float64)
    n = len(sig)
    grad = np.gradient(sig) * fs                                   # mV/s
    b_lo, b_hi = fcfg["baseline_window_s"]
    per_beat: dict[str, list] = {k: [] for k in FEATURE_NAMES if k != "hr"}
    rr_med = float(np.median(np.diff(res.r_peaks)) / fs) if res.n_beats > 1 else float("nan")

    for i in range(res.n_beats):
        r, on, pk, off = int(res.r_peaks[i]), int(res.t_onsets[i]), int(res.t_peaks[i]), int(res.t_offsets[i])
        a, b = int(r + b_lo * fs), int(r + b_hi * fs)
        if a < 0 or b <= a or off >= n or not (on <= pk <= off):
            continue                                               # beat too close to the signal edge
        base = float(np.median(sig[a:b]))
        amp = float(sig[pk] - base)
        r_amp = float(sig[r] - base)
        per_beat["t_amp"].append(amp)
        per_beat["t_abs_amp"].append(abs(amp))
        per_beat["t_area"].append(float((sig[on: off + 1] - base).sum() / fs))
        per_beat["r_amp"].append(r_amp)
        per_beat["t_r_ratio"].append(amp / r_amp if abs(r_amp) >= fcfg["min_r_amp_mv"] else np.nan)

        timing = not res.from_fallback[i]
        if timing and off > on:
            pol = 1.0 if amp >= 0 else -1.0                         # makes slopes mean the same for inverted T
            per_beat["t_width"].append((off - on) / fs)
            per_beat["t_up"].append(float(np.max(pol * grad[on: pk + 1])))
            per_beat["t_down"].append(float(-np.min(pol * grad[pk: off + 1])))
            per_beat["t_rise_frac"].append((pk - on) / (off - on))
            q = res.qrs_onsets[i]
            if np.isfinite(q) and off > q:
                qt = (off - q) / fs
                rr = (res.r_peaks[i + 1] - r) / fs if i + 1 < res.n_beats else rr_med
                per_beat["qt"].append(qt)
                per_beat["qtc"].append(qt / np.sqrt(rr) if np.isfinite(rr) and rr > 0 else np.nan)
                continue
        for k in ("qt", "qtc"):
            per_beat[k].append(np.nan)
        if not timing:
            for k in ("t_width", "t_up", "t_down", "t_rise_frac"):
                per_beat[k].append(np.nan)
        elif not (off > on):
            for k in ("t_width", "t_up", "t_down", "t_rise_frac"):
                per_beat[k].append(np.nan)

    out = {k: _nanmedian(v) for k, v in per_beat.items()}
    out["hr"] = 60.0 / rr_med if np.isfinite(rr_med) and rr_med > 0 else float("nan")
    return out


def extract_ecg_features(x: np.ndarray, fs: float, tcfg: dict, fcfg: dict,
                         delineator: Delineator | None = None) -> dict:
    """All features of one cleaned ECG (T, 12). Returns a flat dict, e.g. {'II_t_amp': 0.31, ...}
    plus diagnostics 'diag_<lead>_fallback_frac' / 'diag_<lead>_n_beats' (NOT model inputs)."""
    ref = LEAD_NAMES.index(fcfg["reference_lead"])
    res_own = {}
    for lead in ("I", "II"):
        res_own[lead] = detect_twave_windows(x[:, LEAD_NAMES.index(lead)], fs, tcfg, delineator=delineator)
    res_ref = res_own[fcfg["reference_lead"]] if fcfg["reference_lead"] in res_own else \
        detect_twave_windows(x[:, ref], fs, tcfg, delineator=delineator)

    row: dict = {}
    for ch, lead in enumerate(LEAD_NAMES):
        res = res_own.get(lead, res_ref)
        for k, v in lead_features(x[:, ch], fs, res, fcfg).items():
            row[f"{lead}_{k}"] = v
    for lead in ("I", "II"):
        row[f"diag_{lead}_fallback_frac"] = res_own[lead].fallback_fraction
        row[f"diag_{lead}_n_beats"] = res_own[lead].n_beats
    return row


def _worker(x, fs, tcfg, fcfg):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)           # all-NaN medians are expected
        return extract_ecg_features(x, fs, tcfg, fcfg)


def build_features(pre, cfg: dict, ds_signature: dict | None = None,
                   delineate_for: Callable[[int], Delineator] | None = None,
                   source_label: str = "neurokit2", n_jobs: int = 1, use_cache: bool = True,
                   cache_dir: str | Path | None = None, verbose: bool = True) -> pd.DataFrame:
    """Feature table for every ECG in a Preprocessed object (one row per ECG, column ecg_id first).

    delineate_for: optional factory ecg_id -> delineator (used by tests / the synthetic ground-truth
    mode). Default None = neurokit2. `source_label` is part of the cache key so results from
    different T-wave sources never mix.
    """
    ids = pre.meta["ecg_id"].astype(int).tolist()
    blob = json.dumps({"v": FEATURES_VERSION, "sig": ds_signature, "pre": cfg["preprocessing"], "q": cfg["quality"],
                       "tw": cfg["twave"], "f": cfg["features"], "src": source_label,
                       "ids": hashlib.sha1(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()},
                      sort_keys=True, default=str)
    cache_dir = Path(cache_dir) if cache_dir else resolve_path("data/processed")
    path = cache_dir / f"features_{hashlib.sha1(blob.encode()).hexdigest()[:10]}.csv"
    if use_cache and path.exists():
        if verbose:
            print(f"[features] loaded cache {path.name}")
        return pd.read_csv(path)

    tcfg, fcfg, fs = cfg["twave"], cfg["features"], pre.fs
    if delineate_for is not None:
        rows = []
        for ecg_id, x in zip(ids, pre.X):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                rows.append(extract_ecg_features(x.astype(np.float64), fs, tcfg, fcfg, delineate_for(ecg_id)))
    else:
        from joblib import Parallel, delayed
        if verbose:
            print(f"[features] running neurokit2 on {len(ids)} ECGs x 2 leads (n_jobs={n_jobs}); first run is slow, then cached")
        rows = Parallel(n_jobs=n_jobs, batch_size=8)(
            delayed(_worker)(x.astype(np.float64), fs, tcfg, fcfg) for x in pre.X)

    df = pd.DataFrame(rows)
    df.insert(0, "ecg_id", ids)
    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return df


def select_feature_columns(df: pd.DataFrame, lead_config: str) -> list[str]:
    """Model-input columns for '12lead', 'I' or 'II'. Diagnostics (diag_*) and ecg_id are never inputs."""
    leads = {"12lead": list(LEAD_NAMES), "I": ["I"], "II": ["II"]}.get(lead_config)
    if leads is None:
        raise ValueError(f"Unknown lead config '{lead_config}'")
    cols = [f"{l}_{f}" for l in leads for f in FEATURE_NAMES]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"feature table is missing columns {missing[:3]}...")
    return cols


# ---------------------------------------------------------------------------------------------
# Synthetic ground truth as a "perfect delineator" (testing the baseline without neurokit2)
# ---------------------------------------------------------------------------------------------
def ground_truth_delineator_factory(ds, fs_target: float) -> Callable[[int], Delineator]:
    """For SyntheticECGDataset only: returns ecg_id -> delineator that reports the TRUE R peaks and
    T-peaks (scaled to fs_target). A TEST MODE: results made with it say nothing about neurokit2 and
    must be labelled as such. QRS onset is set to 30 ms before the R peak.

    The T window is a FIXED +/-100 ms around the true T peak. The generator's own window width is
    a direct function of potassium (narrower T at high K), so using it would leak the label and make
    t_width a perfect predictor - which no real delineator could ever do."""
    if not getattr(ds, "is_synthetic_signals", False):
        raise ValueError("ground-truth delineation exists only for synthetic ECGs")
    scale = fs_target / ds.fs

    def factory(ecg_id: int) -> Delineator:
        fid = ds.fiducials(ecg_id)
        r = np.round(np.asarray(fid["r_peaks"]) * scale).astype(int)
        tp = np.round(np.asarray(fid["t_peaks"]) * scale).astype(int)

        def d(sig, fs):
            half = round(0.10 * fs)
            return {"r_peaks": r, "qrs_onsets": (r - round(0.03 * fs)).astype(float),
                    "t_onsets": (tp - half).astype(float), "t_peaks": tp.astype(float),
                    "t_offsets": (tp + half).astype(float)}
        return d

    return factory
