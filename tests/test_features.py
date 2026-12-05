"""Tests for T-wave feature extraction (toy signals with known answers; no neurokit2 needed)."""

import numpy as np
import pytest

from kalisure.data import SyntheticECGDataset
from kalisure.features import (FEATURE_NAMES, extract_ecg_features, ground_truth_delineator_factory,
                               lead_features, select_feature_columns, build_features)
from kalisure.pipeline import build_preprocessed
from kalisure.twave import TWaveResult, detect_twave_windows
from kalisure.utils import load_config

CFG = load_config()
FCFG, TCFG = CFG["features"], CFG["twave"]
FS = 250


def _gauss(n, c, amp, sigma):
    t = np.arange(n) / FS
    return amp * np.exp(-0.5 * ((t - c) / sigma) ** 2)


def _toy(t_amp=0.3, offset=0.0, n_beats=10, rr=0.8):
    """Gaussian R waves (1 mV) + Gaussian T waves (t_amp) on a constant offset. Returns (sig, delineator)."""
    n = 2500
    sig = np.full(n, offset)
    rs = [int((0.5 + rr * i) * FS) for i in range(n_beats)]
    for r in rs:
        sig += _gauss(n, r / FS, 1.0, 0.01) + _gauss(n, r / FS + 0.25, t_amp, 0.04)
    rs = np.array(rs)

    def delineator(s, fs):
        # whole-sample offsets at 250 Hz (rounding 37.5 samples would make the toy T slightly asymmetric)
        return {"r_peaks": rs, "qrs_onsets": (rs - 10).astype(float),
                "t_onsets": (rs + 38).astype(float), "t_peaks": (rs + 63).astype(float),
                "t_offsets": (rs + 88).astype(float)}
    return sig, delineator


def _feats(sig, delineator):
    res = detect_twave_windows(sig, FS, TCFG, delineator=delineator)
    return lead_features(sig, FS, res, FCFG), res


def test_known_values_on_toy_ecg():
    sig, d = _toy(t_amp=0.3)
    f, res = _feats(sig, d)
    assert not res.from_fallback.any()
    assert f["t_amp"] == pytest.approx(0.3, abs=0.01)
    assert f["t_abs_amp"] == pytest.approx(0.3, abs=0.01)
    assert f["t_area"] == pytest.approx(0.3 * 0.04 * np.sqrt(2 * np.pi) * 0.9876, rel=0.05)
    assert f["t_width"] == pytest.approx(0.2, abs=0.005)
    assert f["t_rise_frac"] == pytest.approx(0.5, abs=0.02)
    assert f["qt"] == pytest.approx(0.39, abs=0.01)                      # (R+0.35) - (R-0.04)
    assert f["qtc"] == pytest.approx(0.39 / np.sqrt(0.8), abs=0.01)
    assert f["hr"] == pytest.approx(75.0, abs=0.5)
    assert f["r_amp"] == pytest.approx(1.0, abs=0.02)
    assert f["t_r_ratio"] == pytest.approx(0.3, abs=0.02)
    assert f["t_up"] > 0.5 and f["t_down"] > 0.5                          # slopes in mV/s, both positive


def test_amplitude_is_measured_relative_to_the_isoelectric_baseline():
    f_flat, _ = _feats(*_toy(t_amp=0.3, offset=0.0))
    f_shift, _ = _feats(*_toy(t_amp=0.3, offset=0.4))                    # whole ECG shifted by 0.4 mV
    assert f_shift["t_amp"] == pytest.approx(f_flat["t_amp"], abs=0.01)
    assert f_shift["r_amp"] == pytest.approx(f_flat["r_amp"], abs=0.01)


def test_inverted_t_wave_is_negative_with_positive_slopes():
    f, _ = _feats(*_toy(t_amp=-0.25))
    assert f["t_amp"] == pytest.approx(-0.25, abs=0.01) and f["t_abs_amp"] == pytest.approx(0.25, abs=0.01)
    assert f["t_up"] > 0 and f["t_down"] > 0                             # slopes are polarity-normalised


def test_taller_t_wave_gives_larger_amplitude_area_and_slope():
    lo, _ = _feats(*_toy(t_amp=0.15))
    hi, _ = _feats(*_toy(t_amp=0.60))
    assert hi["t_amp"] > lo["t_amp"] and hi["t_area"] > lo["t_area"] and hi["t_up"] > lo["t_up"]


def test_fallback_beats_keep_amplitude_but_not_timing_or_qt():
    sig, d = _toy()
    res = detect_twave_windows(sig, FS, TCFG, delineator=lambda s, f: {**d(s, f), "t_onsets": np.full(10, np.nan)})
    assert res.from_fallback.all()
    f = lead_features(sig, FS, res, FCFG)
    assert np.isfinite(f["t_amp"]) and np.isfinite(f["t_area"])
    for k in ("t_width", "t_up", "t_down", "t_rise_frac", "qt", "qtc"):
        assert np.isnan(f[k]), k


def test_no_beats_gives_all_nan_without_crashing():
    res = TWaveResult(fs=FS, n_samples=2500, r_peaks=np.array([], int), qrs_onsets=np.array([]),
                      t_onsets=np.array([], int), t_peaks=np.array([], int), t_offsets=np.array([], int),
                      from_fallback=np.array([], bool), method="custom")
    f = lead_features(np.zeros(2500), FS, res, FCFG)
    assert set(f) == set(FEATURE_NAMES) and all(np.isnan(v) for v in f.values())


def test_each_lead_uses_only_its_own_signal_for_I_and_II():
    """RQ1 fairness: Lead I features must not change when other leads change (and vice versa)."""
    sig, d = _toy()
    rng = np.random.default_rng(0)
    x = np.stack([sig * (1 + 0.1 * c) for c in range(12)], axis=1)
    a = extract_ecg_features(x, FS, TCFG, FCFG, d)
    x2 = x.copy()
    x2[:, 1] = rng.normal(0, 1.0, 2500)                                  # destroy Lead II
    b = extract_ecg_features(x2, FS, TCFG, FCFG, d)
    assert all(a[f"I_{k}"] == b[f"I_{k}"] or (np.isnan(a[f"I_{k}"]) and np.isnan(b[f"I_{k}"])) for k in FEATURE_NAMES)
    x3 = x.copy()
    x3[:, 0] = rng.normal(0, 1.0, 2500)                                  # destroy Lead I
    c = extract_ecg_features(x3, FS, TCFG, FCFG, d)
    assert all(a[f"II_{k}"] == c[f"II_{k}"] or (np.isnan(a[f"II_{k}"]) and np.isnan(c[f"II_{k}"])) for k in FEATURE_NAMES)


def test_select_feature_columns():
    import pandas as pd
    sig, d = _toy()
    row = extract_ecg_features(np.stack([sig] * 12, axis=1), FS, TCFG, FCFG, d)
    df = pd.DataFrame([row])
    assert select_feature_columns(df, "I") == [f"I_{f}" for f in FEATURE_NAMES]
    assert len(select_feature_columns(df, "12lead")) == 12 * len(FEATURE_NAMES)
    assert not any(c.startswith("diag_") for c in select_feature_columns(df, "12lead"))
    with pytest.raises(ValueError):
        select_feature_columns(df, "V1")


def test_feature_table_end_to_end_on_synthetic_ecgs_with_ground_truth_windows(tmp_path):
    """Pipeline sanity: with perfect windows, T amplitude in Lead II must track the (made-up) potassium link."""
    ds = SyntheticECGDataset(seed=11, n_patients=60, link_cfg={"window_hours_before": 2, "window_hours_after": 2})
    ids = ds.metadata()["ecg_id"].iloc[:120].tolist()
    pre = build_preprocessed(ds, CFG, ids=ids, cache_dir=tmp_path, verbose=False)
    feats = build_features(pre, CFG, ds.signature(), ground_truth_delineator_factory(ds, pre.fs),
                           source_label="ground-truth", cache_dir=tmp_path, verbose=False)
    assert len(feats) == len(pre.meta) and feats["ecg_id"].tolist() == pre.meta["ecg_id"].tolist()
    corr = np.corrcoef(feats["II_t_amp"], pre.meta["potassium"])[0, 1]
    assert corr > 0.5, f"T amplitude vs potassium correlation only {corr:.2f}"
    # cache is reused
    again = build_features(pre, CFG, ds.signature(), ground_truth_delineator_factory(ds, pre.fs),
                           source_label="ground-truth", cache_dir=tmp_path, verbose=False)
    assert again.shape == feats.shape and len(list(tmp_path.glob("features_*.csv"))) == 1
