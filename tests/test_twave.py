"""Tests for T-wave window logic.

Most tests use FAKE delineators so they run without neurokit2. The last two tests call the real
neurokit2 and are skipped automatically if it is not installed.
"""

import numpy as np
import pytest

from kalisure.data.synthetic import synthesize_ecg
from kalisure.preprocessing import bandpass, resample
from kalisure.twave import detect_twave_windows, fallback_delineator

FS = 250


def _clean_synthetic(k=4.5, seed=0):
    """A synthetic ECG, filtered and resampled to 250 Hz, with ground truth scaled to 250 Hz."""
    sig, fid = synthesize_ecg(k, 500, 10.0, np.random.default_rng(seed))
    lead2 = resample(bandpass(sig[:, 1].astype(np.float64), 500), 500, FS)
    truth = {key: np.round(np.asarray(v) * FS / 500).astype(int) for key, v in fid.items()}
    return lead2, truth


def _oracle(truth):
    """A perfect fake delineator built from the synthetic ground truth."""
    def d(sig, fs):
        n = len(truth["r_peaks"])
        return {"r_peaks": truth["r_peaks"], "qrs_onsets": np.full(n, np.nan),
                "t_onsets": truth["t_windows"][:, 0].astype(float),
                "t_peaks": truth["t_peaks"].astype(float),
                "t_offsets": truth["t_windows"][:, 1].astype(float)}
    return d


def test_valid_delineation_is_kept_and_mask_covers_t_peaks():
    sig, truth = _clean_synthetic()
    res = detect_twave_windows(sig, FS, delineator=_oracle(truth))
    assert res.n_beats == len(truth["r_peaks"])
    assert not res.from_fallback.any() and res.method == "custom"
    mask = res.mask()
    assert mask.shape == sig.shape and mask[res.t_peaks].all()
    assert not mask[res.r_peaks].any()                           # QRS is outside the T-wave windows


def test_invalid_beats_get_fallback_windows_and_are_flagged():
    sig, truth = _clean_synthetic()
    d = _oracle(truth)(sig, FS)
    d["t_offsets"][2] = d["t_onsets"][2] - 5                     # offset before onset -> invalid
    d["t_peaks"][4] = np.nan                                     # missing -> invalid
    d["t_offsets"][5] = d["t_onsets"][5] + 0.9 * FS              # 0.9 s long -> implausible
    res = detect_twave_windows(sig, FS, delineator=lambda s, f: d)
    assert res.from_fallback.sum() == 3
    assert res.from_fallback[[2, 4, 5]].all()
    assert (res.t_onsets < res.t_offsets).all()
    assert ((res.t_offsets - res.t_onsets) / FS < 0.6).all()


def test_t_window_must_end_before_next_r_peak():
    sig, truth = _clean_synthetic()
    d = _oracle(truth)(sig, FS)
    d["t_offsets"][1] = truth["r_peaks"][2] + 3                  # runs into the next beat
    res = detect_twave_windows(sig, FS, delineator=lambda s, f: d)
    assert res.from_fallback[1]


def test_all_nan_delineation_falls_back_everywhere():
    sig, _ = _clean_synthetic()
    res = detect_twave_windows(sig, FS, delineator=lambda s, f: {
        **fallback_delineator(s, f)})
    assert res.method == "custom" or res.method == "fallback-only"
    assert res.n_beats >= 8 and res.from_fallback.all()


def test_fallback_only_delineator_is_labelled():
    sig, _ = _clean_synthetic()
    res = detect_twave_windows(sig, FS, delineator=fallback_delineator)
    assert res.method == "fallback-only" and res.fallback_fraction == 1.0


def test_crashing_delineator_is_survived_and_reported():
    sig, _ = _clean_synthetic()

    def boom(s, f):
        raise RuntimeError("kaput")

    res = detect_twave_windows(sig, FS, delineator=boom)
    assert res.n_beats >= 8 and res.from_fallback.all()
    assert "kaput" in res.note and res.method == "fallback-only"


def test_fallback_windows_land_on_the_true_t_wave():
    """The rough fallback must be in the right place (T-peak inside the window) for normal rates."""
    for k, seed in [(4.5, 0), (6.5, 1), (3.0, 2)]:
        sig, truth = _clean_synthetic(k, seed)
        res = detect_twave_windows(sig, FS, delineator=fallback_delineator)
        inside = []
        for r, on, off in zip(res.r_peaks, res.t_onsets, res.t_offsets):
            j = np.abs(truth["r_peaks"] - r).argmin()
            inside.append(on <= truth["t_peaks"][j] <= off)
        assert np.mean(inside) >= 0.9, f"K={k}: only {np.mean(inside):.0%} of fallback windows contain the T peak"


def test_short_signal_does_not_crash():
    res = detect_twave_windows(np.zeros(100), FS, delineator=fallback_delineator)
    assert res.n_beats == 0 and res.mask().shape == (100,) and not res.mask().any()


# ---------------------------------------------------------------- real neurokit2 (skipped if absent)
try:
    import neurokit2  # noqa: F401
    HAS_NK = True
except ImportError:
    HAS_NK = False
needs_nk = pytest.mark.skipif(not HAS_NK, reason="neurokit2 not installed")


@needs_nk
def test_neurokit2_delineator_runs_and_returns_aligned_arrays():
    from kalisure.twave import make_neurokit_delineator
    sig, truth = _clean_synthetic()
    d = make_neurokit_delineator("dwt")(sig, FS)
    n = len(d["r_peaks"])
    assert n >= 8
    for key in ("qrs_onsets", "t_onsets", "t_peaks", "t_offsets"):
        assert len(d[key]) == n


@needs_nk
def test_neurokit2_finds_most_t_waves_on_clean_synthetic_ecg():
    """Lenient on purpose (thresholds are a first guess): look at stage2_check.py for real numbers."""
    sig, truth = _clean_synthetic()
    res = detect_twave_windows(sig, FS, tcfg={"method": "dwt"})
    assert res.method == "neurokit2-dwt", res.note
    assert res.n_beats >= 8
    assert res.fallback_fraction <= 0.5, f"neurokit2 delineated only {1 - res.fallback_fraction:.0%} of beats"
    errs = []
    for r, tp, fb in zip(res.r_peaks, res.t_peaks, res.from_fallback):
        if not fb:
            j = np.abs(truth["r_peaks"] - r).argmin()
            errs.append(abs(tp - truth["t_peaks"][j]) / FS * 1000)
    assert np.median(errs) < 80, f"median T-peak error {np.median(errs):.0f} ms"
