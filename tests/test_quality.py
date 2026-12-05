"""Tests for quality screening and the R-peak finder."""

import numpy as np
import pytest

from kalisure.data import SyntheticECGDataset
from kalisure.data.synthetic import synthesize_ecg
from kalisure.preprocessing import bandpass
from kalisure.quality import assess_record, simple_r_peaks
from kalisure.utils import load_config

CFG = load_config()
Q, P = CFG["quality"], CFG["preprocessing"]
FS = 500


def _ecg(k=4.5, seed=0, noise_level=1.0):
    sig, fid = synthesize_ecg(k, FS, 10.0, np.random.default_rng(seed), noise_level)
    return sig.astype(np.float64), fid


def test_clean_ecg_passes():
    rep = assess_record(_ecg()[0], FS, Q, P)
    assert rep.passed, rep.reasons
    assert rep.n_beats >= 8 and 50 < rep.hr_bpm < 100


def test_r_peaks_found_even_with_tall_tented_t_waves():
    """High-K T-waves must not be counted as heartbeats (this broke the textbook 5-15 Hz detector)."""
    for seed, k in enumerate([4.5, 6.0, 7.0, 7.8, 3.0]):
        sig, fid = _ecg(k=k, seed=seed)
        found = simple_r_peaks(bandpass(sig[:, 1], FS), FS)
        true = fid["r_peaks"]
        assert len(found) == len(true), f"K={k}: found {len(found)} beats, true {len(true)}"
        assert all(np.abs(true - p).min() <= 0.04 * FS for p in found)


def test_flat_required_lead_is_rejected():
    sig, _ = _ecg()
    sig[:, 1] = 0.0                                              # Lead II flat
    rep = assess_record(sig, FS, Q, P)
    assert not rep.passed
    assert "required_lead_bad:II" in rep.reasons and rep.flags["flat"][1]


def test_nan_lead_is_flagged_not_crashing():
    sig, _ = _ecg()
    sig[50, 0] = np.nan                                          # Lead I has a NaN
    rep = assess_record(sig, FS, Q, P)
    assert not rep.passed and "required_lead_bad:I" in rep.reasons


def test_heavy_noise_is_flagged():
    sig, _ = _ecg(noise_level=30.0)                              # ~0.3 mV white noise
    rep = assess_record(sig, FS, Q, P)
    assert rep.flags["noisy"][1] and not rep.passed


def test_extreme_amplitude_is_flagged():
    sig, _ = _ecg()
    sig[2000:2010, 1] += 9.0                                     # electrode pop
    rep = assess_record(sig, FS, Q, P)
    assert rep.flags["extreme"][1] and not rep.passed


def test_too_many_bad_leads_rejects_even_if_required_leads_are_fine():
    sig, _ = _ecg()
    for ch in (3, 4, 5, 6):                                      # 4 of 12 = 0.33 > 0.25; I and II untouched
        sig[:, ch] = 0.0
    rep = assess_record(sig, FS, Q, P)
    assert rep.reasons == ["too_many_bad_leads"]


def test_three_bad_leads_is_still_allowed():
    sig, _ = _ecg()
    for ch in (3, 4, 5):                                         # 3 of 12 = 0.25, rule is "<= 0.25"
        sig[:, ch] = 0.0
    assert assess_record(sig, FS, Q, P).passed


def test_pure_noise_has_no_usable_beats():
    sig = np.random.default_rng(0).normal(0, 0.05, (5000, 12))
    rep = assess_record(sig, FS, Q, P)
    assert not rep.passed


def test_screening_works_at_100hz():
    sig, _ = synthesize_ecg(4.5, 100, 10.0, np.random.default_rng(0))
    assert assess_record(sig.astype(np.float64), 100, Q, P).passed


def test_synthetic_dataset_pass_rate_is_high_and_not_biased_against_high_k():
    """Screening must not reject severe-K ECGs more often than the others (selection bias)."""
    ds = SyntheticECGDataset(seed=3, n_patients=100, link_cfg={"window_hours_before": 2, "window_hours_after": 2})
    md = ds.metadata().iloc[:150]
    passed = np.array([assess_record(ds.load_signal(i), ds.fs, Q, P).passed for i in md["ecg_id"]])
    severe = (md["potassium"] >= 6.0).to_numpy()
    assert passed.mean() > 0.95
    assert severe.sum() > 5
    assert passed[severe].mean() >= passed[~severe].mean() - 0.05
