"""Tests for attribution share, masking, control masks and the patient-level bootstrap (no PyTorch needed)."""

import numpy as np
import pytest

from kalisure.explain_metrics import (attribution_share, cluster_bootstrap_ci, control_mask, mask_signal,
                                      masking_summary, qrs_mask, rank_correlation, _runs)


def test_share_is_one_when_all_attribution_is_inside_and_chance_is_window_fraction():
    mask = np.zeros(100, bool)
    mask[20:40] = True
    attr = np.zeros((1, 100))
    attr[0, 25] = -3.0                                   # sign must not matter
    r = attribution_share(attr, mask)
    assert r["share"] == pytest.approx(1.0) and r["chance"] == pytest.approx(0.2) and r["ratio"] == pytest.approx(5.0)


def test_uniform_attribution_gives_share_equal_to_chance():
    mask = np.zeros(200, bool)
    mask[50:90] = True
    r = attribution_share(np.ones((12, 200)), mask)
    assert r["share"] == pytest.approx(r["chance"]) and r["ratio"] == pytest.approx(1.0)


def test_share_handles_degenerate_inputs():
    assert np.isnan(attribution_share(np.zeros((1, 50)), np.ones(50, bool))["share"])
    assert np.isnan(attribution_share(np.ones((1, 50)), np.zeros(50, bool))["share"])
    with pytest.raises(ValueError):
        attribution_share(np.ones((1, 50)), np.ones(40, bool))


def test_runs_finds_inclusive_segments():
    m = np.zeros(20, bool)
    m[2:5] = True
    m[18:] = True
    assert _runs(m) == [(2, 4), (18, 19)]


def test_mask_signal_replaces_run_by_straight_line_and_leaves_rest():
    x = np.arange(20, dtype=float)[None, :] ** 2
    m = np.zeros(20, bool)
    m[5:10] = True
    y = mask_signal(x, m)
    assert np.array_equal(y[:, :5], x[:, :5]) and np.array_equal(y[:, 10:], x[:, 10:])
    expected = np.linspace(x[0, 4], x[0, 10], 7)[1:-1]
    assert np.allclose(y[0, 5:10], expected)
    assert x[0, 7] == 49.0                               # input not modified


def test_mask_signal_edges_and_multichannel():
    x = np.vstack([np.arange(10.0), 10 * np.arange(10.0)])
    m = np.zeros(10, bool)
    m[:3] = True
    m[8:] = True
    y = mask_signal(x, m)
    assert np.allclose(y[0, :3], 3.0) and np.allclose(y[1, :3], 30.0)      # held at first unmasked value
    assert np.allclose(y[0, 8:], 7.0) and np.allclose(y[1, 8:], 70.0)


def test_removing_a_t_wave_removes_its_energy():
    t = np.arange(500)
    x = (np.exp(-0.5 * ((t - 250) / 15.0) ** 2))[None, :]
    m = np.zeros(500, bool)
    m[200:300] = True
    assert np.abs(mask_signal(x, m)).max() < 0.05 * np.abs(x).max()


def test_control_mask_same_size_and_avoids_t_and_qrs():
    fs, n = 250, 2500
    r = np.arange(100, n, 250)                            # 60 bpm
    tm = np.zeros(n, bool)
    for ri in r:
        tm[ri + 40: ri + 90] = True                       # 0.16 s .. 0.36 s after R
    q = qrs_mask(r, n, fs)
    rng = np.random.default_rng(0)
    c = control_mask(tm, q, rng)
    assert c is not None and c.sum() == tm.sum()
    assert not (c & tm).any() and not (c & q).any()


def test_control_mask_returns_none_when_no_room():
    n = 1000
    tm = np.zeros(n, bool)
    tm[:600] = True
    assert control_mask(tm, np.zeros(n, bool), np.random.default_rng(0)) is None


def test_masking_summary_detects_larger_twave_effect():
    rng = np.random.default_rng(1)
    dt = rng.normal(0, 1.0, 80)
    dc = rng.normal(0, 0.1, 80)
    s = masking_summary(dt, dc)
    assert s["ratio"] > 3 and s["frac_twave_larger"] > 0.8 and s["wilcoxon_p"] < 0.001
    same = masking_summary(dc, dc)
    assert same["ratio"] == pytest.approx(1.0)


def test_rank_correlation_identity_and_independence():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(2, 500))
    assert rank_correlation(a, a) == pytest.approx(1.0)
    assert abs(rank_correlation(a, rng.normal(size=(2, 500)))) < 0.15
    assert np.isnan(rank_correlation(np.ones(10), a[0, :10]))


def test_cluster_bootstrap_resamples_patients_not_ecgs():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(20), 5)                  # 20 patients x 5 ECGs
    patient_effect = rng.normal(0, 1, 20)
    vals = np.repeat(patient_effect, 5)                   # perfectly correlated inside a patient
    m, lo, hi = cluster_bootstrap_ci(vals, groups, n_boot=500, seed=0)
    assert lo < m < hi
    ecg_level_width = 2 * 1.96 * vals.std() / np.sqrt(len(vals))
    assert hi - lo > 1.5 * ecg_level_width                # honest (wider) interval
    assert np.isnan(cluster_bootstrap_ci(np.array([np.nan]), np.array([1]))[0])
