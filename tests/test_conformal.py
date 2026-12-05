"""Tests for split-conformal intervals and the abstention rule (no PyTorch needed)."""

import numpy as np
import pytest

from kalisure.conformal import SplitConformal, abstain_rule, conformal_quantile, evaluate_abstention


def test_quantile_index_is_ceil_n_plus_1_times_1_minus_alpha():
    s = np.arange(1, 20)                                   # n = 19, alpha 0.1 -> k = ceil(20*0.9) = 18
    assert conformal_quantile(s, 0.1) == 18
    assert conformal_quantile(s[::-1], 0.1) == 18          # order of input does not matter


def test_too_few_calibration_points_gives_infinite_interval():
    assert conformal_quantile(np.array([1.0, 2.0, 3.0]), 0.05) == float("inf")   # k = ceil(4*0.95) = 4 > 3
    lo, hi = SplitConformal(0.05).fit(np.array([1, 2, 3.0]), np.zeros(3)).interval(np.array([5.0]))
    assert np.isinf(lo).all() and np.isinf(hi).all()


def test_bad_inputs_rejected():
    with pytest.raises(ValueError):
        conformal_quantile(np.array([]), 0.1)
    with pytest.raises(ValueError):
        conformal_quantile(np.array([1.0]), 1.5)
    with pytest.raises(RuntimeError):
        SplitConformal().interval(np.array([1.0]))


@pytest.mark.parametrize("alpha", [0.1, 0.2])
def test_marginal_coverage_holds_on_exchangeable_data(alpha):
    """Average coverage over many random calibration/test draws is >= 1 - alpha (up to Monte-Carlo noise)."""
    rng = np.random.default_rng(0)
    covs = []
    for _ in range(300):
        y = rng.normal(4.5, 1.0, 400)
        pred = y + rng.normal(0, 0.6, 400)                 # noisy point model, same noise everywhere
        cal, te = slice(0, 100), slice(100, 400)
        sc = SplitConformal(alpha).fit(y[cal], pred[cal])
        lo, hi = sc.interval(pred[te])
        covs.append(((y[te] >= lo) & (y[te] <= hi)).mean())
    assert np.mean(covs) >= 1 - alpha - 0.01
    assert np.mean(covs) <= 1 - alpha + 0.03               # and not wildly conservative


def test_interval_is_symmetric_around_prediction():
    sc = SplitConformal(0.1).fit(np.arange(30.0), np.arange(30.0) + 0.5)
    lo, hi = sc.interval(np.array([5.0, 7.0]))
    assert np.allclose((lo + hi) / 2, [5.0, 7.0]) and np.allclose(hi - lo, 2 * sc.q_)


def test_abstention_rule_cases():
    lo = np.array([6.5, 4.0, 5.5, 6.0, 3.0, 5.0])
    hi = np.array([7.5, 5.5, 6.5, 7.0, 6.0, 5.5])
    #                above  below  crosses  touches-lo  touches-hi  below, narrow
    a = abstain_rule(lo, hi, 6.0, max_width=None)
    assert a.tolist() == [False, False, True, True, True, False]


def test_width_rule_and_infinite_intervals():
    lo, hi = np.array([1.0, 4.0, -np.inf]), np.array([4.5, 5.0, np.inf])   # wide-but-below, narrow, infinite
    assert abstain_rule(lo, hi, 6.0, max_width=None).tolist() == [False, False, True]
    assert abstain_rule(lo, hi, 6.0, max_width=2.0).tolist() == [True, False, True]


def test_evaluation_counts_outcomes_correctly():
    y = np.array([7.0, 7.0, 7.0, 7.0, 4.0, 4.0])           # four severe, two not
    pred = np.array([6.5, 5.0, 6.2, 5.9, 4.0, 6.5])        # severe: caught, missed, referred, referred
    lo = np.array([6.2, 4.5, 5.0, 5.0, 3.5, 6.2])
    hi = np.array([6.8, 5.5, 6.5, 6.5, 4.5, 6.8])
    ab = abstain_rule(lo, hi, 6.0)
    r = evaluate_abstention(y, pred, lo, hi, ab, 6.0)
    assert (r["severe_caught"], r["severe_missed"], r["severe_referred"]) == (1, 1, 2)
    assert r["severe_caught"] + r["severe_missed"] + r["severe_referred"] == r["n_severe"] == 4
    assert r["sensitivity_after_abstention"] == pytest.approx(0.5)
    assert r["severe_caught_or_referred"] == pytest.approx(0.75)
    assert r["severe_missed_without_abstention"] == 2      # severe ECGs predicted 5.0 and 5.9 are below 6.0


def test_abstaining_never_increases_missed_severe_cases():
    rng = np.random.default_rng(1)
    y = rng.normal(5, 1.2, 2000)
    pred = y + rng.normal(0, 0.7, 2000)
    sc = SplitConformal(0.1).fit(y[:500], pred[:500])
    lo, hi = sc.interval(pred[500:])
    r = evaluate_abstention(y[500:], pred[500:], lo, hi, abstain_rule(lo, hi, 6.0), 6.0)
    assert r["severe_missed"] <= r["severe_missed_without_abstention"]
