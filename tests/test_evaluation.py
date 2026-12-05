"""Tests for Stage 8 metrics and the patient-level paired bootstrap (no PyTorch needed)."""

import numpy as np
import pandas as pd
import pytest

from kalisure.evaluation import (all_metrics, bootstrap_models, four_class_metrics, paired_difference,
                                 patient_resamples, percentile_ci, sensitivity_at_specificity, summarize)


def test_sensitivity_at_specificity_known_case():
    y = np.array([0] * 10 + [1] * 4)
    s = np.array([.1, .2, .3, .4, .5, .6, .7, .8, .85, .95, .9, .92, .55, .2])
    # specificity >= 0.9 allows 1 false positive of 10 negatives: threshold just under .95 -> positives .9/.92 ... check by hand
    # negatives sorted: top two are .95 and .85. At <=1 FP we may include scores >= .85 only if only .95 is negative above -> thr .9 catches .9,.92 (2 of 4)
    assert sensitivity_at_specificity(y, s, 0.9) == pytest.approx(0.5)
    assert sensitivity_at_specificity(y, y.astype(float), 0.9) == 1.0
    assert np.isnan(sensitivity_at_specificity(np.zeros(5), np.arange(5.0)))


def test_four_class_metrics_perfect_and_wrong():
    k = np.array([3.0, 4.0, 5.5, 6.5, 4.5, 7.0])
    assert four_class_metrics(k, k) == {"BalAcc4": 1.0, "MacroF1_4": 1.0}
    bad = four_class_metrics(k, np.full(6, 4.0))
    assert bad["BalAcc4"] == pytest.approx(0.25)                    # recall 1,0,0 .. over 4 present classes? class 1 only
    miss_class = four_class_metrics(np.array([4.0, 4.5, 7.0]), np.array([4.0, 4.5, 7.0]))
    assert miss_class["BalAcc4"] == 1.0                              # absent classes are ignored, not counted as 0


def test_all_metrics_handles_missing_pieces():
    k = np.array([4.0, 4.5, 6.5, 7.0])
    m = all_metrics(k, None, np.array([.1, .2, .9, .8]))
    assert m["AUROC"] == 1.0 and np.isnan(m["MAE"])
    m2 = all_metrics(k, k + 0.5, None)
    assert m2["MAE"] == pytest.approx(0.5) and np.isnan(m2["AUROC"])
    assert np.isnan(all_metrics(np.array([4.0, 4.2]), None, np.array([1.0, 2.0]))["AUROC"])   # no severe ECG


def test_resamples_keep_patients_whole():
    groups = np.repeat(np.arange(10), 3)
    for idx in patient_resamples(groups, 20, seed=0):
        counts = pd.Series(groups[idx]).value_counts()
        assert (counts % 3 == 0).all()                               # every patient comes with all 3 of its ECGs


def _toy(n_pat=60, per=3, seed=0):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_pat), per)
    k = np.repeat(rng.choice([4.0, 4.5, 5.5, 6.5], n_pat), per) + rng.normal(0, 0.05, n_pat * per)
    return k, g, rng


def test_paired_difference_of_identical_models_is_exactly_zero():
    k, g, rng = _toy()
    pred = k + rng.normal(0, 0.5, len(k))
    models = {"a": {"k_pred": pred, "score": pred}, "b": {"k_pred": pred, "score": pred}}
    point, boots, _ = bootstrap_models(k, g, models, n_boot=100, seed=1)
    d = paired_difference(point, boots, "a", "b")
    assert (d["difference_a_minus_b"] == 0).all() and (d["ci_lo"] == 0).all() and not d["excludes_zero"].any()


def test_better_model_has_higher_auroc_with_paired_interval_above_zero():
    k, g, rng = _toy(100)
    good = k + rng.normal(0, 0.3, len(k))
    bad = k + rng.normal(0, 2.0, len(k))
    point, boots, _ = bootstrap_models(k, g, {"good": {"k_pred": good, "score": good},
                                              "bad": {"k_pred": bad, "score": bad}}, n_boot=200, seed=2)
    d = paired_difference(point, boots, "good", "bad").set_index("metric")
    assert d.loc["AUROC", "difference_a_minus_b"] > 0 and d.loc["AUROC", "excludes_zero"]
    assert d.loc["MAE", "difference_a_minus_b"] < 0 and d.loc["MAE", "excludes_zero"]
    s = summarize(point, boots)
    row = s[(s.model == "good") & (s.metric == "AUROC")].iloc[0]
    assert row.ci_lo <= row.estimate <= row.ci_hi


def test_resamples_without_severe_cases_are_skipped_not_crashing():
    k = np.array([4.0] * 40 + [7.0, 7.0])
    g = np.arange(42)                                                # 42 patients, 2 severe -> many resamples lack severe
    sc = k + np.random.default_rng(0).normal(0, 0.1, 42)
    point, boots, _ = bootstrap_models(k, g, {"m": {"k_pred": sc, "score": sc}}, n_boot=300, seed=0)
    valid = boots["m"]["AUROC"].notna().sum()
    assert 0 < valid < 300 and boots["m"]["MAE"].notna().all()
    assert summarize(point, boots).query("metric == 'AUROC'")["n_valid_resamples"].iloc[0] == valid


def test_percentile_ci_basic():
    lo, hi = percentile_ci(np.arange(101.0))
    assert lo == pytest.approx(2.5) and hi == pytest.approx(97.5)
    assert np.isnan(percentile_ci(np.array([np.nan]))[0])
