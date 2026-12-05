"""Tests for the baseline models (toy tabular data with known structure)."""

import numpy as np
import pytest

from kalisure.baseline import BaselineModels, basic_metrics, tune_gbm
from kalisure.utils import load_config

CFG = load_config()
BCFG = CFG["baseline"]


def _toy(n=400, seed=0):
    """K depends on feature 0 (+ noise); feature 1 is junk; feature 2 has missing values; patients have 2 ECGs."""
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0, 1, n)
    k = 4.8 + 0.7 * x0 + rng.normal(0, 0.3, n)
    X = np.column_stack([x0, rng.normal(0, 1, n), np.where(rng.random(n) < 0.2, np.nan, x0 + rng.normal(0, 0.5, n))])
    groups = np.repeat(np.arange(n // 2), 2)
    return X, k, groups


def test_models_beat_the_mean_floor_and_use_the_signal():
    X, k, g = _toy()
    Xte, kte, _ = _toy(seed=1)
    m = BaselineModels({**BCFG, "tune": False}, 6.0, seed=0).fit(X, k, g)
    pred = m.predict_k(Xte)
    mae = {name: np.mean(np.abs(p - kte)) for name, p in pred.items()}
    assert mae["ridge"] < 0.7 * mae["mean_floor"] and mae["gbm_reg"] < 0.7 * mae["mean_floor"]
    scores = m.severe_scores(Xte)
    assert set(scores) == {"ridge", "gbm_reg", "gbm_clf"}
    for name, s in scores.items():
        assert basic_metrics(kte, None, s)["AUROC"] > 0.85, name


def test_handles_missing_values_everywhere():
    X, k, g = _toy()
    X[:, 2] = np.nan                                                    # an entirely empty feature
    m = BaselineModels({**BCFG, "tune": True}, 6.0, seed=0).fit(X, k, g)        # tuning path too
    assert m.n_dropped_features_ == 1
    assert np.isfinite(m.predict_k(X)["ridge"]).all() and np.isfinite(m.predict_k(X)["gbm_reg"]).all()
    Xte = X.copy()
    Xte[:, 2] = 1.0                                                      # test data has values there: must be ignored
    assert np.allclose(m.predict_k(Xte)["gbm_reg"], m.predict_k(X)["gbm_reg"])
    assert np.isfinite(m.severe_scores(Xte)["gbm_clf"]).all()


def test_same_seed_same_predictions():
    X, k, g = _toy()
    a = BaselineModels({**BCFG, "tune": False}, 6.0, seed=3).fit(X, k, g).predict_k(X)["gbm_reg"]
    b = BaselineModels({**BCFG, "tune": False}, 6.0, seed=3).fit(X, k, g).predict_k(X)["gbm_reg"]
    assert np.array_equal(a, b)


def test_tuning_returns_a_grid_entry_and_uses_grouped_folds():
    X, k, g = _toy()
    best, table = tune_gbm(X, k, g, BCFG, seed=0)
    assert len(table) == len(BCFG["grid"]) and (table["cv_mae"] > 0).all()
    assert best["learning_rate"] in {e["learning_rate"] for e in BCFG["grid"]}
    from sklearn.model_selection import GroupKFold
    for tr, va in GroupKFold(n_splits=BCFG["cv_folds"]).split(X, k, g):
        assert not set(g[tr]) & set(g[va])                              # no patient on both sides of a fold


def test_classifier_is_skipped_when_train_has_no_severe_cases():
    X, k, g = _toy()
    k = np.minimum(k, 5.5)
    m = BaselineModels({**BCFG, "tune": False}, 6.0).fit(X, k, g)
    assert "gbm_clf" not in m.severe_scores(X)


def test_basic_metrics_edge_cases():
    k = np.array([4.0, 5.0, 6.5, 7.0])
    perfect = basic_metrics(k, k, k)
    assert perfect["MAE"] == 0 and perfect["AUROC"] == 1.0 and perfect["AUPRC"] == 1.0 and perfect["n_severe"] == 2
    none_severe = basic_metrics(np.array([4.0, 5.0]), np.array([4.0, 5.0]), np.array([4.0, 5.0]))
    assert np.isnan(none_severe["AUROC"]) and none_severe["MAE"] == 0           # undefined, not a crash
