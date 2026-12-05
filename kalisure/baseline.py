"""Stage 4b: baseline models on the T-wave features (the comparison point for RQ4).

Models (all trained on the TRAIN split only):
  mean_floor   always predicts the training mean potassium. Anything below this is useless.
  ridge        linear regression (median-imputed, standardised). A "can a straight line do it?" floor.
  gbm_reg      gradient boosting regression -> potassium estimate (handles missing values natively).
  gbm_clf      gradient boosting classifier -> score for severe hyperkalemia (K >= severe_threshold).

For the severe-vs-not question the regression models also give a score: the predicted potassium
itself (higher = more likely severe). So Stage 8 can compare "classifier score" and "regression score".

Fairness for RQ4: a baseline that is never tuned is a strawman. So gbm hyperparameters are chosen from a
small grid by cross-validation INSIDE the train split, with folds grouped by patient (so a patient is
never in both the fitting and the scoring part of a fold). The test split is never used for any choice.
Give the deep model (Stage 5) the same kind of tuning effort, and say so in the paper.

Not done (on purpose): probability calibration. AUROC, AUPRC and sensitivity-at-specificity depend only on the
RANKING of scores, so they do not need calibrated probabilities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _gbm_params(g: dict, max_iter: int, seed: int) -> dict:
    return dict(max_iter=max_iter, max_depth=g["max_depth"], max_leaf_nodes=g["max_leaf_nodes"],
                learning_rate=g["learning_rate"], min_samples_leaf=20, l2_regularization=1.0,
                early_stopping=False, random_state=seed)


def tune_gbm(X: np.ndarray, y: np.ndarray, groups: np.ndarray, bcfg: dict, seed: int) -> tuple[dict, pd.DataFrame]:
    """Pick the grid entry with the lowest patient-grouped CV MAE. Returns (best entry, table of all)."""
    folds = min(bcfg["cv_folds"], len(np.unique(groups)))
    rows = []
    for g in bcfg["grid"]:
        maes = []
        for tr, va in GroupKFold(n_splits=folds).split(X, y, groups):
            m = HistGradientBoostingRegressor(**_gbm_params(g, bcfg["max_iter"], seed)).fit(X[tr], y[tr])
            maes.append(mean_absolute_error(y[va], m.predict(X[va])))
        rows.append({**g, "cv_mae": float(np.mean(maes))})
    table = pd.DataFrame(rows)
    row = table.sort_values("cv_mae", kind="stable").iloc[0]
    best = {"max_depth": None if pd.isna(row["max_depth"]) else int(row["max_depth"]),
            "max_leaf_nodes": int(row["max_leaf_nodes"]), "learning_rate": float(row["learning_rate"])}
    return best, table


class BaselineModels:
    """Fit all baselines on one feature matrix; predict potassium and severe-scores for any other matrix."""

    def __init__(self, bcfg: dict, severe_threshold: float = 6.0, seed: int = 42):
        self.bcfg, self.thr, self.seed = bcfg, severe_threshold, seed
        self.best_params: dict | None = None
        self.tuning_table: pd.DataFrame | None = None

    def fit(self, X: np.ndarray, k: np.ndarray, groups: np.ndarray) -> "BaselineModels":
        X, k = np.asarray(X, dtype=float), np.asarray(k, dtype=float)
        severe = (k >= self.thr).astype(int)
        self.mean_ = float(k.mean())
        # Columns that are empty (all NaN) in the TRAIN data are dropped (gradient boosting crashes on
        # them). The same mask is applied at prediction time, so train and test always match.
        self.keep_ = ~np.isnan(X).all(axis=0)
        self.n_dropped_features_ = int((~self.keep_).sum())
        X = X[:, self.keep_]
        self.ridge_ = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                    Ridge(alpha=10.0)).fit(X, k)
        if self.bcfg["tune"]:
            self.best_params, self.tuning_table = tune_gbm(X, k, np.asarray(groups), self.bcfg, self.seed)
        else:
            self.best_params = dict(self.bcfg["grid"][1])
        p = _gbm_params(self.best_params, self.bcfg["max_iter"], self.seed)
        self.gbm_reg_ = HistGradientBoostingRegressor(**p).fit(X, k)
        # the classifier needs both classes in the training data
        self.gbm_clf_ = (HistGradientBoostingClassifier(class_weight="balanced", **p).fit(X, severe)
                         if 0 < severe.sum() < len(severe) else None)
        return self

    def predict_k(self, X: np.ndarray) -> dict[str, np.ndarray]:
        X = np.asarray(X, dtype=float)[:, self.keep_]
        return {"mean_floor": np.full(len(X), self.mean_),
                "ridge": self.ridge_.predict(X),
                "gbm_reg": self.gbm_reg_.predict(X)}

    def severe_scores(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Higher = more likely severe. Regression models use predicted K as the score."""
        X = np.asarray(X, dtype=float)
        scores = {name: pred for name, pred in self.predict_k(X).items() if name != "mean_floor"}
        if self.gbm_clf_ is not None:
            scores["gbm_clf"] = self.gbm_clf_.predict_proba(X[:, self.keep_])[:, 1]
        return scores


def basic_metrics(k_true: np.ndarray, k_pred: np.ndarray | None, severe_score: np.ndarray | None,
                  thr: float = 6.0) -> dict:
    """Point estimates only. Stage 8 adds bootstrap confidence intervals - with ~30 severe test ECGs
    these point estimates are VERY noisy, so never quote them without an interval."""
    k_true = np.asarray(k_true, dtype=float)
    y = (k_true >= thr).astype(int)
    out = {"MAE": np.nan, "AUROC": np.nan, "AUPRC": np.nan, "n": len(k_true), "n_severe": int(y.sum())}
    if k_pred is not None:
        out["MAE"] = float(mean_absolute_error(k_true, k_pred))
    if severe_score is not None and 0 < y.sum() < len(y):
        out["AUROC"] = float(roc_auc_score(y, severe_score))
        out["AUPRC"] = float(average_precision_score(y, severe_score))
    return out
