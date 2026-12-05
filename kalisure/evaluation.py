"""Stage 8a: evaluation metrics with patient-level bootstrap confidence intervals (NumPy/scikit-learn only).

Metrics (severe = potassium >= 6.0)
  AUROC, AUPRC                 ranking quality of the severe-hyperkalemia score
  sensitivity at 90% specificity   the best sensitivity among ROC operating points with specificity >= 0.90
  MAE                          mean absolute potassium error, mEq/L (regression models only)
  4-class balanced accuracy and macro-F1, on the classes <3.5, 3.5-5.0, >5.0 to <6.0, >=6.0

Confidence intervals: PATIENT-LEVEL percentile bootstrap. Whole patients are resampled with replacement,
because ECGs of one patient are not independent; resampling ECGs would give intervals that are too narrow.
ALL models in one run use the SAME resamples, so differences between models (12-lead vs Lead I; deep vs
T-wave baseline) are PAIRED: the interval of the difference is computed on each resample, which is much
tighter and more honest than comparing two separate intervals by eye.

Honest limits
  * A resample without any severe ECG cannot give AUROC/AUPRC/sensitivity; it is skipped and the number of
    skipped resamples is reported (with ~30 severe test ECGs it can happen; with 5 it would be common).
  * The bootstrap covers the sampling of TEST patients only. It does not include the variability of training,
    of the random seed, or (for conformal results) of the calibration set. Say so in the paper.
  * Percentile intervals are approximate with few severe patients. "Interval excludes 0" is a screening
    criterion for a difference, not a formal hypothesis test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from .utils import severity_class

METRICS = ("AUROC", "AUPRC", "Sens@90Spec", "MAE", "BalAcc4", "MacroF1_4")


def sensitivity_at_specificity(y: np.ndarray, score: np.ndarray, specificity: float = 0.90) -> float:
    """Highest TPR among ROC points whose false-positive rate is <= 1 - specificity."""
    y = np.asarray(y).astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    fpr, tpr, _ = roc_curve(y, score)
    ok = fpr <= (1 - specificity) + 1e-12
    return float(tpr[ok].max())


def four_class_metrics(k_true: np.ndarray, k_pred: np.ndarray, edges=(3.5, 5.0, 6.0)) -> dict:
    """Balanced accuracy = mean recall over classes present in the truth; macro-F1 over the same classes."""
    t, p = severity_class(k_true, edges), severity_class(k_pred, edges)
    rec, f1 = [], []
    for c in range(4):
        n_t = (t == c).sum()
        if n_t == 0:
            continue
        tp = ((t == c) & (p == c)).sum()
        rec.append(tp / n_t)
        n_p = (p == c).sum()
        f1.append(2 * tp / (n_t + n_p) if (n_t + n_p) else 0.0)
    return {"BalAcc4": float(np.mean(rec)), "MacroF1_4": float(np.mean(f1))}


def all_metrics(k_true: np.ndarray, k_pred: np.ndarray | None, score: np.ndarray | None,
                thr: float = 6.0, edges=(3.5, 5.0, 6.0)) -> dict:
    out = {m: np.nan for m in METRICS}
    y = (np.asarray(k_true) >= thr).astype(int)
    if k_pred is not None:
        out["MAE"] = float(np.abs(np.asarray(k_true) - np.asarray(k_pred)).mean())
        out.update(four_class_metrics(k_true, k_pred, edges))
    if score is not None and 0 < y.sum() < len(y) and np.ptp(score) > 0:
        out["AUROC"] = float(roc_auc_score(y, score))
        out["AUPRC"] = float(average_precision_score(y, score))
        out["Sens@90Spec"] = sensitivity_at_specificity(y, score)
    return out


def patient_resamples(groups: np.ndarray, n_boot: int, seed: int) -> list[np.ndarray]:
    """n_boot index arrays; each is a resample of whole patients (all their ECGs, with multiplicity)."""
    groups = np.asarray(groups)
    ids, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == j)[0] for j in range(len(ids))]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    return [np.concatenate([members[j] for j in row]) for row in draws]


def percentile_ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    s = np.asarray(samples, float)
    s = s[np.isfinite(s)]
    if len(s) < 2:
        return float("nan"), float("nan")
    lo, hi = np.quantile(s, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def bootstrap_models(k_true: np.ndarray, groups: np.ndarray, models: dict[str, dict], thr: float = 6.0,
                     n_boot: int = 1000, seed: int = 0, edges=(3.5, 5.0, 6.0)):
    """models: name -> {"k_pred": array or None, "score": array or None} (all on the same test ECGs).
    Returns (point estimates DataFrame, dict name -> DataFrame of bootstrap samples, resamples used)."""
    k_true = np.asarray(k_true, float)
    point = {n: all_metrics(k_true, m.get("k_pred"), m.get("score"), thr, edges) for n, m in models.items()}
    res = patient_resamples(groups, n_boot, seed)
    boots = {n: [] for n in models}
    for idx in res:
        yt = k_true[idx]
        has_both = 0 < (yt >= thr).sum() < len(yt)
        for n, m in models.items():
            kp = None if m.get("k_pred") is None else np.asarray(m["k_pred"])[idx]
            sc = None if m.get("score") is None else np.asarray(m["score"])[idx]
            if not has_both:
                row = {x: np.nan for x in METRICS}
                if kp is not None:                              # MAE / 4-class do not need both classes
                    row.update(all_metrics(yt, kp, None, thr, edges))
            else:
                row = all_metrics(yt, kp, sc, thr, edges)
            boots[n].append(row)
    boots = {n: pd.DataFrame(v) for n, v in boots.items()}
    return pd.DataFrame(point).T[list(METRICS)], boots, res


def summarize(point: pd.DataFrame, boots: dict, level: float = 0.95) -> pd.DataFrame:
    """Long table: model, metric, estimate, ci_lo, ci_hi, n_valid_resamples."""
    rows = []
    for n in point.index:
        for m in METRICS:
            if not np.isfinite(point.loc[n, m]):
                continue
            lo, hi = percentile_ci(boots[n][m].to_numpy(), level)
            rows.append({"model": n, "metric": m, "estimate": point.loc[n, m], "ci_lo": lo, "ci_hi": hi,
                         "n_valid_resamples": int(boots[n][m].notna().sum())})
    return pd.DataFrame(rows)


def paired_difference(point: pd.DataFrame, boots: dict, a: str, b: str, level: float = 0.95) -> pd.DataFrame:
    """a - b for every metric, with the bootstrap interval of the difference (same resamples)."""
    rows = []
    for m in METRICS:
        if not (np.isfinite(point.loc[a, m]) and np.isfinite(point.loc[b, m])):
            continue
        d = boots[a][m].to_numpy() - boots[b][m].to_numpy()
        lo, hi = percentile_ci(d, level)
        rows.append({"a": a, "b": b, "metric": m, "difference_a_minus_b": point.loc[a, m] - point.loc[b, m],
                     "ci_lo": lo, "ci_hi": hi, "excludes_zero": bool(np.isfinite(lo) and (lo > 0 or hi < 0))})
    return pd.DataFrame(rows)
