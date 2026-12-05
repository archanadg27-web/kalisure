"""Stage 6: split-conformal prediction intervals and the abstention rule (pure NumPy, no PyTorch needed).

Split conformal regression, step by step
  1. Fit ANY point model on the training patients (ridge, gradient boosting, the deep network ...).
  2. On the CALIBRATION split (never used for fitting) compute residuals  s_i = |y_i - yhat_i|.
  3. q = the k-th smallest residual with k = ceil((n+1)(1-alpha)).   (if k > n there are too few
     calibration ECGs for this alpha: q = infinity, every interval is infinite and everything abstains.)
  4. Interval for a new ECG:  [yhat - q, yhat + q].

What is guaranteed - and what is not
  * If calibration and test ECGs are EXCHANGEABLE, then P(y in interval) >= 1 - alpha, MARGINALLY: averaged
    over test ECGs and over the random draw of the calibration set.
  * It is NOT coverage for the severe patients specifically. Severe cases are rare and often have larger
    errors, so coverage inside the severe group can be well below 1 - alpha. We therefore REPORT coverage
    within severe ECGs separately instead of assuming it.
  * Several ECGs of one patient are not exchangeable with each other. We split by patient, so calibration
    and test patients are different people, but ECGs inside the calibration set are correlated; the nominal
    level is then approximate. Check empirical coverage on the test split (stage6_check does).
  * It says nothing about a new hospital, device or population (distribution shift).
  * Absolute-residual intervals have the SAME width for every ECG, so a width rule is a global switch,
    not a per-ECG "I am unsure" signal. The per-ECG signal is whether the interval crosses 6.0.
    Normalised (locally adaptive) intervals are a possible extension, listed as a limitation.

Abstention rule
  abstain  if  lo <= threshold <= hi          (interval contains 6.0: cannot tell severe from not severe)
        or     hi - lo > max_width            (interval too wide to be useful; optional)
  otherwise accept, and call the ECG "severe" if the point estimate >= threshold.

Outcomes for ECGs whose TRUE potassium is >= threshold
  caught    accepted and predicted >= threshold
  referred  abstained -> "Uncertain: order venous blood draw" (the blood test then decides)
  missed    accepted but predicted < threshold  <- the dangerous outcome
"""

from __future__ import annotations

import math

import numpy as np

DEFAULT_MESSAGE = "Uncertain: order venous blood draw"


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest score; +inf if that index exceeds n."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if n == 0:
        raise ValueError("need at least one calibration score")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    k = math.ceil((n + 1) * (1 - alpha))
    return float("inf") if k > n else float(s[k - 1])


class SplitConformal:
    def __init__(self, alpha: float = 0.10):
        self.alpha = alpha
        self.q_: float | None = None
        self.n_cal_: int | None = None

    def fit(self, y_cal: np.ndarray, pred_cal: np.ndarray) -> "SplitConformal":
        y_cal, pred_cal = np.asarray(y_cal, float), np.asarray(pred_cal, float)
        if y_cal.shape != pred_cal.shape:
            raise ValueError("y_cal and pred_cal must have the same shape")
        self.q_ = conformal_quantile(np.abs(y_cal - pred_cal), self.alpha)
        self.n_cal_ = len(y_cal)
        return self

    def interval(self, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.q_ is None:
            raise RuntimeError("call fit() first")
        pred = np.asarray(pred, float)
        return pred - self.q_, pred + self.q_


def abstain_rule(lo: np.ndarray, hi: np.ndarray, threshold: float = 6.0,
                 max_width: float | None = None) -> np.ndarray:
    """True where KaliSure should abstain. An infinite interval always contains the threshold."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    crosses = (lo <= threshold) & (threshold <= hi)
    too_wide = (hi - lo) > max_width if max_width is not None else np.zeros_like(crosses)
    return crosses | too_wide


def evaluate_abstention(y: np.ndarray, pred: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                        abstain: np.ndarray, threshold: float = 6.0) -> dict:
    """Coverage, width, abstention rate and the severe-case outcomes (point estimates; Stage 8 adds CIs)."""
    y, pred, lo, hi = (np.asarray(a, float) for a in (y, pred, lo, hi))
    abstain = np.asarray(abstain, bool)
    n = len(y)
    sev = y >= threshold
    acc = ~abstain
    covered = (y >= lo) & (y <= hi)
    finite = np.isfinite(hi - lo)
    caught = int((sev & acc & (pred >= threshold)).sum())
    missed = int((sev & acc & (pred < threshold)).sum())
    referred = int((sev & abstain).sum())
    n_sev = int(sev.sum())
    no_abstain_sens = float((pred[sev] >= threshold).mean()) if n_sev else np.nan
    return {
        "n": n, "n_severe": n_sev,
        "coverage": float(covered.mean()),
        "coverage_severe": float(covered[sev].mean()) if n_sev else np.nan,
        "mean_width": float((hi - lo)[finite].mean()) if finite.any() else float("inf"),
        "abstention_rate": float(abstain.mean()),
        "severe_caught": caught, "severe_referred": referred, "severe_missed": missed,
        "severe_missed_without_abstention": int((sev & (pred < threshold)).sum()),
        # of the severe ECGs the system ANSWERED on, how many did it get right:
        "sensitivity_after_abstention": caught / (caught + missed) if (caught + missed) else np.nan,
        # fraction of severe ECGs that were either flagged or sent for a blood test:
        "severe_caught_or_referred": (caught + referred) / n_sev if n_sev else np.nan,
        "sensitivity_without_abstention": no_abstain_sens,
        "mae_accepted": float(np.abs(y - pred)[acc].mean()) if acc.any() else np.nan,
        "mae_all": float(np.abs(y - pred).mean()),
    }
