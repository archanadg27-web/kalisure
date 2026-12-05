"""Stage 5a: array preparation for the deep model (NumPy only, so it is fully unit-tested without PyTorch).

* `to_model_array`  ECGs (N, T, 12) -> chosen leads in the layout PyTorch convolutions want: (N, C, T).
* `LeadScaler`      divides every lead by its standard deviation, measured on the FITTING data only.
                    One number per lead for the whole data set - NOT per-ECG scaling, because the absolute
                    height of a T-wave (in mV) is exactly the information the model should keep.
* `TargetScaler`    standardises potassium for the regression loss (mean/std from the fitting data only).

Everything that is "learned from data" (scaler statistics) is fitted on the fitting split and then applied
unchanged to validation, calibration and test ECGs. Fitting it on all data would leak test information.
"""

from __future__ import annotations

import numpy as np

from .preprocessing import select_leads


def to_model_array(X: np.ndarray, lead_config: str) -> np.ndarray:
    """(N, T, 12) float32 -> (N, C, T) float32, C = 12, 1 (Lead I) or 1 (Lead II)."""
    sel = select_leads(X, lead_config)                      # (N, T, C)
    return np.ascontiguousarray(sel.transpose(0, 2, 1), dtype=np.float32)


class LeadScaler:
    """Per-lead scale factor: x / std. Fit on fitting data only."""

    def __init__(self) -> None:
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "LeadScaler":
        if X.ndim != 3:
            raise ValueError("expected (N, C, T)")
        std = X.std(axis=(0, 2)).astype(np.float64)
        self.std_ = np.where(std < 1e-6, 1.0, std)           # a dead lead must not divide by ~0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.std_ is None:
            raise RuntimeError("LeadScaler is not fitted")
        if X.shape[1] != len(self.std_):
            raise ValueError(f"scaler was fitted on {len(self.std_)} leads, got {X.shape[1]}")
        return (X / self.std_[None, :, None]).astype(np.float32)

    def to_list(self) -> list[float]:
        return [float(v) for v in self.std_]

    @classmethod
    def from_list(cls, values) -> "LeadScaler":
        s = cls()
        s.std_ = np.asarray(values, dtype=np.float64)
        return s


class TargetScaler:
    """Potassium <-> standardised potassium. Fit on fitting data only."""

    def __init__(self, mean: float | None = None, std: float | None = None) -> None:
        self.mean_, self.std_ = mean, std

    def fit(self, k: np.ndarray) -> "TargetScaler":
        k = np.asarray(k, dtype=np.float64)
        self.mean_ = float(k.mean())
        self.std_ = float(k.std()) if k.std() > 1e-6 else 1.0
        return self

    def transform(self, k) -> np.ndarray:
        return ((np.asarray(k, dtype=np.float64) - self.mean_) / self.std_).astype(np.float32)

    def inverse(self, z) -> np.ndarray:
        return np.asarray(z, dtype=np.float64) * self.std_ + self.mean_


def severe_labels(k: np.ndarray, threshold: float = 6.0) -> np.ndarray:
    """1.0 if potassium >= threshold else 0.0 (float32, as the loss wants)."""
    return (np.asarray(k, dtype=np.float64) >= threshold).astype(np.float32)


def auto_pos_weight(y_severe: np.ndarray) -> float:
    """(#not severe / #severe): makes the rare class count as much as the common one in the loss.
    Returns 1.0 (and the caller should warn) if there are no severe cases at all."""
    pos = float(np.sum(y_severe))
    neg = float(len(y_severe) - pos)
    return neg / pos if pos > 0 else 1.0
