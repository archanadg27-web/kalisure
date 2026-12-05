"""Stage 9a: everything the dashboard needs that is NOT drawing (pure NumPy; fully unit-tested).

The dashboard never runs a model and never touches a dataset. It reads a small "demo bundle" (.npz) made by
scripts/stage9_build_demo.py from the Stage 5-7 outputs. A bundle holds, for ~100 TEST ECGs of ONE lead:
the signal, the attribution map, the T-wave windows, the true and predicted potassium, the conformal interval
and the abstain flag. So the app is light, fast, and cannot leak anything it was not given.

Safety rules enforced here
  * load_bundle() REFUSES a bundle unless its metadata say: simulated potassium labels AND no real patient data.
  * Wording: "screening aid, not a diagnosis"; potassium is shown as a RANGE with a point estimate; abstention
    shows the fixed message. No wording that overstates what the tool can do (a test scans the app source).

Three preset cases (chosen by explicit, deterministic rules - see select_presets)
  confident_correct  accepted, correct severity class, interval contains the truth, smallest error
  abstained          a severe ECG the system referred for a blood draw (interval contains 6.0)
  failure            the worst accepted case: a missed severe ECG if any; else a truth outside the interval
These are SELECTED to illustrate behaviour. They are not a sample and not an evaluation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .conformal import DEFAULT_MESSAGE as ABSTAIN_MESSAGE
from .conformal import abstain_rule
from .explain_metrics import _runs
from .utils import severity_class

DISCLAIMER = "Screening aid, not a diagnosis. Confirm with a venous blood test."
SYNTHETIC_BANNER = ("SYNTHETIC DEMO: simulated ECGs and simulated potassium values. No real patient data. "
                    "Nothing shown here is a research finding.")
ATTRIBUTION_NOTE = ("Red = where the model's output is most sensitive (Integrated Gradients). "
                    "Blue = detected T-wave windows. This shows where the model looks, not proof of mechanism.")

CLASS_LABELS = ["Low (< 3.5)", "Usual range (3.5 - 5.0)", "Raised (> 5.0 to < 6.0)", "Severe range (>= 6.0)"]
BAND_COLORS = ["#8FB8DE", "#CFE8CF", "#F6D58E", "#E8837A"]          # low, usual, raised, severe
BADGE_STYLE = {                                                      # class -> (text, colour)
    0: ("LOW RANGE", "#4A7FB5"), 1: ("USUAL RANGE", "#3E8E4A"),
    2: ("RAISED", "#C98A00"), 3: ("SEVERE RANGE", "#B3261E")}
ABSTAIN_STYLE = ("UNCERTAIN", "#7A5195")

REQUIRED_ARRAYS = ("ecg_id", "signal", "attr", "tmask", "k_true", "k_pred", "lo", "hi", "abstain")


class DemoSafetyError(RuntimeError):
    pass


@dataclass
class Bundle:
    a: dict            # arrays
    meta: dict

    @property
    def n(self) -> int:
        return len(self.a["k_true"])

    @property
    def fs(self) -> float:
        return float(self.meta["fs"])


# ---------------------------------------------------------------------------------------------
# building / saving / loading
# ---------------------------------------------------------------------------------------------
def make_bundle_arrays(signal: np.ndarray, attr: np.ndarray, tmask: np.ndarray, k_true: np.ndarray,
                       k_pred: np.ndarray, q: float, ecg_id: np.ndarray, threshold: float = 6.0,
                       max_width: float | None = None) -> dict:
    """signal/attr (N, T) for the ONE displayed channel (attr = |attribution| summed over model input leads)."""
    if not np.isfinite(q):
        raise ValueError("conformal quantile is infinite: too few calibration ECGs for this alpha")
    k_pred = np.asarray(k_pred, float)
    lo, hi = k_pred - q, k_pred + q
    ab = abstain_rule(lo, hi, threshold, max_width)
    return {"ecg_id": np.asarray(ecg_id), "signal": np.asarray(signal, np.float32),
            "attr": np.asarray(attr, np.float32), "tmask": np.asarray(tmask, bool),
            "k_true": np.asarray(k_true, float), "k_pred": k_pred, "lo": lo, "hi": hi, "abstain": ab}


def write_bundle(path, arrays: dict, meta: dict) -> None:
    np.savez_compressed(path, **arrays, meta_json=np.array(json.dumps(meta)))


def check_meta_safe(meta: dict) -> None:
    if not meta.get("is_synthetic_labels", False) or meta.get("contains_real_patient_data", True):
        raise DemoSafetyError(
            "Refusing to load this demo bundle: it is not marked as simulated labels with no real patient data.")


def load_bundle(path) -> Bundle:
    with np.load(Path(path), allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        check_meta_safe(meta)
        arrays = {k: z[k] for k in REQUIRED_ARRAYS if k in z.files}
    missing = [k for k in REQUIRED_ARRAYS if k not in arrays]
    if missing:
        raise ValueError(f"demo bundle is missing arrays: {missing}")
    n = len(arrays["k_true"])
    if any(len(arrays[k]) != n for k in REQUIRED_ARRAYS) or arrays["signal"].shape != arrays["attr"].shape:
        raise ValueError("demo bundle arrays have inconsistent shapes")
    return Bundle(arrays, meta)


# ---------------------------------------------------------------------------------------------
# preset selection
# ---------------------------------------------------------------------------------------------
def select_presets(k_true, k_pred, lo, hi, abstain, threshold=6.0, edges=(3.5, 5.0, 6.0)) -> dict:
    """name -> (index or None, one-line reason). Deterministic: ties go to the lowest index."""
    k_true, k_pred, lo, hi = (np.asarray(a, float) for a in (k_true, k_pred, lo, hi))
    ab = np.asarray(abstain, bool)
    acc = ~ab
    err = np.abs(k_pred - k_true)
    covered = (k_true >= lo) & (k_true <= hi)
    same_class = severity_class(k_true, edges) == severity_class(k_pred, edges)
    sev = k_true >= threshold
    out = {}

    cand = np.where(acc & same_class & covered)[0]
    out["confident_correct"] = ((int(cand[np.argmin(err[cand])]), "Accepted; severity class and interval both correct; smallest error.")
                                if len(cand) else (None, "No accepted case with a correct class and covered truth."))

    cand = np.where(ab & sev)[0]
    if len(cand):
        out["abstained"] = (int(cand[np.argmin(np.abs(k_pred[cand] - threshold))]),
                            "A severe ECG referred for a blood draw: its interval contains 6.0.")
    else:
        cand = np.where(ab)[0]
        out["abstained"] = ((int(cand[np.argmin(np.abs(k_pred[cand] - threshold))]), "Referred for a blood draw (no severe ECG was abstained on in this sample).")
                            if len(cand) else (None, "The system never abstained in this sample."))

    cand = np.where(acc & sev & (k_pred < threshold))[0]
    if len(cand):
        out["failure"] = (int(cand[np.argmax(err[cand])]), "A MISSED severe ECG: accepted, but predicted below 6.0.")
    else:
        cand = np.where(acc & ~covered)[0]
        if len(cand):
            out["failure"] = (int(cand[np.argmax(err[cand])]), "Accepted, but the true value lies OUTSIDE the interval.")
        else:
            cand = np.where(acc & ~same_class)[0]
            if len(cand):
                out["failure"] = (int(cand[np.argmax(err[cand])]), "Accepted with the wrong severity class.")
            else:
                cand = np.where(acc)[0]
                out["failure"] = ((int(cand[np.argmax(err[cand])]), "No outright failure in this sample; this is the accepted case with the largest error.")
                                  if len(cand) else (None, "No accepted case."))
    return out


# ---------------------------------------------------------------------------------------------
# what to show for one case
# ---------------------------------------------------------------------------------------------
def interval_text(lo: float, hi: float) -> str:
    return f"{lo:.1f} to {hi:.1f} mEq/L"


def badge_for(k_pred: float, abstained: bool, edges=(3.5, 5.0, 6.0)) -> tuple[str, str]:
    """(text, colour). An abstained case never shows a severity class: the honest answer is 'uncertain'."""
    if abstained:
        return ABSTAIN_STYLE
    return BADGE_STYLE[int(severity_class(np.array([k_pred]), edges)[0])]


def outcome_text(k_true: float, k_pred: float, lo: float, hi: float, abstained: bool, threshold=6.0) -> str:
    """Plain-language comparison with the (simulated) laboratory value, for the 'reveal' toggle."""
    sev = k_true >= threshold
    if abstained:
        msg = ("Referred for a blood draw. The laboratory value is severe, so referral was the safe outcome."
               if sev else "Referred for a blood draw; the laboratory value was below 6.0.")
    elif sev and k_pred < threshold:
        msg = "Missed: the laboratory value is severe but the estimate was below 6.0."
    elif sev:
        msg = "Flagged correctly as severe range."
    elif k_pred >= threshold:
        msg = "False alarm: estimate in the severe range but the laboratory value was below 6.0."
    else:
        msg = "Estimate and laboratory value are on the same side of 6.0."
    if not (lo <= k_true <= hi):
        msg += " However, the laboratory value lies outside the estimated range, so the range did not contain it."
    return msg


def ecg_view(b: Bundle, i: int) -> dict:
    """Plain Python/NumPy description of the ECG panel: time axis, signal, normalised attribution, T-windows (s)."""
    sig = b.a["signal"][i].astype(float)
    t = np.arange(len(sig)) / b.fs
    attr = b.a["attr"][i].astype(float)
    attr = attr / attr.max() if attr.max() > 0 else attr
    wins = [(a / b.fs, (e + 1) / b.fs) for a, e in _runs(b.a["tmask"][i])]
    return {"t": t, "signal": sig, "attr": attr, "twave_windows_s": wins}


def sample_counts(b: Bundle) -> dict:
    ab = b.a["abstain"].astype(bool)
    return {"n": b.n, "accepted": int((~ab).sum()), "abstained": int(ab.sum())}
