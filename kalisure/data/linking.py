"""Link each ECG to the nearest potassium lab value within a time window.

Why this matters: potassium changes over hours (dialysis, medication, meals), so an ECG is only
a meaningful input for a lab drawn close in time. The window is a *scientific choice* you must
justify and report in the paper; try a few values (e.g. 1 h, 2 h, 6 h) as a sensitivity analysis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _require(df: pd.DataFrame, cols: list[str], what: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{what} is missing columns: {missing}")


def link_ecg_to_potassium(
    ecgs: pd.DataFrame,
    labs: pd.DataFrame,
    window_hours_before: float = 2.0,
    window_hours_after: float = 2.0,
    valid_range: tuple[float, float] = (1.5, 10.0),
) -> tuple[pd.DataFrame, dict]:
    """Attach the nearest-in-time potassium lab to each ECG (same patient only).

    Parameters
    ----------
    ecgs : columns ecg_id (unique), patient_id, ecg_time
    labs : columns patient_id, lab_time, potassium (mEq/L). patient_id must have the same
           dtype as in `ecgs`.
    window_hours_before : a lab drawn up to this many hours BEFORE the ECG is allowed
    window_hours_after  : a lab drawn up to this many hours AFTER the ECG is allowed
    valid_range : labs outside this range are treated as data errors and ignored

    Returns
    -------
    linked : the ECG rows that found a lab, plus columns potassium, lab_time, lab_delta_hours
             (lab_time - ecg_time in hours; negative = lab was before the ECG)
    stats  : counts you should report in the paper (yield of the linking step)

    Rules: nearest lab by absolute time difference; exact ties go to the EARLIER lab
    (deterministic); a lab from another patient is never used.
    """
    _require(ecgs, ["ecg_id", "patient_id", "ecg_time"], "ecgs")
    _require(labs, ["patient_id", "lab_time", "potassium"], "labs")
    if ecgs["ecg_id"].duplicated().any():
        raise ValueError("ecgs has duplicate ecg_id values.")
    if window_hours_before < 0 or window_hours_after < 0:
        raise ValueError("Window sizes must be >= 0 hours.")

    ecgs = ecgs.copy()
    ecgs["ecg_time"] = pd.to_datetime(ecgs["ecg_time"])
    labs = labs.copy()
    labs["lab_time"] = pd.to_datetime(labs["lab_time"])

    # 1) drop incomplete and physiologically implausible labs
    n_labs_input = len(labs)
    labs = labs.dropna(subset=["lab_time", "potassium"])
    lo, hi = valid_range
    plausible = labs["potassium"].between(lo, hi)
    n_implausible = int((~plausible).sum())
    labs = labs[plausible]

    # 2) pair every ECG with every lab of the same patient. Fine at PTB-XL scale; for the full
    #    MIMIC labevents table, first filter labs to your CKD cohort + potassium itemids.
    pairs = ecgs[["ecg_id", "patient_id", "ecg_time"]].merge(
        labs[["patient_id", "lab_time", "potassium"]], on="patient_id", how="inner"
    )
    pairs["lab_delta_hours"] = (pairs["lab_time"] - pairs["ecg_time"]).dt.total_seconds() / 3600.0

    # 3) keep labs inside the (possibly asymmetric) window
    inside = (pairs["lab_delta_hours"] >= -window_hours_before) & (
        pairs["lab_delta_hours"] <= window_hours_after
    )
    pairs = pairs[inside].copy()

    # 4) per ECG keep the nearest lab; ties -> earlier lab
    pairs["abs_delta"] = pairs["lab_delta_hours"].abs()
    pairs = pairs.sort_values(["ecg_id", "abs_delta", "lab_time"]).drop_duplicates("ecg_id", keep="first")

    linked = ecgs.merge(
        pairs[["ecg_id", "potassium", "lab_time", "lab_delta_hours"]], on="ecg_id", how="inner"
    ).reset_index(drop=True)

    stats = {
        "n_ecgs": int(len(ecgs)),
        "n_labs_input": int(n_labs_input),
        "n_labs_implausible_dropped": n_implausible,
        "n_linked": int(len(linked)),
        "n_unlinked": int(len(ecgs) - len(linked)),
        "link_rate": float(len(linked) / len(ecgs)) if len(ecgs) else float("nan"),
        "median_abs_delta_hours": float(np.median(np.abs(linked["lab_delta_hours"]))) if len(linked) else float("nan"),
        "window_hours_before": window_hours_before,
        "window_hours_after": window_hours_after,
    }
    return linked, stats
