"""Stage 3: patient-level train / calibration / test splits, plus a check that proves no leakage.

Why patient-level? One patient can have several ECGs, and a patient's ECGs look alike (same heart,
same baseline potassium). If ECGs are split at random, a patient's ECG can be in training and
their next ECG in testing; the model then "recognises the patient" and the test score is
inflated. Splitting by PATIENT removes this. The calibration set (used only for conformal
prediction in Stage 6) must also be patient-disjoint from training and test, otherwise the
coverage guarantee of conformal prediction is broken.

How we split
  1. Give every patient a stratum = their WORST severity class (0-3).
  2. Within each stratum shuffle the patients (seeded) and cut them by the configured fractions.
  3. Every ECG inherits its patient's split.
Result: the split is deterministic, patient-disjoint, and each split keeps a share of the rare
severe patients. Splitting is done on ALL linked ECGs BEFORE quality screening, so which ECGs
pass screening can never influence who ends up in which split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import severity_class

SPLIT_NAMES = ["train", "calibration", "test"]


class LeakageError(ValueError):
    """Raised when a split puts one patient (or one ECG) into more than one set."""


def _validate_fractions(fractions: dict) -> None:
    if set(fractions) != set(SPLIT_NAMES):
        raise ValueError(f"fractions must have exactly the keys {SPLIT_NAMES}, got {sorted(fractions)}")
    if any(v <= 0 for v in fractions.values()) or abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError(f"fractions must be positive and sum to 1, got {fractions}")


def patient_strata(md: pd.DataFrame, edges=(3.5, 5.0, 6.0)) -> pd.Series:
    """Worst severity class per patient (index = patient_id)."""
    sev = pd.Series(severity_class(md["potassium"].to_numpy(), edges), index=md.index)
    return sev.groupby(md["patient_id"]).max().rename("stratum")


def split_patients(md: pd.DataFrame, fractions: dict, seed: int,
                   edges=(3.5, 5.0, 6.0)) -> tuple[pd.DataFrame, list[str]]:
    """Assign every ECG in `md` to train / calibration / test by patient.

    md must have columns ecg_id, patient_id, potassium.
    Returns (splits, warnings); splits has columns ecg_id, patient_id, split.
    Same md + same seed -> identical result, whatever the row order of md.
    """
    _validate_fractions(fractions)
    for c in ("ecg_id", "patient_id", "potassium"):
        if c not in md.columns:
            raise ValueError(f"md is missing column '{c}'")

    strata = patient_strata(md, edges)
    rng = np.random.default_rng(seed)
    assignment: dict = {}
    warnings: list[str] = []

    for s in sorted(strata.unique()):
        pids = np.array(sorted(strata.index[strata == s]))   # sorted -> independent of input order
        rng.shuffle(pids)
        n = len(pids)
        if n < 3:
            warnings.append(f"stratum {s} (worst class) has only {n} patient(s); all put in train")
            n_cal = n_test = 0
        else:
            n_cal = max(1, int(round(n * fractions["calibration"])))
            n_test = max(1, int(round(n * fractions["test"])))
            if n_cal + n_test >= n:                           # keep at least one training patient
                n_cal = n_test = max(1, (n - 1) // 2)
        for p in pids[:n_cal]:
            assignment[p] = "calibration"
        for p in pids[n_cal:n_cal + n_test]:
            assignment[p] = "test"
        for p in pids[n_cal + n_test:]:
            assignment[p] = "train"

    out = md[["ecg_id", "patient_id"]].copy()
    out["split"] = out["patient_id"].map(assignment)
    return out.sort_values("ecg_id").reset_index(drop=True), warnings


def check_no_patient_leakage(splits: pd.DataFrame, md: pd.DataFrame | None = None) -> dict:
    """PROVE the split is clean. Raises LeakageError on the first problem; otherwise returns a report.

    Checks (computed from the table itself, not from how it was made):
      1. only the three known split names, no missing assignments
      2. every ECG appears exactly once
      3. every patient appears in exactly ONE split          <- the leakage check
      4. pairwise patient-set intersections are empty (same fact, shown explicitly)
      5. no split is empty
      6. if md is given: the split covers exactly the ECGs of md, with matching patient ids
    """
    for c in ("ecg_id", "patient_id", "split"):
        if c not in splits.columns:
            raise LeakageError(f"splits is missing column '{c}'")
    if splits["split"].isna().any():
        raise LeakageError(f"{int(splits['split'].isna().sum())} ECGs have no split assignment")
    unknown = set(splits["split"]) - set(SPLIT_NAMES)
    if unknown:
        raise LeakageError(f"unknown split names: {sorted(unknown)}")
    if splits["ecg_id"].duplicated().any():
        raise LeakageError("an ECG appears more than once in the splits table")

    per_patient = splits.groupby("patient_id")["split"].nunique()
    leaked = per_patient[per_patient > 1]
    if len(leaked):
        raise LeakageError(f"{len(leaked)} patients appear in more than one split, e.g. {leaked.index[:5].tolist()}")

    sets = {s: set(splits.loc[splits["split"] == s, "patient_id"]) for s in SPLIT_NAMES}
    overlaps = {}
    for i, a in enumerate(SPLIT_NAMES):
        for b in SPLIT_NAMES[i + 1:]:
            inter = sets[a] & sets[b]
            overlaps[f"{a}&{b}"] = len(inter)
            if inter:
                raise LeakageError(f"{len(inter)} patients are in both {a} and {b}")
    empty = [s for s in SPLIT_NAMES if not sets[s]]
    if empty:
        raise LeakageError(f"empty split(s): {empty}")

    if md is not None:
        if set(md["ecg_id"]) != set(splits["ecg_id"]):
            raise LeakageError("splits do not cover exactly the ECGs of the metadata")
        merged = md[["ecg_id", "patient_id"]].merge(splits[["ecg_id", "patient_id"]], on="ecg_id",
                                                    suffixes=("_md", "_split"))
        if (merged["patient_id_md"] != merged["patient_id_split"]).any():
            raise LeakageError("patient ids in the splits table differ from the metadata")

    return {
        "n_ecgs": int(len(splits)), "n_patients": int(len(per_patient)),
        "patients_in_more_than_one_split": 0, "pairwise_patient_overlap": overlaps,
        "n_patients_per_split": {s: len(sets[s]) for s in SPLIT_NAMES},
        "n_ecgs_per_split": {s: int((splits["split"] == s).sum()) for s in SPLIT_NAMES},
        "status": "OK: no patient appears in more than one split",
    }


def naive_ecg_level_split(md: pd.DataFrame, fractions: dict, seed: int) -> pd.DataFrame:
    """The WRONG way (random split of ECGs). Only used to show how much leakage it causes."""
    rng = np.random.default_rng(seed)
    r = rng.random(len(md))
    c1, c2 = fractions["train"], fractions["train"] + fractions["calibration"]
    out = md[["ecg_id", "patient_id"]].copy()
    out["split"] = np.where(r < c1, "train", np.where(r < c2, "calibration", "test"))
    return out


def attach_splits(meta: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Add a 'split' column to any ECG table with an ecg_id column (e.g. Preprocessed.meta)."""
    out = meta.merge(splits[["ecg_id", "split"]], on="ecg_id", how="left")
    if out["split"].isna().any():
        raise LeakageError("some ECGs have no split (were they not part of the split table?)")
    return out


def summarize_splits(md: pd.DataFrame, splits: pd.DataFrame, edges=(3.5, 5.0, 6.0),
                     severe_threshold: float = 6.0) -> pd.DataFrame:
    """Table for the paper: patients, ECGs, potassium and severity counts per split."""
    df = md[["ecg_id", "patient_id", "potassium"]].merge(splits[["ecg_id", "split"]], on="ecg_id")
    df["cls"] = severity_class(df["potassium"].to_numpy(), edges)
    rows = []
    for s in SPLIT_NAMES:
        d = df[df["split"] == s]
        rows.append({
            "split": s, "patients": d["patient_id"].nunique(), "ecgs": len(d),
            "mean_K": round(d["potassium"].mean(), 2),
            "n_low": int((d["cls"] == 0).sum()), "n_ref": int((d["cls"] == 1).sum()),
            "n_raised": int((d["cls"] == 2).sum()), "n_severe": int((d["potassium"] >= severe_threshold).sum()),
            "pct_severe": round(100 * (d["potassium"] >= severe_threshold).mean(), 1),
        })
    return pd.DataFrame(rows)


def split_train_validation(md_train: pd.DataFrame, val_fraction: float, seed: int,
                           edges=(3.5, 5.0, 6.0)) -> tuple[pd.Series, list[str]]:
    """Carve a patient-level VALIDATION set out of the TRAIN rows (used only for early stopping).

    md_train must contain only train-split ECGs (columns ecg_id, patient_id, potassium). The
    calibration and test sets are never touched: the validation set must not come from them
    (calibration is reserved for conformal prediction, test for the final numbers).
    Stratified by each patient's worst severity class, like split_patients.
    Returns (labels indexed like md_train: 'fit' or 'val', warnings).
    """
    if not 0 < val_fraction < 0.5:
        raise ValueError("val_fraction must be between 0 and 0.5")
    strata = patient_strata(md_train, edges)
    rng = np.random.default_rng(seed + 1)               # +1: independent of the main split's random stream
    val_patients, warnings = set(), []
    for s in sorted(strata.unique()):
        pids = np.array(sorted(strata.index[strata == s]))
        rng.shuffle(pids)
        n = len(pids)
        if n < 3:
            warnings.append(f"validation: stratum {s} has only {n} train patient(s); none held out")
            continue
        n_val = min(max(1, int(round(n * val_fraction))), n - 1)
        val_patients.update(pids[:n_val].tolist())
    labels = np.where(md_train["patient_id"].isin(val_patients), "val", "fit")
    return pd.Series(labels, index=md_train.index, name="role"), warnings
