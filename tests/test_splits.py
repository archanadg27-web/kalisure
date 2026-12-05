"""Tests for patient-level splitting and the leakage check."""

import numpy as np
import pandas as pd
import pytest

from kalisure.data import SyntheticECGDataset
from kalisure.splits import (SPLIT_NAMES, LeakageError, attach_splits, check_no_patient_leakage,
                             naive_ecg_level_split, split_patients, summarize_splits)
from kalisure.utils import load_config

CFG = load_config()
FRAC = CFG["splits"]["fractions"]


@pytest.fixture(scope="module")
def md():
    ds = SyntheticECGDataset(seed=7, n_patients=400, link_cfg={"window_hours_before": 2, "window_hours_after": 2})
    return ds.metadata()


def test_split_has_no_patient_leakage(md):
    splits, _ = split_patients(md, FRAC, seed=42)
    report = check_no_patient_leakage(splits, md)
    assert report["patients_in_more_than_one_split"] == 0
    assert all(v == 0 for v in report["pairwise_patient_overlap"].values())
    assert sum(report["n_ecgs_per_split"].values()) == len(md)


def test_check_catches_a_patient_in_two_splits(md):
    splits, _ = split_patients(md, FRAC, seed=42)
    multi = splits.groupby("patient_id").size()
    pid = multi[multi >= 2].index[0]
    rows = splits.index[splits["patient_id"] == pid]
    bad = splits.copy()
    bad.loc[rows[0], "split"] = "train"
    bad.loc[rows[1], "split"] = "test"                           # same patient, two splits
    with pytest.raises(LeakageError, match="more than one split"):
        check_no_patient_leakage(bad, md)


def test_check_catches_the_naive_ecg_level_split(md):
    """The wrong way of splitting really does leak, and our check notices."""
    naive = naive_ecg_level_split(md, FRAC, seed=1)
    with pytest.raises(LeakageError):
        check_no_patient_leakage(naive, md)


def test_check_catches_other_problems(md):
    splits, _ = split_patients(md, FRAC, seed=42)
    with pytest.raises(LeakageError, match="no split assignment"):
        check_no_patient_leakage(splits.assign(split=[None] + splits["split"].tolist()[1:]), md)
    with pytest.raises(LeakageError, match="unknown split"):
        check_no_patient_leakage(splits.assign(split="val"), md)
    with pytest.raises(LeakageError, match="more than once"):
        check_no_patient_leakage(pd.concat([splits, splits.iloc[:1]]), md)
    with pytest.raises(LeakageError, match="empty"):
        check_no_patient_leakage(splits.assign(split=splits["split"].replace("test", "train")), md)
    with pytest.raises(LeakageError, match="cover exactly"):
        check_no_patient_leakage(splits.iloc[:-1], md)


def test_deterministic_and_independent_of_row_order(md):
    a, _ = split_patients(md, FRAC, seed=42)
    b, _ = split_patients(md.sample(frac=1, random_state=0), FRAC, seed=42)
    assert a.equals(b)
    c, _ = split_patients(md, FRAC, seed=43)
    assert not a["split"].equals(c["split"])                      # different seed -> different split


def test_fractions_are_respected_by_patients(md):
    splits, _ = split_patients(md, FRAC, seed=42)
    per = splits.groupby("split")["patient_id"].nunique()
    n = per.sum()
    for name in SPLIT_NAMES:
        assert per[name] / n == pytest.approx(FRAC[name], abs=0.04)


def test_every_split_contains_severe_cases(md):
    """Stratifying by the patient's worst class keeps rare severe cases in all three sets."""
    splits, _ = split_patients(md, FRAC, seed=42)
    table = summarize_splits(md, splits).set_index("split")
    assert (table["n_severe"] > 0).all()
    shares = table["pct_severe"]
    assert shares.max() - shares.min() < 6                        # similar prevalence across splits


def test_tiny_stratum_goes_to_train_with_warning():
    md = pd.DataFrame({"ecg_id": range(1, 8), "patient_id": [1, 1, 2, 3, 4, 5, 6],
                       "potassium": [4, 4, 4, 4, 4, 4, 7.0]})    # one severe patient only
    splits, warns = split_patients(md, FRAC, seed=0)
    assert any("only 1" in w for w in warns)
    assert splits.loc[splits["patient_id"] == 6, "split"].iloc[0] == "train"


def test_bad_fractions_rejected(md):
    with pytest.raises(ValueError):
        split_patients(md, {"train": 0.5, "calibration": 0.2, "test": 0.2}, seed=0)
    with pytest.raises(ValueError):
        split_patients(md, {"train": 0.8, "test": 0.2}, seed=0)


def test_attach_splits(md):
    splits, _ = split_patients(md, FRAC, seed=42)
    sub = md.iloc[:50]
    out = attach_splits(sub, splits)
    assert len(out) == 50 and out["split"].notna().all()
    with pytest.raises(LeakageError):
        attach_splits(md, splits.iloc[:10])
