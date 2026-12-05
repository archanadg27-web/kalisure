"""Tests for the NumPy-only parts of Stage 5 (run everywhere, no PyTorch needed)."""

import numpy as np
import pytest

from kalisure.data import SyntheticECGDataset
from kalisure.deep_data import LeadScaler, TargetScaler, auto_pos_weight, severe_labels, to_model_array
from kalisure.splits import check_no_patient_leakage, split_patients, split_train_validation
from kalisure.utils import load_config

CFG = load_config()


def test_to_model_array_layout_and_lead_content():
    X = np.arange(12, dtype=np.float32)[None, None, :] * np.ones((3, 50, 12), np.float32)   # value == lead index
    a12, a1, a2 = to_model_array(X, "12lead"), to_model_array(X, "I"), to_model_array(X, "II")
    assert a12.shape == (3, 12, 50) and a1.shape == (3, 1, 50) and a2.shape == (3, 1, 50)
    assert a12.flags["C_CONTIGUOUS"] and a12.dtype == np.float32
    assert (a1 == 0).all() and (a2 == 1).all()
    assert (a12[:, 5, :] == 5).all()


def test_lead_scaler_fits_on_given_data_only_and_keeps_relative_amplitude():
    rng = np.random.default_rng(0)
    fit = np.stack([rng.normal(0, 1.0, (20, 100)), rng.normal(0, 4.0, (20, 100))], axis=1)   # lead std 1 and 4
    s = LeadScaler().fit(fit)
    assert s.std_ == pytest.approx([1.0, 4.0], rel=0.1)
    out = s.transform(fit)
    assert out.std(axis=(0, 2)) == pytest.approx([1.0, 1.0], rel=0.01)
    # a new ECG is scaled with the FITTED numbers (not its own): a doubled-amplitude ECG stays doubled
    new = fit[:1] * 2.0
    assert s.transform(new).std() == pytest.approx(2 * out[:1].std(), rel=1e-5)


def test_lead_scaler_dead_lead_and_errors():
    X = np.zeros((5, 2, 10), np.float32)
    X[:, 0] = np.random.default_rng(0).normal(size=(5, 10))
    s = LeadScaler().fit(X)
    assert s.std_[1] == 1.0 and np.isfinite(s.transform(X)).all()
    with pytest.raises(ValueError):
        s.transform(np.zeros((1, 3, 10), np.float32))
    with pytest.raises(RuntimeError):
        LeadScaler().transform(X)
    assert LeadScaler.from_list(s.to_list()).std_ == pytest.approx(s.std_)


def test_target_scaler_roundtrip():
    k = np.array([3.0, 4.0, 5.0, 6.0, 7.0])
    t = TargetScaler().fit(k)
    z = t.transform(k)
    assert z.mean() == pytest.approx(0, abs=1e-6) and z.std() == pytest.approx(1, abs=1e-6)
    assert t.inverse(z) == pytest.approx(k, abs=1e-5)


def test_severe_labels_and_pos_weight():
    k = np.array([5.9, 6.0, 7.0, 4.0, 4.5, 5.0, 5.5, 3.0, 4.2, 4.8])
    y = severe_labels(k)
    assert y.tolist() == [0, 1, 1, 0, 0, 0, 0, 0, 0, 0] and y.dtype == np.float32
    assert auto_pos_weight(y) == pytest.approx(8 / 2)
    assert auto_pos_weight(np.zeros(5)) == 1.0


def test_validation_split_is_inside_train_patient_disjoint_and_deterministic():
    ds = SyntheticECGDataset(seed=9, n_patients=300, link_cfg={"window_hours_before": 2, "window_hours_after": 2})
    md = ds.metadata()
    splits, _ = split_patients(md, CFG["splits"]["fractions"], seed=42)
    check_no_patient_leakage(splits, md)
    train = md.merge(splits[["ecg_id", "split"]], on="ecg_id").query("split == 'train'").reset_index(drop=True)

    roles, warns = split_train_validation(train, 0.15, seed=42)
    fit_p = set(train.loc[roles == "fit", "patient_id"])
    val_p = set(train.loc[roles == "val", "patient_id"])
    assert fit_p and val_p and not fit_p & val_p                       # no patient on both sides
    cal_test_p = set(splits.loc[splits["split"] != "train", "patient_id"])
    assert not val_p & cal_test_p and not fit_p & cal_test_p           # calibration and test untouched
    assert len(val_p) / (len(val_p) + len(fit_p)) == pytest.approx(0.15, abs=0.04)
    assert (train.loc[roles == "val", "potassium"] >= 6.0).sum() > 0   # validation keeps some severe cases

    roles2, _ = split_train_validation(train.sample(frac=1, random_state=0), 0.15, seed=42)
    assert set(train.loc[roles == "val", "ecg_id"]) == set(
        train.sample(frac=1, random_state=0).loc[roles2 == "val", "ecg_id"])   # independent of row order


def test_validation_split_bad_fraction():
    ds = SyntheticECGDataset(seed=9, n_patients=40, link_cfg={"window_hours_before": 2, "window_hours_after": 2})
    with pytest.raises(ValueError):
        split_train_validation(ds.metadata(), 0.6, seed=0)
