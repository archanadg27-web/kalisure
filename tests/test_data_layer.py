"""Tests for the data-loader interface, synthetic loader, MIMIC stub, config and severity classes."""

import numpy as np
import pytest

from kalisure.data import REQUIRED_METADATA_COLUMNS, SyntheticECGDataset, get_dataset
from kalisure.utils import assert_demo_safe, load_config, severity_class


@pytest.fixture(scope="module")
def ds():
    return SyntheticECGDataset(seed=1, n_patients=120, link_cfg={"window_hours_before": 2, "window_hours_after": 2})


def test_metadata_schema(ds):
    md = ds.metadata()
    assert all(c in md.columns for c in REQUIRED_METADATA_COLUMNS)
    assert md["potassium"].notna().all() and md["ecg_id"].is_unique
    assert md["lab_delta_hours"].abs().max() <= 2.0 + 1e-9      # linking window respected
    assert 0 < len(md) < ds.linking_stats["n_ecgs"]             # some ECGs were (correctly) dropped


def test_signal_shape_and_determinism(ds):
    i = int(ds.metadata()["ecg_id"].iloc[0])
    a, b = ds.load_signal(i), ds.load_signal(i)
    assert a.shape == (5000, 12) and a.dtype == np.float32
    assert np.array_equal(a, b)                                  # same ECG every call
    other = SyntheticECGDataset(seed=1, n_patients=120, link_cfg={"window_hours_before": 2, "window_hours_after": 2})
    assert np.array_equal(a, other.load_signal(i))               # same seed -> same dataset


def test_load_signals_stacks(ds):
    ids = ds.metadata()["ecg_id"].iloc[:4]
    assert ds.load_signals(ids).shape == (4, 5000, 12)


def test_synthetic_coupling_exists(ds):
    """The made-up T-wave/K link must be detectable (otherwise later stages have nothing to learn)."""
    md = ds.metadata().iloc[:150]
    amps = []
    for i in md["ecg_id"]:
        sig, fid = ds.load_signal(i), ds.fiducials(i)
        amps.append(np.mean([sig[tp, 1] for tp in fid["t_peaks"]]))   # Lead II value at T peaks
    assert np.corrcoef(amps, md["potassium"])[0, 1] > 0.4


def test_flags_and_banner(ds):
    assert ds.is_synthetic_labels and ds.is_synthetic_signals and not ds.contains_real_patient_data
    assert "SYNTHETIC" in ds.banner()
    assert_demo_safe(ds)  # synthetic data is allowed in the demo


def test_mimic_stub_is_honest_and_blocked_from_demo():
    cfg = load_config()
    mimic = get_dataset(cfg, "mimic")
    with pytest.raises(NotImplementedError):
        mimic.metadata()
    with pytest.raises(RuntimeError):
        assert_demo_safe(mimic)


def test_ptbxl_missing_folder_gives_clear_error(tmp_path):
    cfg = load_config()
    cfg["data"]["paths"]["ptbxl_root"] = str(tmp_path)
    with pytest.raises(FileNotFoundError, match="PTB-XL"):
        get_dataset(cfg, "ptbxl").metadata()


def test_unknown_source_raises():
    with pytest.raises(ValueError):
        get_dataset(load_config(), "nonsense")


def test_severity_classes_have_no_gaps():
    k = [3.4, 3.5, 5.0, 5.01, 5.99, 6.0, 7.5]
    assert severity_class(k).tolist() == [0, 1, 1, 2, 2, 3, 3]
