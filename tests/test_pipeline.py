"""Tests for the preprocessing pipeline and its cache."""

import copy

import numpy as np

from kalisure.data import SyntheticECGDataset
from kalisure.pipeline import build_preprocessed
from kalisure.utils import load_config

CFG = load_config()
LINK = {"window_hours_before": 2, "window_hours_after": 2}


def _ds():
    return SyntheticECGDataset(seed=5, n_patients=30, link_cfg=LINK)


def test_pipeline_output_shapes_and_alignment(tmp_path):
    ds = _ds()
    pre = build_preprocessed(ds, CFG, ids=ds.metadata()["ecg_id"].iloc[:12].tolist(),
                             cache_dir=tmp_path, verbose=False)
    assert pre.X.shape == (len(pre.meta), 2500, 12) and pre.fs == 250
    assert len(pre.quality) == 12                                  # every screened ECG is reported
    assert pre.meta["ecg_id"].tolist() == [i for i in pre.quality.loc[pre.quality["passed"], "ecg_id"]]


def test_cache_is_reused_and_invalidated_by_settings(tmp_path):
    ds = _ds()
    ids = ds.metadata()["ecg_id"].iloc[:6].tolist()
    a = build_preprocessed(ds, CFG, ids=ids, cache_dir=tmp_path, verbose=False)
    assert len(list(tmp_path.glob("*.npz"))) == 1
    b = build_preprocessed(ds, CFG, ids=ids, cache_dir=tmp_path, verbose=False)   # loads cache
    assert np.array_equal(a.X, b.X) and len(list(tmp_path.glob("*.npz"))) == 1

    cfg2 = copy.deepcopy(CFG)
    cfg2["preprocessing"]["bandpass"]["low_hz"] = 0.67                            # changed setting
    build_preprocessed(ds, cfg2, ids=ids, cache_dir=tmp_path, verbose=False)
    assert len(list(tmp_path.glob("*.npz"))) == 2                                 # new file, not stale reuse


def test_rejected_ecgs_are_dropped_from_X_but_kept_in_quality_table(tmp_path):
    ds = _ds()
    ids = ds.metadata()["ecg_id"].iloc[:5].tolist()
    orig = ds.load_signal
    ds.load_signal = lambda i: np.zeros_like(orig(i)) if int(i) == ids[0] else orig(i)   # one dead recording
    pre = build_preprocessed(ds, CFG, ids=ids, cache_dir=tmp_path, verbose=False)
    assert ids[0] not in pre.meta["ecg_id"].tolist() and len(pre.X) == 4
    row = pre.quality[pre.quality["ecg_id"] == ids[0]].iloc[0]
    assert not row["passed"] and "required_lead_bad" in row["reasons"]
