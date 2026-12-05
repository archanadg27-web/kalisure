"""Tests for the dashboard logic: bundle safety, preset selection, wording. No Streamlit/Plotly needed."""

import json
from pathlib import Path

import numpy as np
import pytest

from kalisure.demo import (ABSTAIN_MESSAGE, DISCLAIMER, DemoSafetyError, badge_for, ecg_view, interval_text,
                           load_bundle, make_bundle_arrays, outcome_text, sample_counts, select_presets,
                           write_bundle)

ROOT = Path(__file__).resolve().parents[1]
SAFE = {"is_synthetic_labels": True, "contains_real_patient_data": False, "fs": 250}


def _arrays(n=6, T=500, q=0.5):
    rng = np.random.default_rng(0)
    sig = rng.normal(size=(n, T))
    attr = np.abs(rng.normal(size=(n, T)))
    tm = np.zeros((n, T), bool)
    tm[:, 100:140] = True
    tm[:, 300:340] = True
    k_true = np.array([4.0, 4.5, 6.4, 6.6, 6.8, 5.0])
    k_pred = np.array([4.1, 4.3, 6.1, 5.0, 7.2, 5.3])
    return make_bundle_arrays(sig, attr, tm, k_true, k_pred, q, np.arange(n))


def test_bundle_roundtrip_and_abstain_flag_matches_rule(tmp_path):
    a = _arrays()
    # k_pred 6.1 +/- 0.5 contains 6.0 -> abstain; 5.0 +/- .5 does not; 7.2 +/- .5 does not
    assert a["abstain"].tolist() == [False, False, True, False, False, False]
    p = tmp_path / "b.npz"
    write_bundle(p, a, SAFE)
    b = load_bundle(p)
    assert b.n == 6 and b.fs == 250 and np.allclose(b.a["lo"], a["lo"])


@pytest.mark.parametrize("meta", [{**SAFE, "contains_real_patient_data": True},
                                  {**SAFE, "is_synthetic_labels": False},
                                  {"fs": 250}])
def test_unsafe_bundles_are_refused(tmp_path, meta):
    p = tmp_path / "b.npz"
    write_bundle(p, _arrays(), meta)
    with pytest.raises(DemoSafetyError):
        load_bundle(p)


def test_inconsistent_or_incomplete_bundle_rejected(tmp_path):
    a = _arrays()
    a_bad = {k: v for k, v in a.items() if k != "attr"}
    p = tmp_path / "b.npz"
    write_bundle(p, a_bad, SAFE)
    with pytest.raises(ValueError):
        load_bundle(p)
    with pytest.raises(ValueError):
        make_bundle_arrays(np.zeros((1, 5)), np.zeros((1, 5)), np.zeros((1, 5), bool), np.array([5.0]),
                           np.array([5.0]), float("inf"), np.arange(1))


def test_preset_rules():
    k_true = np.array([4.0, 4.5, 6.4, 6.6, 6.8, 5.0])
    k_pred = np.array([4.1, 4.3, 6.1, 5.0, 7.2, 5.3])
    q = 0.5
    ab = (k_pred - q <= 6.0) & (6.0 <= k_pred + q)
    pr = select_presets(k_true, k_pred, k_pred - q, k_pred + q, ab)
    assert pr["confident_correct"][0] == 0               # accepted, same class, smallest error (0.1)
    assert pr["abstained"][0] == 2                       # severe and abstained
    assert pr["failure"][0] == 3                         # severe, accepted, predicted 5.0 < 6.0  (missed)
    assert "MISSED" in pr["failure"][1]


def test_preset_fallbacks_when_nothing_fails():
    k_true = np.array([4.0, 4.5, 6.4])
    k_pred = np.array([4.1, 4.4, 6.5])
    lo, hi = k_pred - 0.3, k_pred + 0.3                   # interval for case 2 is 6.2-6.8: accepted, correct
    pr = select_presets(k_true, k_pred, lo, hi, np.zeros(3, bool))
    assert pr["abstained"][0] is None and "never abstained" in pr["abstained"][1]
    assert pr["failure"][0] is not None and "No outright failure" in pr["failure"][1]


def test_failure_prefers_truth_outside_interval_when_no_missed_severe():
    k_true = np.array([4.0, 4.0, 5.2])
    k_pred = np.array([4.1, 4.9, 5.1])
    pr = select_presets(k_true, k_pred, k_pred - 0.3, k_pred + 0.3, np.zeros(3, bool))
    assert pr["failure"][0] == 1 and "OUTSIDE" in pr["failure"][1]


def test_badge_and_texts():
    assert badge_for(7.0, True)[0] == "UNCERTAIN"                       # abstained never shows a severity class
    assert badge_for(7.0, False)[0] == "SEVERE RANGE" and badge_for(4.2, False)[0] == "USUAL RANGE"
    assert badge_for(5.5, False)[0] == "RAISED" and badge_for(3.0, False)[0] == "LOW RANGE"
    assert interval_text(5.04, 6.06) == "5.0 to 6.1 mEq/L"
    assert "Missed" in outcome_text(6.5, 5.0, 4.5, 5.5, False)
    assert "safe outcome" in outcome_text(6.5, 6.0, 5.5, 6.5, True)
    assert "False alarm" in outcome_text(5.0, 6.2, 5.7, 6.7, False)
    assert "outside the estimated range" in outcome_text(8.1, 7.0, 6.6, 7.3, False)
    assert "outside" not in outcome_text(6.9, 7.0, 6.6, 7.3, False)
    assert ABSTAIN_MESSAGE == "Uncertain: order venous blood draw"
    assert "not a diagnosis" in DISCLAIMER.lower()


def test_ecg_view_windows_in_seconds_and_normalised_attribution(tmp_path):
    p = tmp_path / "b.npz"
    write_bundle(p, _arrays(), SAFE)
    b = load_bundle(p)
    v = ecg_view(b, 0)
    assert v["twave_windows_s"] == [(100 / 250, 140 / 250), (300 / 250, 340 / 250)]
    assert v["attr"].max() == pytest.approx(1.0) and len(v["t"]) == len(v["signal"])
    assert sample_counts(b) == {"n": 6, "accepted": 5, "abstained": 1}


def test_app_and_demo_text_contains_no_overclaiming_phrases():
    banned = ["exact potassium", "guarantee", "replaces blood test", "replace blood test", "wearable-ready",
              "wearable ready", "diagnoses", "accurate diagnosis"]
    for rel in ("kalisure/demo.py", "app/streamlit_app.py", "scripts/stage9_build_demo.py"):
        text = (ROOT / rel).read_text(encoding="utf-8").lower()
        for phrase in banned:
            assert phrase not in text, f"{rel} contains '{phrase}'"
