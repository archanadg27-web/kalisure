"""Unit tests for ECG <-> potassium linking."""

import pandas as pd
import pytest

from kalisure.data.linking import link_ecg_to_potassium


def _ecgs(rows):
    return pd.DataFrame(rows, columns=["ecg_id", "patient_id", "ecg_time"])


def _labs(rows):
    return pd.DataFrame(rows, columns=["patient_id", "lab_time", "potassium"])


T0 = "2024-01-01 12:00"


def test_picks_nearest_lab():
    ecgs = _ecgs([(1, 7, T0)])
    labs = _labs([(7, "2024-01-01 10:30", 4.0),    # -1.5 h
                  (7, "2024-01-01 12:20", 5.5),    # +0.33 h  <- nearest
                  (7, "2024-01-01 13:50", 6.1)])   # +1.83 h
    linked, _ = link_ecg_to_potassium(ecgs, labs, 2, 2)
    assert len(linked) == 1
    assert linked.loc[0, "potassium"] == 5.5
    assert linked.loc[0, "lab_delta_hours"] == pytest.approx(1 / 3)


def test_lab_outside_window_is_not_linked():
    ecgs = _ecgs([(1, 7, T0)])
    labs = _labs([(7, "2024-01-01 15:30", 4.0)])   # +3.5 h
    linked, stats = link_ecg_to_potassium(ecgs, labs, 2, 2)
    assert linked.empty and stats["n_unlinked"] == 1


def test_never_uses_another_patients_lab():
    ecgs = _ecgs([(1, 7, T0)])
    labs = _labs([(8, T0, 4.0)])                   # same time, different patient
    linked, _ = link_ecg_to_potassium(ecgs, labs, 2, 2)
    assert linked.empty


def test_asymmetric_window():
    ecgs = _ecgs([(1, 7, T0)])
    lab_before = _labs([(7, "2024-01-01 11:00", 4.0)])   # 1 h before
    assert link_ecg_to_potassium(ecgs, lab_before, 0.5, 2)[0].empty   # before-window too small
    assert len(link_ecg_to_potassium(ecgs, lab_before, 1.0, 0)[0]) == 1  # boundary is inclusive


def test_tie_goes_to_earlier_lab():
    ecgs = _ecgs([(1, 7, T0)])
    labs = _labs([(7, "2024-01-01 13:00", 6.0), (7, "2024-01-01 11:00", 4.0)])  # both 1 h away
    linked, _ = link_ecg_to_potassium(ecgs, labs, 2, 2)
    assert linked.loc[0, "potassium"] == 4.0


def test_implausible_lab_is_ignored_and_next_nearest_used():
    ecgs = _ecgs([(1, 7, T0)])
    labs = _labs([(7, "2024-01-01 12:05", 55.0),   # nearest but impossible (typo)
                  (7, "2024-01-01 13:00", 5.0)])
    linked, stats = link_ecg_to_potassium(ecgs, labs, 2, 2, valid_range=(1.5, 10.0))
    assert linked.loc[0, "potassium"] == 5.0
    assert stats["n_labs_implausible_dropped"] == 1


def test_multiple_ecgs_each_get_own_lab():
    ecgs = _ecgs([(1, 7, "2024-01-01 12:00"), (2, 7, "2024-01-05 12:00")])
    labs = _labs([(7, "2024-01-01 12:10", 4.1), (7, "2024-01-05 11:50", 6.2)])
    linked, _ = link_ecg_to_potassium(ecgs, labs, 2, 2)
    assert dict(zip(linked["ecg_id"], linked["potassium"])) == {1: 4.1, 2: 6.2}


def test_missing_columns_raise():
    with pytest.raises(ValueError):
        link_ecg_to_potassium(pd.DataFrame({"ecg_id": [1]}), _labs([]))


def test_duplicate_ecg_id_raises():
    with pytest.raises(ValueError):
        link_ecg_to_potassium(_ecgs([(1, 7, T0), (1, 8, T0)]), _labs([]))
