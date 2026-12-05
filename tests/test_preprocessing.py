"""Tests for filtering, resampling, lead selection and record preprocessing."""

import numpy as np
import pytest

from kalisure.preprocessing import (LEAD_CONFIGS, bandpass, fix_length, preprocess_record, resample,
                                    select_leads)
from kalisure.utils import load_config

PCFG = load_config()["preprocessing"]


def _tone(freq, fs=500, dur=10, amp=1.0):
    t = np.arange(int(fs * dur)) / fs
    return amp * np.sin(2 * np.pi * freq * t)


def _rms(x, trim=500):  # ignore the edges, where any filter has transients
    return np.sqrt(np.mean(x[trim:-trim] ** 2))


def test_bandpass_removes_baseline_and_mains_keeps_ecg_band():
    fs = 500
    low, mid = _tone(0.1), _tone(5)
    assert _rms(bandpass(low, fs)) < 0.05 * _rms(low)           # baseline wander removed
    assert _rms(bandpass(mid, fs)) == pytest.approx(_rms(mid), rel=0.03)   # 5 Hz (T-wave range) untouched
    # Mains: a 40 Hz low-pass REDUCES but does not erase mains (measured: ~87% cut at 50 Hz,
    # ~93% at 60 Hz). Heavy mains noise is caught by the quality screen instead.
    assert _rms(bandpass(_tone(50), fs)) < 0.2 * _rms(_tone(50))
    assert _rms(bandpass(_tone(60), fs)) < 0.12 * _rms(_tone(60))


def test_bandpass_is_zero_phase_peak_does_not_move():
    fs = 500
    t = np.arange(5000) / fs
    pulse = np.exp(-0.5 * ((t - 5.0) / 0.04) ** 2)              # T-wave-like bump centred at 5.0 s
    out = bandpass(pulse, fs)
    assert abs(int(np.argmax(out)) - int(np.argmax(pulse))) <= 1


def test_bandpass_rejects_cutoff_above_nyquist():
    with pytest.raises(ValueError):
        bandpass(np.zeros(1000), fs=60, low_hz=0.5, high_hz=40.0)


@pytest.mark.parametrize("fs_in, expected_len", [(500, 2500), (100, 2500), (250, 2500)])
def test_resample_length_and_tone_frequency(fs_in, expected_len):
    x = _tone(5, fs=fs_in)
    y = resample(x, fs_in, 250)
    assert len(y) == expected_len
    spectrum = np.abs(np.fft.rfft(y))
    assert np.fft.rfftfreq(len(y), 1 / 250)[np.argmax(spectrum)] == pytest.approx(5, abs=0.2)


def test_resample_requires_whole_rates():
    with pytest.raises(ValueError):
        resample(np.zeros(100), 100.5, 250)


def test_fix_length_crops_and_pads():
    x = np.ones((10, 2))
    assert fix_length(x, 6).shape == (6, 2)
    padded = fix_length(x, 14)
    assert padded.shape == (14, 2) and padded[10:].sum() == 0


def test_select_leads_shapes_and_order():
    x = np.arange(12)[None, None, :] * np.ones((3, 5, 12))      # value == lead index
    assert select_leads(x, "12lead").shape == (3, 5, 12)
    assert (select_leads(x, "I") == 0).all() and select_leads(x, "I").shape == (3, 5, 1)
    assert (select_leads(x, "II") == 1).all()
    assert list(LEAD_CONFIGS) == ["12lead", "I", "II"]
    with pytest.raises(ValueError):
        select_leads(x, "V9")


def test_preprocess_record_shape_dtype_and_nan_handling():
    rng = np.random.default_rng(0)
    raw = rng.normal(0, 0.1, size=(5000, 12))
    raw[100, 3] = np.nan                                         # one broken lead
    clean, nonfinite = preprocess_record(raw, 500, PCFG)
    assert clean.shape == (2500, 12) and clean.dtype == np.float32
    assert np.isfinite(clean).all()
    assert nonfinite.tolist() == [i == 3 for i in range(12)]


def test_preprocess_record_works_from_100hz():
    clean, _ = preprocess_record(np.random.default_rng(1).normal(0, 0.1, (1000, 12)), 100, PCFG)
    assert clean.shape == (2500, 12)
