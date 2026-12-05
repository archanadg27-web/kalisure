"""SYNTHETIC data. Everything here is simulated and exists ONLY to test the pipeline.

Nothing produced from this module may be presented as a real finding.

Two parts:
  1. simulate_potassium / simulate_lab_table - fake potassium values + a fake lab table.
     (Also used to give PTB-XL a fake label; there the label is independent of the ECG, so no
     model can learn it - it only exercises the plumbing.)
  2. SyntheticECGDataset - cartoon 12-lead ECGs whose T-wave shape depends on potassium, so that
     the full pipeline (and the explainability checks in Stage 7) have something to find.
     The coupling is made up by us. It is NOT real physiology evidence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import LEAD_NAMES, ECGDataset
from .linking import link_ecg_to_potassium


# ------------------------------------------------------------------------------------------
# 1. Fake potassium values and a fake lab table
# ------------------------------------------------------------------------------------------
def simulate_potassium(ecgs: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Simulated 'true' potassium per ECG row (mEq/L), CKD-flavoured, ~5% hyperkalemic excursions.

    Each patient has a baseline; each ECG varies around it (so the same patient's ECGs are
    correlated - which is exactly why Stage 3 needs patient-level splits).
    """
    uniq, inverse = np.unique(ecgs["patient_id"].to_numpy(), return_inverse=True)
    baseline = rng.normal(4.7, 0.6, size=len(uniq))[inverse]
    k = baseline + rng.normal(0.0, 0.6, size=len(ecgs))
    excursion = rng.random(len(ecgs)) < 0.05
    k[excursion] += rng.uniform(1.0, 2.5, size=int(excursion.sum()))
    return np.clip(k, 2.5, 8.0)


def simulate_lab_table(
    ecgs: pd.DataFrame,
    k_true: np.ndarray,
    rng: np.random.Generator,
    lab_offset_hours_max: float = 3.0,
    lab_noise_sd: float = 0.1,
    frac_no_lab: float = 0.15,
) -> pd.DataFrame:
    """Fake lab table: one lab per ECG (except `frac_no_lab`), drawn at a random time offset.

    Offsets up to +/- lab_offset_hours_max mean some labs fall outside the linking window,
    so the linking step genuinely has to drop some ECGs (like real data would).
    Lab values are rounded to 1 decimal, as real potassium results are reported.
    """
    n = len(ecgs)
    has_lab = rng.random(n) >= frac_no_lab
    offset_h = rng.uniform(-lab_offset_hours_max, lab_offset_hours_max, size=n)
    lab_k = np.round(k_true + rng.normal(0.0, lab_noise_sd, size=n), 1)
    labs = pd.DataFrame(
        {
            "patient_id": ecgs["patient_id"].to_numpy(),
            "lab_time": pd.to_datetime(ecgs["ecg_time"]).to_numpy() + pd.to_timedelta(offset_h, unit="h").to_numpy(),
            "potassium": lab_k,
        }
    )
    return labs[has_lab].reset_index(drop=True)


# ------------------------------------------------------------------------------------------
# 2. Cartoon ECG generator
# ------------------------------------------------------------------------------------------
# Per-lead multipliers for the waves (P, R, S, T). A crude cartoon of 12-lead geometry,
# not real physiology: Lead II is the "reference" lead (all 1.0), aVR is inverted, V1 is rS, etc.
_LEAD_SCALES = {
    "I":   (0.7, 0.8, 0.1, 0.7),
    "II":  (1.0, 1.0, 0.1, 1.0),
    "III": (0.4, 0.3, 0.1, 0.4),
    "aVR": (-0.8, -0.6, -0.1, -0.8),
    "aVL": (0.3, 0.35, 0.1, 0.3),
    "aVF": (0.8, 0.8, 0.1, 0.8),
    "V1":  (0.3, 0.25, 1.5, 0.4),
    "V2":  (0.3, 0.5, 1.6, 0.9),
    "V3":  (0.3, 0.8, 1.0, 1.0),
    "V4":  (0.3, 1.1, 0.5, 0.9),
    "V5":  (0.4, 1.1, 0.2, 0.8),
    "V6":  (0.4, 0.9, 0.1, 0.7),
}


def _add_gauss(sig: np.ndarray, fs: float, center_s: float, amp: float, sigma_s: float) -> None:
    """Add a Gaussian bump to `sig` in place (local window only, for speed)."""
    lo = max(int((center_s - 5 * sigma_s) * fs), 0)
    hi = min(int((center_s + 5 * sigma_s) * fs) + 1, len(sig))
    if hi <= lo:
        return
    t = np.arange(lo, hi) / fs
    sig[lo:hi] += amp * np.exp(-0.5 * ((t - center_s) / sigma_s) ** 2)


def synthesize_ecg(k: float, fs: int, duration_s: float, rng: np.random.Generator,
                   noise_level: float = 1.0):
    """Generate one 12-lead cartoon ECG whose T-wave depends on potassium k (mEq/L).

    Made-up coupling (higher K -> taller, narrower 'tented' T-wave, slightly wider QRS;
    lower K -> flatter T-wave plus a small U-wave) with a random per-ECG gain, so the
    relationship is noisy and no model can reach a perfect score.

    Returns (signal float32 (n, 12) in mV, fiducials dict with R peaks and T-wave windows in samples).
    """
    n = int(fs * duration_s)
    comp = np.zeros((5, n))  # unit-amplitude components: P, R, S, T, U
    hr = rng.uniform(55, 95)
    rr0 = 60.0 / hr

    t_gain = rng.lognormal(mean=0.0, sigma=0.25)               # per-ECG variability
    t_amp = max(0.30 + 0.14 * (k - 4.5), 0.03) * t_gain        # T amplitude (mV) in Lead II
    t_sigma = 0.045 - 0.006 * np.clip(k - 4.5, -1.5, 3.0)      # narrower at high K
    qrs_sigma = 0.011 + 0.003 * max(0.0, k - 5.5)              # wider QRS at high K
    u_amp = 0.10 * max(0.0, 3.5 - k)                           # U-wave only when K is low

    r_peaks, t_windows, t_peaks = [], [], []
    r = 0.4
    while r < duration_s - 0.5:
        rr = rr0 * (1 + rng.normal(0, 0.03))
        tc = r + 0.24 * np.sqrt(rr / 0.8)                      # T-wave centre after the R peak
        _add_gauss(comp[0], fs, r - 0.17, 0.12, 0.022)         # P
        _add_gauss(comp[1], fs, r, 1.00, qrs_sigma)            # R
        _add_gauss(comp[2], fs, r + 0.025, -0.25, 0.012)       # S
        _add_gauss(comp[3], fs, tc, t_amp, t_sigma)            # T
        if u_amp > 0:
            _add_gauss(comp[4], fs, tc + 0.15, u_amp, 0.04)    # U
        r_peaks.append(int(r * fs))
        t_peaks.append(int(tc * fs))
        t_windows.append((max(int((tc - 2.5 * t_sigma) * fs), 0), min(int((tc + 2.5 * t_sigma) * fs), n - 1)))
        r += rr

    # combine components into 12 leads (U-wave follows the T-wave scale of each lead)
    scales = np.array([_LEAD_SCALES[l] for l in LEAD_NAMES])           # (12, 4)
    weights = np.column_stack([scales[:, 0], scales[:, 1], scales[:, 2], scales[:, 3], scales[:, 3]])
    sig = weights @ comp                                               # (12, n)

    # noise: baseline wander + 50 Hz powerline + white noise
    t = np.arange(n) / fs
    for ch in range(12):
        wander = rng.uniform(0.02, 0.15) * np.sin(2 * np.pi * rng.uniform(0.15, 0.4) * t + rng.uniform(0, 2 * np.pi))
        power = 0.01 * np.sin(2 * np.pi * 50 * t + rng.uniform(0, 2 * np.pi))
        sig[ch] += noise_level * (wander + power + rng.normal(0, 0.01, n))

    fid = {"r_peaks": np.array(r_peaks), "t_peaks": np.array(t_peaks), "t_windows": np.array(t_windows)}
    return sig.T.astype(np.float32), fid


class SyntheticECGDataset(ECGDataset):
    """Fully simulated ECGs + simulated potassium. Safe for the public demo."""

    name = "synthetic"
    is_synthetic_signals = True
    is_synthetic_labels = True
    contains_real_patient_data = False

    def __init__(self, seed: int = 42, n_patients: int = 300, ecgs_per_patient=(1, 4), fs: int = 500,
                 duration_s: float = 10.0, noise_level: float = 1.0, lab_noise_sd: float = 0.1,
                 frac_no_lab: float = 0.15, lab_offset_hours_max: float = 3.0, link_cfg: dict | None = None):
        super().__init__()
        self.seed, self.fs, self.duration_s, self.noise_level = seed, fs, duration_s, noise_level
        self._params = dict(n_patients=n_patients, ecgs_per_patient=tuple(ecgs_per_patient),
                            lab_noise_sd=lab_noise_sd, frac_no_lab=frac_no_lab,
                            lab_offset_hours_max=lab_offset_hours_max)
        self._link_cfg = link_cfg or {}
        self._k_true: dict[int, float] = {}   # hidden generator truth (NOT exposed in metadata)

    def signature(self) -> dict:
        return {"name": self.name, "seed": self.seed, "fs": self.fs, "duration_s": self.duration_s,
                "noise_level": self.noise_level, "link": self._link_cfg, **self._params}

    def _build_metadata(self) -> pd.DataFrame:
        p, rng = self._params, np.random.default_rng(self.seed)
        lo, hi = p["ecgs_per_patient"]
        counts = rng.integers(lo, hi + 1, size=p["n_patients"])
        patient_id = np.repeat(np.arange(1000, 1000 + p["n_patients"]), counts)

        # timestamps: each patient starts on a random day; later ECGs are days apart
        start = pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 1000, p["n_patients"]), unit="D")
        parts = []
        for s, c in zip(start, counts):
            gaps = np.cumsum(rng.integers(1, 200, size=c)) - 1     # days since the patient's first ECG
            hours = rng.integers(0, 24, size=c)
            minutes = rng.integers(0, 60, size=c)
            # explicit timedelta units (D/h/m) avoid NumPy's "generic unit" deprecation warning
            offset = (gaps.astype("timedelta64[D]") + hours.astype("timedelta64[h]")
                      + minutes.astype("timedelta64[m]"))
            parts.append(s.to_datetime64() + offset)
        ecgs = pd.DataFrame({"ecg_id": np.arange(1, len(patient_id) + 1), "patient_id": patient_id,
                             "ecg_time": pd.to_datetime(np.concatenate(parts))})

        k_true = simulate_potassium(ecgs, rng)
        self._k_true = dict(zip(ecgs["ecg_id"].tolist(), k_true.tolist()))
        labs = simulate_lab_table(ecgs, k_true, rng, p["lab_offset_hours_max"], p["lab_noise_sd"], p["frac_no_lab"])

        linked, self.linking_stats = link_ecg_to_potassium(ecgs, labs, **self._link_cfg)
        return linked

    def _generate(self, ecg_id: int):
        self.metadata()  # make sure _k_true is filled
        rng = np.random.default_rng([self.seed, int(ecg_id)])  # per-ECG seed -> same signal every time
        return synthesize_ecg(self._k_true[int(ecg_id)], int(self.fs), self.duration_s, rng, self.noise_level)

    def load_signal(self, ecg_id: int) -> np.ndarray:
        return self._generate(ecg_id)[0]

    def fiducials(self, ecg_id: int) -> dict:
        """Ground-truth R peaks and T-wave windows (samples). Only synthetic data has this -
        used in Stage 2 to check neurokit2 and in Stage 7 as a sanity check for attributions."""
        return self._generate(ecg_id)[1]
