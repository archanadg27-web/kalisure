"""Stage 2b: signal-quality screening.

A record is screened ONCE, on the whole 12-lead ECG, so the exact same ECGs are used for the
12-lead, Lead I and Lead II models (otherwise RQ1 would compare different patients).

Per-lead problems we look for:
  flat          lead is (nearly) a straight line, or contained NaN/inf
  extreme       huge swings (> max_abs_mv), usually electrode problems
  noisy         too much >40 Hz energy relative to the signal's own size (muscle / mains noise)
  poor_template heartbeats in this lead don't resemble each other (artefact, or a lead-off wobble)
Record-level problems: too few beats, heart rate outside range, a required lead is bad,
or too many leads are bad.

IMPORTANT: all thresholds in config.yaml are placeholders tuned on synthetic ECGs.
Look at what gets rejected on real data before trusting them.

The R-peak finder here is a small Pan-Tompkins-style detector written with SciPy, so quality
screening does not depend on neurokit2. (Stage 2c uses neurokit2 for the T-wave itself.)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from .data.base import LEAD_NAMES
from .preprocessing import bandpass, highpass


def simple_r_peaks(x: np.ndarray, fs: float, refine_s: float = 0.06) -> np.ndarray:
    """Find R-peak sample positions in a 1-D ECG. Returns an int array (possibly empty).

    Steps: band-pass 10-25 Hz (keeps QRS energy, drops P/T/baseline) -> square -> smooth ->
    pick peaks above 30% of the 99th percentile with a 250 ms refractory period -> move each peak
    to the largest deflection nearby.

    Why 10-25 Hz and not the textbook 5-15 Hz: the tall, narrow ("tented") T-waves of high
    potassium carry a lot of energy at 5-10 Hz, and with 5-15 Hz they were counted as extra heartbeats
    in every high-K synthetic ECG we checked. That would wrongly reject exactly the severe cases.
    Tuned on SYNTHETIC ECGs only - re-check on real data (PTB-XL) before trusting it.
    """
    x = np.asarray(x, dtype=float)
    if x.size < int(2 * fs) or fs <= 52 or not np.isfinite(x).all():
        return np.array([], dtype=int)
    y = sosfiltfilt(butter(2, [10, 25], btype="band", fs=fs, output="sos"), x)
    w = max(int(0.12 * fs), 1)
    env = np.convolve(y ** 2, np.ones(w) / w, mode="same")
    p99 = np.percentile(env, 99)
    if p99 < 1e-12:
        return np.array([], dtype=int)
    coarse, _ = find_peaks(env, height=0.3 * p99, distance=max(int(0.25 * fs), 1))

    half = int(refine_s * fs)
    refined = []
    for p in coarse:
        lo, hi = max(p - half, 0), min(p + half + 1, len(y))
        refined.append(lo + int(np.argmax(np.abs(y[lo:hi]))))
    refined = np.unique(refined)
    # drop near-duplicates (< 200 ms apart), keeping the stronger deflection
    keep = []
    for p in refined:
        if keep and (p - keep[-1]) < 0.2 * fs:
            if abs(y[p]) > abs(y[keep[-1]]):
                keep[-1] = p
        else:
            keep.append(p)
    return np.array(keep, dtype=int)


def _beat_template_corr(filt: np.ndarray, r_peaks: np.ndarray, fs: float,
                        pre_s: float = 0.2, post_s: float = 0.4) -> np.ndarray:
    """Per-lead median correlation between each beat and the lead's median beat. NaN if < 3 beats."""
    n, n_leads = filt.shape
    pre, post = int(pre_s * fs), int(post_s * fs)
    ok = [r for r in r_peaks if r - pre >= 0 and r + post < n]
    out = np.full(n_leads, np.nan)
    if len(ok) < 3:
        return out
    for ch in range(n_leads):
        beats = np.stack([filt[r - pre: r + post, ch] for r in ok])        # (beats, samples)
        template = np.median(beats, axis=0)
        t = template - template.mean()
        tn = np.linalg.norm(t)
        if tn < 1e-9:
            continue  # flat template -> stays NaN -> flagged
        b = beats - beats.mean(axis=1, keepdims=True)
        bn = np.linalg.norm(b, axis=1)
        good = bn > 1e-9
        if good.sum() < 3:
            continue
        out[ch] = np.median((b[good] @ t) / (bn[good] * tn))
    return out


@dataclass
class QualityReport:
    passed: bool
    reasons: list[str]
    n_beats: int
    hr_bpm: float
    bad_lead_fraction: float
    lead_bad: np.ndarray                      # (12,) bool, any problem
    flags: dict[str, np.ndarray] = field(default_factory=dict)   # flat/extreme/noisy/poor_template
    ptp_mv: np.ndarray = None
    noise_ratio: np.ndarray = None
    template_corr: np.ndarray = None
    lead_names: list[str] = field(default_factory=lambda: list(LEAD_NAMES))

    def to_row(self, ecg_id: int) -> dict:
        """One flat row for the quality table (saved to CSV)."""
        return {
            "ecg_id": int(ecg_id),
            "passed": bool(self.passed),
            "reasons": ";".join(self.reasons),
            "n_beats": self.n_beats,
            "hr_bpm": round(float(self.hr_bpm), 1) if np.isfinite(self.hr_bpm) else np.nan,
            "n_bad_leads": int(self.lead_bad.sum()),
            "bad_lead_fraction": round(float(self.bad_lead_fraction), 3),
            "bad_leads": ",".join(l for l, b in zip(self.lead_names, self.lead_bad) if b),
            "median_noise_ratio": round(float(np.nanmedian(self.noise_ratio)), 4),
            "median_template_corr": round(float(np.nanmedian(self.template_corr)), 3)
            if np.isfinite(self.template_corr).any() else np.nan,
        }


def assess_record(raw: np.ndarray, fs: float, qcfg: dict, pcfg: dict) -> QualityReport:
    """Screen one raw ECG (n, 12) in mV sampled at `fs` Hz."""
    raw = np.asarray(raw, dtype=np.float64)
    n, n_leads = raw.shape
    nonfinite = ~np.isfinite(raw).all(axis=0)
    x = np.where(np.isfinite(raw), raw, 0.0)

    bp = pcfg["bandpass"]
    filt = bandpass(x, fs, bp["low_hz"], bp["high_hz"], bp["order"])

    # ---- per-lead measurements -------------------------------------------------------------
    ptp = np.percentile(filt, 99, axis=0) - np.percentile(filt, 1, axis=0)   # robust signal range
    flat = (ptp < qcfg["flatline_ptp_mv"]) | nonfinite
    extreme = np.abs(x - np.median(x, axis=0)).max(axis=0) > qcfg["max_abs_mv"]

    if fs > 2 * 40.0 + 1:   # need Nyquist above 40 Hz to measure the >40 Hz noise
        hf = highpass(x, fs, 40.0)
        noise_ratio = np.sqrt(np.mean(hf ** 2, axis=0)) / np.maximum(ptp, 1e-6)
    else:
        noise_ratio = np.zeros(n_leads)
    noisy = noise_ratio > qcfg["noise_ratio_max"]

    # ---- heartbeats (from the configured R-peak lead) ---------------------------------------
    r_idx = LEAD_NAMES.index(pcfg["r_peak_lead"])
    r_peaks = simple_r_peaks(filt[:, r_idx], fs)
    n_beats = len(r_peaks)
    hr = 60.0 * fs / np.median(np.diff(r_peaks)) if n_beats >= 2 else float("nan")

    corr = _beat_template_corr(filt, r_peaks, fs)
    poor_template = ~(corr >= qcfg["template_corr_min"])    # NaN counts as poor

    lead_bad = flat | extreme | noisy | poor_template
    bad_frac = float(lead_bad.mean())

    # ---- record-level decision ---------------------------------------------------------------
    reasons = []
    if n_beats < qcfg["min_beats"]:
        reasons.append("too_few_beats")
    lo, hi = qcfg["hr_range_bpm"]
    if n_beats >= 2 and not (lo <= hr <= hi):
        reasons.append("hr_out_of_range")
    for lead in qcfg["required_leads"]:
        if lead_bad[LEAD_NAMES.index(lead)]:
            reasons.append(f"required_lead_bad:{lead}")
    if bad_frac > qcfg["max_bad_lead_fraction"]:
        reasons.append("too_many_bad_leads")

    return QualityReport(
        passed=not reasons, reasons=reasons, n_beats=n_beats, hr_bpm=hr, bad_lead_fraction=bad_frac,
        lead_bad=lead_bad,
        flags={"flat": flat, "extreme": extreme, "noisy": noisy, "poor_template": poor_template},
        ptp_mv=ptp, noise_ratio=noise_ratio, template_corr=corr,
    )
