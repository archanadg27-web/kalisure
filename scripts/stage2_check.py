"""Stage 2 check: screen + clean the dataset, then test neurokit2 T-wave detection.

Run from the project root:
    python scripts/stage2_check.py                  # synthetic (default), neurokit2 T-wave detection
    python scripts/stage2_check.py --n-twave 100    # check more ECGs (default 60)
    python scripts/stage2_check.py --no-cache       # recompute instead of using data/processed/
    python scripts/stage2_check.py --source ptbxl   # real waveforms (needs PTB-XL; labels are fake)

What it reports
  1. Screening: pass rate, rejection reasons, and pass rate by severity class (screening must not
     throw away severe cases more often than others - that would bias the study).
  2. T-wave detection (needs neurokit2): per lead (I, II) the share of beats neurokit2 delineated
     (vs rough fallback windows). On SYNTHETIC data we also know the true T-wave, so we report
     the T-peak timing error. On PTB-XL / MIMIC there is no ground truth: judge by the plots.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from kalisure.data import get_dataset
from kalisure.pipeline import build_preprocessed
from kalisure.preprocessing import select_leads
from kalisure.twave import detect_twave_windows
from kalisure.utils import SEVERITY_LABELS, load_config, results_dir, set_seed, severity_class


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "ptbxl"], default=None)
    ap.add_argument("--n-twave", type=int, default=60, help="how many ECGs to run T-wave detection on")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    ds = get_dataset(cfg, args.source)
    out = results_dir(cfg, ds)

    print("=" * 78, f"\n{ds.banner()}\n", "=" * 78, sep="")

    # ---------------------------------------------------------------- 1. screening + cleaning
    pre = build_preprocessed(ds, cfg, use_cache=not args.no_cache)
    q = pre.quality
    md = ds.metadata().set_index("ecg_id")
    q["potassium"] = md.loc[q["ecg_id"], "potassium"].to_numpy()
    q["severity"] = severity_class(q["potassium"], cfg["labels"]["severity_edges"])

    print(f"\nScreened {len(q)} ECGs -> {int(q['passed'].sum())} passed ({100 * q['passed'].mean():.1f}%)")
    print(f"Cleaned array: {pre.X.shape} (ECGs, samples, leads) at {pre.fs} Hz, dtype {pre.X.dtype}")
    if (~q["passed"]).any():
        reasons = q.loc[~q["passed"], "reasons"].str.split(";").explode().value_counts()
        print("Rejection reasons:\n" + reasons.to_string())

    print("\nPass rate by severity class (should be similar; a big gap = selection bias):")
    rows = []
    for i, label in enumerate(SEVERITY_LABELS):
        sub = q[q["severity"] == i]
        rate = sub["passed"].mean() if len(sub) else float("nan")
        rows.append({"severity": label, "n_ecgs": len(sub), "pass_rate": round(rate, 3)})
        print(f"  {label:<26} n={len(sub):>5}  pass {100 * rate:5.1f}%")
    pd.DataFrame(rows).to_csv(out / "stage2_pass_rate_by_severity.csv", index=False)
    q.to_csv(out / "stage2_quality_table.csv", index=False)

    # ---------------------------------------------------------------- 2. T-wave detection
    try:
        import neurokit2  # noqa: F401
    except ImportError:
        print("\nneurokit2 is not installed -> skipping T-wave detection. Run: pip install neurokit2")
        return

    n = min(args.n_twave, len(pre.X))
    rng = np.random.default_rng(cfg["project"]["seed"])
    pick = np.sort(rng.choice(len(pre.X), size=n, replace=False))
    print(f"\nT-wave detection with neurokit2 ({cfg['twave']['method']}) on {n} random ECGs, "
          f"per lead (a Lead I model must only see Lead I):")

    summary, examples = [], {}
    for lead in ("I", "II"):
        beats = fallback = errs_ms = 0
        errs, notes, dur = [], set(), []
        for j in pick:
            ecg_id = int(pre.meta["ecg_id"].iloc[j])
            sig = select_leads(pre.X[j], lead)[:, 0].astype(np.float64)
            res = detect_twave_windows(sig, pre.fs, cfg["twave"])
            beats += res.n_beats
            fallback += int(res.from_fallback.sum())
            if res.note:
                notes.add(res.note[:90])
            dur += list((res.t_offsets - res.t_onsets)[~res.from_fallback] / pre.fs * 1000)
            if ds.is_synthetic_signals:                      # ground truth exists only here
                truth = ds.fiducials(ecg_id)
                tp = np.round(truth["t_peaks"] * pre.fs / ds.fs).astype(int)
                tr = np.round(truth["r_peaks"] * pre.fs / ds.fs).astype(int)
                for r, p, fb in zip(res.r_peaks, res.t_peaks, res.from_fallback):
                    if not fb:
                        k = int(np.abs(tr - r).argmin())
                        errs.append((p - tp[k]) / pre.fs * 1000)
            if lead not in examples:
                examples[lead] = (ecg_id, sig, res)
        row = {"lead": lead, "ecgs": n, "beats": beats,
               "delineated_pct": round(100 * (1 - fallback / max(beats, 1)), 1),
               "fallback_pct": round(100 * fallback / max(beats, 1), 1),
               "median_T_duration_ms": round(float(np.median(dur)), 0) if dur else np.nan}
        if errs:
            row["median_abs_Tpeak_err_ms"] = round(float(np.median(np.abs(errs))), 1)
            row["Tpeak_bias_ms"] = round(float(np.median(errs)), 1)
        summary.append(row)
        print(f"  Lead {lead:<2}: {beats} beats, delineated {row['delineated_pct']}%, fallback {row['fallback_pct']}%"
              + (f", median |T-peak error| {row['median_abs_Tpeak_err_ms']} ms (bias {row['Tpeak_bias_ms']} ms)"
                 if errs else ""))
        for note in notes:
            print(f"     note: {note}")
    pd.DataFrame(summary).to_csv(out / "stage2_twave_summary.csv", index=False)
    print("\nHow to read this: a LOW fallback % means neurokit2 found plausible T-waves on its own. "
          "A HIGH fallback % means the T-wave results of later stages (RQ3) would rest mostly on rough "
          "windows - fix this before trusting them.")

    # ---------------------------------------------------------------- 3. picture
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print("plotly not installed - skipping the plot")
        return
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=[f"Lead {l} (ECG {examples[l][0]})" for l in examples])
    for r, (lead, (ecg_id, sig, res)) in enumerate(examples.items(), 1):
        t = np.arange(len(sig)) / pre.fs
        fig.add_trace(go.Scatter(x=t, y=sig, mode="lines", line=dict(width=1), showlegend=False), row=r, col=1)
        for on, off, fb in zip(res.t_onsets, res.t_offsets, res.from_fallback):
            fig.add_vrect(x0=on / pre.fs, x1=off / pre.fs, row=r, col=1, line_width=0,
                          fillcolor="orange" if fb else "green", opacity=0.25)
        fig.add_trace(go.Scatter(x=res.r_peaks / pre.fs, y=sig[res.r_peaks], mode="markers",
                                 marker=dict(size=6), showlegend=False), row=r, col=1)
    fig.update_layout(height=600, title=f"T-wave windows: green = neurokit2, orange = fallback. {ds.banner()}")
    fig.update_xaxes(title_text="seconds", row=2, col=1)
    fig.update_yaxes(title_text="mV")
    fig.write_html(out / "stage2_twave_example.html")
    print(f"\nSaved tables and plot to {out}")


if __name__ == "__main__":
    main()
