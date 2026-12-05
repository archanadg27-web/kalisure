"""Stage 1 check: build the configured dataset, print linking yield + label summary, load one ECG.

Run from the project root:
    python scripts/stage1_check.py                  # uses data.source from config.yaml
    python scripts/stage1_check.py --source ptbxl   # needs PTB-XL downloaded
    python scripts/stage1_check.py --plot           # also saves an interactive 12-lead HTML (needs plotly)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `kalisure` importable

import numpy as np

from kalisure.data import get_dataset
from kalisure.utils import SEVERITY_LABELS, load_config, results_dir, set_seed, severity_class


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "ptbxl", "mimic"], default=None)
    ap.add_argument("--plot", action="store_true", help="save an example 12-lead plot (needs plotly)")
    args = ap.parse_args()

    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    ds = get_dataset(cfg, args.source)

    print("=" * 78)
    print(ds.banner())
    print("=" * 78)

    md = ds.metadata()
    st = ds.linking_stats
    print(f"\nLinking window: -{st['window_hours_before']} h .. +{st['window_hours_after']} h")
    print(f"ECGs considered : {st['n_ecgs']}")
    print(f"Labs in table   : {st['n_labs_input']}  (implausible dropped: {st['n_labs_implausible_dropped']})")
    print(f"ECGs linked     : {st['n_linked']}  ({100 * st['link_rate']:.1f}% yield)")
    print(f"Median |lab - ECG| time gap: {st['median_abs_delta_hours']:.2f} h")
    print(f"Patients: {md['patient_id'].nunique()}   ECGs per patient (max): {md.groupby('patient_id').size().max()}")

    k = md["potassium"].to_numpy()
    print(f"\nPotassium (mEq/L): mean {k.mean():.2f}, sd {k.std():.2f}, min {k.min():.1f}, max {k.max():.1f}")
    cls = severity_class(k, cfg["labels"]["severity_edges"])
    print("Severity classes:")
    for i, label in enumerate(SEVERITY_LABELS):
        print(f"  {label:<26} n={int((cls == i).sum()):>5}  ({100 * (cls == i).mean():.1f}%)")

    ecg_id = int(md["ecg_id"].iloc[0])
    sig = ds.load_signal(ecg_id)
    print(f"\nExample ECG {ecg_id}: shape {sig.shape} (samples x leads) at {ds.fs} Hz, "
          f"range {sig.min():.2f} to {sig.max():.2f} mV, label K = {md['potassium'].iloc[0]:.1f}")

    out = results_dir(cfg, ds)
    md.head(20).to_csv(out / "stage1_metadata_head.csv", index=False)
    print(f"\nSaved: {out / 'stage1_metadata_head.csv'}")

    if args.plot:
        try:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
        except ImportError:
            print("plotly not installed - skipping --plot")
            return
        t = np.arange(sig.shape[0]) / ds.fs
        fig = make_subplots(rows=12, cols=1, shared_xaxes=True, subplot_titles=ds.lead_names, vertical_spacing=0.01)
        for i in range(12):
            fig.add_trace(go.Scatter(x=t, y=sig[:, i], mode="lines", line=dict(width=1), showlegend=False), row=i + 1, col=1)
        fig.update_layout(height=1200, title=f"{ds.banner()}  (raw, unfiltered)")
        fig.write_html(out / "stage1_example_ecg.html")
        print(f"Saved: {out / 'stage1_example_ecg.html'}")


if __name__ == "__main__":
    main()
