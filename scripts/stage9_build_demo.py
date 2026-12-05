"""Stage 9 (step 1): build the demo bundle the dashboard reads. Needs PyTorch (it re-predicts the calibration set).

Run from the project root, AFTER stage5_check.py (checkpoints) and stage7_check.py (attributions):
    python scripts/stage9_build_demo.py --lead II
    python scripts/stage9_build_demo.py --lead I

What it does: loads the Stage 7 attribution file for the lead, recomputes the split-conformal quantile from the
CALIBRATION split with the Stage 5 model, attaches an interval and an abstain flag to each explained TEST ECG, and
writes demo/kalisure_demo_<lead>.npz. It refuses to run on a dataset that holds real patient data.
The bundle contains simulated ECGs and simulated potassium only (when built from the synthetic dataset).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from kalisure.conformal import SplitConformal
from kalisure.data import get_dataset
from kalisure.data.base import LEAD_NAMES
from kalisure.demo import make_bundle_arrays, select_presets, write_bundle
from kalisure.pipeline import build_preprocessed
from kalisure.splits import attach_splits, check_no_patient_leakage, split_patients
from kalisure.utils import assert_demo_safe, load_config, resolve_path, results_dir, set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "ptbxl"], default=None)
    ap.add_argument("--lead", choices=["12lead", "I", "II"], default="II")
    ap.add_argument("--attention", choices=["none", "pool"], default="none")
    args = ap.parse_args()

    try:
        import torch  # noqa: F401
    except ImportError:
        sys.exit("PyTorch is required to rebuild the calibration predictions.")
    from kalisure.deep_data import to_model_array
    from kalisure.deep_train import TrainedModel

    cfg = load_config()
    seed, thr = cfg["project"]["seed"], cfg["labels"]["severe_threshold"]
    ccfg = cfg["conformal"]
    set_seed(seed)
    ds = get_dataset(cfg, args.source)
    assert_demo_safe(ds)                                              # never build a demo from real patient data
    out = results_dir(cfg, ds)
    att_path = out / f"stage7_attributions_{args.lead}.npz"
    ck = out / "checkpoints" / f"deep_{args.lead}_{args.attention}.pt"
    for p, hint in ((att_path, f"stage7_check.py --leads {args.lead}"), (ck, f"stage5_check.py --leads {args.lead}")):
        if not p.exists():
            sys.exit(f"{p} not found. Run: python scripts/{hint}")
    print(ds.banner())

    pre = build_preprocessed(ds, cfg)
    splits, _ = split_patients(ds.metadata(), cfg["splits"]["fractions"], seed, cfg["labels"]["severity_edges"])
    check_no_patient_leakage(splits, ds.metadata())
    meta = attach_splits(pre.meta, splits).reset_index(drop=True)
    k = meta["potassium"].to_numpy()
    ca = (meta["split"] == "calibration").to_numpy()

    tm = TrainedModel.load(ck, device="cpu")
    pred_all = tm.predict(to_model_array(pre.X, args.lead))["k"]
    sc = SplitConformal(ccfg["alpha"]).fit(k[ca], pred_all[ca])
    print(f"conformal quantile q = {sc.q_:.3f} mEq/L from {sc.n_cal_} calibration ECGs (alpha {ccfg['alpha']})")

    z = np.load(att_path)
    row = {e: i for i, e in enumerate(meta["ecg_id"].to_numpy())}
    idx = np.array([row[e] for e in z["ecg_id"]])
    assert (meta.loc[idx, "split"] == "test").all(), "attribution file must contain TEST ECGs only"
    if not np.allclose(pred_all[idx], z["k_pred"], atol=1e-3):
        sys.exit("Stage 7 predictions do not match the checkpoint: re-run stage7_check.py with the same checkpoint.")

    ch = LEAD_NAMES.index("II") if args.lead == "12lead" else 0       # channel shown on screen
    arrays = make_bundle_arrays(z["signal"][:, ch, :], np.abs(z["attr"]).sum(axis=1), z["tmask"], z["k_true"],
                                z["k_pred"], sc.q_, z["ecg_id"], thr, ccfg["max_width"])
    info = {"is_synthetic_labels": bool(ds.is_synthetic_labels), "is_synthetic_signals": bool(ds.is_synthetic_signals),
            "contains_real_patient_data": bool(ds.contains_real_patient_data), "dataset_banner": ds.banner(),
            "lead": args.lead, "shown_channel": ("II" if args.lead == "12lead" else args.lead), "fs": float(z["fs"]), "alpha": ccfg["alpha"],
            "q": sc.q_, "n_cal": sc.n_cal_, "threshold": thr, "max_width": ccfg["max_width"],
            "message": ccfg["message"], "model": f"KaliNet ({args.attention} pooling), 1D residual network"}
    d = resolve_path("demo")
    d.mkdir(exist_ok=True)
    path = d / f"kalisure_demo_{args.lead}.npz"
    write_bundle(path, arrays, info)

    pr = select_presets(arrays["k_true"], arrays["k_pred"], arrays["lo"], arrays["hi"], arrays["abstain"], thr)
    print(f"\nwrote {path}  ({len(idx)} test ECGs, {int(arrays['abstain'].sum())} abstained)")
    for name, (i, why) in pr.items():
        print(f"  preset {name:<18} -> {'none' if i is None else 'case ' + str(i)}: {why}")
    print("Next: streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
