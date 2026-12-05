"""Stage 6: conformal intervals + abstention, on top of a Stage 4 or Stage 5 point model.

Run from the project root:
    python scripts/stage6_check.py                        # gradient-boosting T-wave baseline, Lead II, neurokit2
    python scripts/stage6_check.py --leads I 12lead       # other lead configurations
    python scripts/stage6_check.py --twave-source fallback   # without neurokit2 (rough windows)
    python scripts/stage6_check.py --model deep --leads II   # uses the Stage 5 checkpoint (needs PyTorch + stage5_check run first)

Data flow: model fitted on TRAIN -> conformal quantile from CALIBRATION -> everything reported on TEST.
On synthetic data these numbers only show the pipeline works. Never quote them as findings.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from kalisure.baseline import BaselineModels
from kalisure.conformal import SplitConformal, abstain_rule, evaluate_abstention
from kalisure.data import get_dataset
from kalisure.features import build_features, ground_truth_delineator_factory, select_feature_columns
from kalisure.pipeline import build_preprocessed
from kalisure.splits import attach_splits, check_no_patient_leakage, split_patients
from kalisure.twave import fallback_delineator
from kalisure.utils import load_config, results_dir, set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "ptbxl"], default=None)
    ap.add_argument("--model", choices=["gbm", "deep"], default="gbm")
    ap.add_argument("--leads", nargs="+", choices=["12lead", "I", "II"], default=["II"])
    ap.add_argument("--twave-source", choices=["neurokit2", "ground-truth", "fallback"], default="neurokit2")
    ap.add_argument("--attention", choices=["none", "pool"], default="none", help="deep only: which checkpoint")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--no-tune", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    seed = cfg["project"]["seed"]
    set_seed(seed)
    if args.no_tune:
        cfg["baseline"]["tune"] = False
    ccfg = cfg["conformal"]
    thr = cfg["labels"]["severe_threshold"]
    ds = get_dataset(cfg, args.source)
    out = results_dir(cfg, ds)
    print("=" * 78, f"\n{ds.banner()}\nmodel: {args.model} | alpha {ccfg['alpha']} | max_width {ccfg['max_width']}", sep="")
    print("=" * 78)

    pre = build_preprocessed(ds, cfg)
    splits, _ = split_patients(ds.metadata(), cfg["splits"]["fractions"], seed, cfg["labels"]["severity_edges"])
    check_no_patient_leakage(splits, ds.metadata())
    meta = attach_splits(pre.meta, splits).reset_index(drop=True)
    k = meta["potassium"].to_numpy()
    sp = meta["split"].to_numpy()
    tr, ca, te = sp == "train", sp == "calibration", sp == "test"
    print(f"train {tr.sum()} | calibration {ca.sum()} ({(k[ca] >= thr).sum()} severe) | "
          f"test {te.sum()} ({(k[te] >= thr).sum()} severe)\n")

    feats = None
    if args.model == "gbm":
        if args.twave_source == "ground-truth":
            dl = ground_truth_delineator_factory(ds, pre.fs)
        elif args.twave_source == "fallback":
            dl = lambda ecg_id: fallback_delineator   # noqa: E731
        else:
            try:
                import neurokit2  # noqa: F401
            except ImportError:
                sys.exit("neurokit2 not installed; use --twave-source fallback or pip install neurokit2")
            dl = None
        feats = build_features(pre, cfg, ds.signature(), dl, args.twave_source, args.n_jobs)
        assert feats["ecg_id"].tolist() == meta["ecg_id"].tolist()

    rows = []
    for lead in args.leads:
        if args.model == "gbm":
            cols = select_feature_columns(feats, lead)
            X = feats[cols].to_numpy(dtype=float)
            m = BaselineModels(cfg["baseline"], thr, seed).fit(X[tr], k[tr], meta["patient_id"].to_numpy()[tr])
            pred = m.predict_k(X)["gbm_reg"]
        else:
            try:
                from kalisure.deep_data import to_model_array
                from kalisure.deep_train import TrainedModel
            except ImportError:
                sys.exit("PyTorch not installed.")
            ck = out / "checkpoints" / f"deep_{lead}_{args.attention}.pt"
            if not ck.exists():
                sys.exit(f"{ck} not found. Run: python scripts/stage5_check.py --leads {lead}")
            pred = TrainedModel.load(ck).predict(to_model_array(pre.X, lead))["k"]

        for alpha in ccfg["alphas_sweep"]:
            sc = SplitConformal(alpha).fit(k[ca], pred[ca])
            lo, hi = sc.interval(pred[te])
            for width_rule in (None, ccfg["max_width"]):
                ab = abstain_rule(lo, hi, thr, width_rule)
                r = evaluate_abstention(k[te], pred[te], lo, hi, ab, thr)
                rows.append({"lead_config": lead, "model": args.model, "alpha": alpha, "max_width": width_rule,
                             "q": sc.q_, **r})

    res = pd.DataFrame(rows)
    show = res[["lead_config", "alpha", "max_width", "q", "coverage", "coverage_severe", "mean_width",
                "abstention_rate", "severe_caught", "severe_referred", "severe_missed",
                "sensitivity_after_abstention", "sensitivity_without_abstention", "n_severe"]].round(3)
    print("TEST-SET RESULTS (point estimates; pipeline check only):")
    print(show.to_string(index=False))

    main_row = res[(res["alpha"] == ccfg["alpha"]) & (res["max_width"].fillna(-1) == (ccfg["max_width"] or -1))]
    for r in main_row.itertuples():
        print(f"\n[{r.lead_config}] alpha={r.alpha}: nominal coverage {1 - r.alpha:.0%}, measured {r.coverage:.1%}"
              f" (severe only: {r.coverage_severe:.1%}).")
        print(f"  Abstained on {r.abstention_rate:.1%} of test ECGs; message: \"{ccfg['message']}\".")
        print(f"  Of {r.n_severe} severe: caught {r.severe_caught}, referred {r.severe_referred}, missed {r.severe_missed}"
              f" (without abstention {r.severe_missed_without_abstention} would be missed).")
    print("\nNote: coverage is MARGINAL; the severe-only number shows whether it holds where it matters.")
    res.to_csv(out / f"stage6_abstention_{args.model}.csv", index=False)
    print(f"Saved to {out}\nReminder: synthetic labels. Not findings.")


if __name__ == "__main__":
    main()
