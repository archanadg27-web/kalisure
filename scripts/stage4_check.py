"""Stage 4: T-wave feature baseline - train on the train split, report on the test split.

Run from the project root:
    python scripts/stage4_check.py                           # synthetic data, REAL neurokit2 T-wave detection
    python scripts/stage4_check.py --n-jobs 4                # parallel feature extraction (first run only)
    python scripts/stage4_check.py --twave-source ground-truth   # synthetic only: perfect windows (a TEST MODE)
    python scripts/stage4_check.py --twave-source fallback       # no neurokit2: rough windows only

IMPORTANT: on synthetic data these numbers only show the pipeline works. The potassium link was made up
by us. Never quote them as findings. With ~30 severe test ECGs, point estimates are also very noisy;
Stage 8 adds bootstrap confidence intervals.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from kalisure.baseline import BaselineModels, basic_metrics
from kalisure.data import get_dataset
from kalisure.features import build_features, ground_truth_delineator_factory, select_feature_columns
from kalisure.pipeline import build_preprocessed
from kalisure.splits import attach_splits, check_no_patient_leakage, split_patients
from kalisure.twave import fallback_delineator
from kalisure.utils import load_config, results_dir, set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "ptbxl"], default=None)
    ap.add_argument("--twave-source", choices=["neurokit2", "ground-truth", "fallback"], default="neurokit2")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--no-tune", action="store_true", help="skip the hyperparameter grid (faster)")
    args = ap.parse_args()

    cfg = load_config()
    seed = cfg["project"]["seed"]
    set_seed(seed)
    if args.no_tune:
        cfg["baseline"]["tune"] = False
    ds = get_dataset(cfg, args.source)
    out = results_dir(cfg, ds)
    thr = cfg["labels"]["severe_threshold"]

    print("=" * 78, f"\n{ds.banner()}\nT-wave source: {args.twave_source}", sep="")
    if args.twave_source == "ground-truth":
        print("TEST MODE: true T-peaks from the synthetic generator with fixed +/-100 ms windows.\n"
              "This says nothing about neurokit2 (see the neurokit2 run for that).")
    print("=" * 78)

    # ---- data: screen/clean, split by patient (BEFORE screening), then features -------------------
    pre = build_preprocessed(ds, cfg, use_cache=not args.no_cache)
    splits, _ = split_patients(ds.metadata(), cfg["splits"]["fractions"], seed, cfg["labels"]["severity_edges"])
    check_no_patient_leakage(splits, ds.metadata())
    meta = attach_splits(pre.meta, splits)

    delineate_for = None
    if args.twave_source == "ground-truth":
        delineate_for = ground_truth_delineator_factory(ds, pre.fs)
    elif args.twave_source == "fallback":
        delineate_for = lambda ecg_id: fallback_delineator   # noqa: E731
    else:
        try:
            import neurokit2  # noqa: F401
        except ImportError:
            sys.exit("neurokit2 is not installed (pip install neurokit2), or use --twave-source fallback")

    t0 = time.time()
    feats = build_features(pre, cfg, ds.signature(), delineate_for, args.twave_source, args.n_jobs,
                           use_cache=not args.no_cache)
    print(f"[features] table {feats.shape} ready ({time.time() - t0:.0f}s)")
    assert feats["ecg_id"].tolist() == meta["ecg_id"].tolist()

    diag = feats[[c for c in feats.columns if c.startswith("diag_")]].mean().round(3)
    print("\nT-wave detection diagnostics (mean over ECGs):")
    print(diag.to_string())

    k = meta["potassium"].to_numpy()
    sp = meta["split"].to_numpy()
    tr, ca, te = (sp == "train"), (sp == "calibration"), (sp == "test")
    print(f"\nTrain {tr.sum()} ECGs ({(k[tr] >= thr).sum()} severe) | calibration {ca.sum()} "
          f"| test {te.sum()} ECGs ({(k[te] >= thr).sum()} severe)")

    # ---- train on TRAIN only, evaluate on TEST -----------------------------------------------------
    rows, importances = [], []
    for config in ("12lead", "I", "II"):
        cols = select_feature_columns(feats, config)
        X = feats[cols].to_numpy(dtype=float)
        model = BaselineModels(cfg["baseline"], thr, seed).fit(X[tr], k[tr], meta["patient_id"].to_numpy()[tr])
        pred, score = model.predict_k(X[te]), model.severe_scores(X[te])
        for name in ("mean_floor", "ridge", "gbm_reg", "gbm_clf"):
            m = basic_metrics(k[te], pred.get(name), score.get(name), thr)
            rows.append({"lead_config": config, "model": name, "twave_source": args.twave_source, **m})
        if model.tuning_table is not None:
            print(f"\n[{config}] tuning (patient-grouped CV MAE on train) -> chose {model.best_params}")
        if model.n_dropped_features_:
            print(f"[{config}] dropped {model.n_dropped_features_} feature(s) that were empty in the train data")

        # which features matter? measured on the CALIBRATION split (never used for fitting or testing)
        kept = np.array(cols)[model.keep_]
        pi = permutation_importance(model.gbm_reg_, X[ca][:, model.keep_], k[ca], n_repeats=5, random_state=seed,
                                    scoring="neg_mean_absolute_error")
        for f, v in zip(kept, pi.importances_mean):
            importances.append({"lead_config": config, "feature": f, "importance_mae_increase": round(float(v), 4)})

    res = pd.DataFrame(rows)
    res["MAE"], res["AUROC"], res["AUPRC"] = res["MAE"].round(3), res["AUROC"].round(3), res["AUPRC"].round(3)
    print("\nTEST-SET RESULTS (point estimates, no confidence intervals yet; pipeline check only):")
    print(res.drop(columns=["twave_source"]).to_string(index=False))

    imp = pd.DataFrame(importances).sort_values(["lead_config", "importance_mae_increase"], ascending=[True, False])
    print("\nTop features by permutation importance (gbm, calibration split):")
    for config in ("12lead", "I", "II"):
        top = imp[imp["lead_config"] == config].head(5)
        print(f"  {config:<7}" + ", ".join(f"{r.feature} ({r.importance_mae_increase:+.3f})" for r in top.itertuples()))

    tag = args.twave_source.replace("-", "_")
    res.to_csv(out / f"stage4_baseline_results_{tag}.csv", index=False)
    imp.to_csv(out / f"stage4_feature_importance_{tag}.csv", index=False)
    print(f"\nSaved results to {out}")
    print("Reminder: synthetic labels. Not findings. Interpret nothing here as evidence about real patients.")


if __name__ == "__main__":
    main()
