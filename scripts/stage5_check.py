"""Stage 5: train the deep model (1D residual network) and report on the TEST split.

Run from the project root:
    python scripts/stage5_check.py --quick              # 3 epochs per lead config: does everything run? (~1-3 min on a CPU)
    python scripts/stage5_check.py                      # full training, 12-lead + Lead I + Lead II
    python scripts/stage5_check.py --leads II           # just one lead configuration
    python scripts/stage5_check.py --attention pool     # with the optional attention pooling
    python scripts/stage5_check.py --device cuda        # use a GPU (e.g. free Colab/Kaggle)

Data flow: patient-level split (Stage 3) -> the TRAIN patients are split again into "fit" and "val" (val is
used only for early stopping) -> calibration and test ECGs are never seen during training.

On synthetic data these numbers only show the pipeline works (the potassium link was made up by us).
With ~30 severe test ECGs, point estimates are noisy; Stage 8 adds confidence intervals.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from kalisure.baseline import basic_metrics
from kalisure.data import get_dataset
from kalisure.deep_data import to_model_array
from kalisure.pipeline import build_preprocessed
from kalisure.splits import attach_splits, check_no_patient_leakage, split_patients, split_train_validation
from kalisure.utils import load_config, results_dir, set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "ptbxl"], default=None)
    ap.add_argument("--leads", nargs="+", choices=["12lead", "I", "II"], default=["12lead", "I", "II"])
    ap.add_argument("--attention", choices=["none", "pool"], default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override deep.train.max_epochs")
    ap.add_argument("--quick", action="store_true", help="3 epochs only: a smoke test, not a result")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    args = ap.parse_args()

    try:
        import torch  # noqa: F401
    except ImportError:
        sys.exit("PyTorch is not installed. See https://pytorch.org for the right install command, then retry.")
    from kalisure.deep_model import build_model, count_parameters
    from kalisure.deep_train import pick_device, train_model

    cfg = load_config()
    seed = cfg["project"]["seed"]
    set_seed(seed)
    if args.attention:
        cfg["deep"]["model"]["attention"] = args.attention
    mcfg, tcfg = cfg["deep"]["model"], cfg["deep"]["train"]
    epochs = 3 if args.quick else args.epochs
    thr = cfg["labels"]["severe_threshold"]

    ds = get_dataset(cfg, args.source)
    out = results_dir(cfg, ds)
    (out / "checkpoints").mkdir(exist_ok=True)
    print("=" * 78, f"\n{ds.banner()}", sep="")
    if args.quick:
        print("QUICK MODE: 3 epochs. This checks that the code runs; the numbers mean nothing.")
    print(f"device: {pick_device(args.device)} | attention: {mcfg['attention']} | seed {seed}\n" + "=" * 78)

    # ---- data and splits ---------------------------------------------------------------------------
    pre = build_preprocessed(ds, cfg)
    splits, _ = split_patients(ds.metadata(), cfg["splits"]["fractions"], seed, cfg["labels"]["severity_edges"])
    check_no_patient_leakage(splits, ds.metadata())
    meta = attach_splits(pre.meta, splits).reset_index(drop=True)
    k = meta["potassium"].to_numpy()

    train_rows = meta.index[meta["split"] == "train"]
    roles, warns = split_train_validation(meta.loc[train_rows], tcfg["val_fraction"], seed,
                                          cfg["labels"]["severity_edges"])
    for w in warns:
        print("WARNING:", w)
    fit_idx = np.array(roles.index[roles == "fit"])
    val_idx = np.array(roles.index[roles == "val"])
    test_idx = np.array(meta.index[meta["split"] == "test"])
    assert not set(meta.loc[fit_idx, "patient_id"]) & set(meta.loc[val_idx, "patient_id"])
    print(f"fit {len(fit_idx)} ECGs ({(k[fit_idx] >= thr).sum()} severe) | val {len(val_idx)} "
          f"({(k[val_idx] >= thr).sum()} severe) | test {len(test_idx)} ({(k[test_idx] >= thr).sum()} severe)")
    print(f"(calibration split: {int((meta['split'] == 'calibration').sum())} ECGs, not used here)\n")

    # ---- train one model per lead configuration ----------------------------------------------------
    rows = []
    for lead in args.leads:
        X = to_model_array(pre.X, lead)
        t0 = time.time()
        tm = train_model(X[fit_idx], k[fit_idx], X[val_idx], k[val_idx], mcfg, tcfg, seed, thr,
                         device=args.device, max_epochs=epochs, fs=pre.fs)
        pred = tm.predict(X[test_idx])
        tag = f"{lead}_{mcfg['attention']}"
        tm.save(out / "checkpoints" / f"deep_{tag}.pt")
        tm.history.to_csv(out / f"stage5_history_{tag}.csv", index=False)
        pd.DataFrame({"ecg_id": meta.loc[test_idx, "ecg_id"].to_numpy(), "k_true": k[test_idx],
                      "k_pred": pred["k"], "p_severe": pred["p_severe"]}).to_csv(
            out / f"stage5_test_predictions_{tag}.csv", index=False)
        for name, kp, sc in (("deep_reg", pred["k"], pred["k"]), ("deep_clf", None, pred["p_severe"])):
            rows.append({"lead_config": lead, "model": name, "attention": mcfg["attention"],
                         "epochs_run": len(tm.history), "best_epoch": tm.best_epoch,
                         **basic_metrics(k[test_idx], kp, sc, thr)})
        print(f"[{lead}] done in {time.time() - t0:.0f}s, best epoch {tm.best_epoch} of {len(tm.history)}\n")

    res = pd.DataFrame(rows)
    for c in ("MAE", "AUROC", "AUPRC"):
        res[c] = res[c].round(3)
    print("TEST-SET RESULTS (point estimates, no confidence intervals yet; pipeline check only):")
    print(res.to_string(index=False))

    base = out / "stage4_baseline_results_neurokit2.csv"
    if base.exists() and not args.quick:
        b = pd.read_csv(base)
        b = b[b["model"].isin(["gbm_reg", "gbm_clf"]) & b["lead_config"].isin(args.leads)]
        print("\nFor context, the Stage 4 T-wave feature baseline on the same test split:")
        print(b[["lead_config", "model", "MAE", "AUROC", "AUPRC"]].to_string(index=False))
        print("(Do not read RQ4 from synthetic data: both models are near the label noise.)")

    suffix = "quick" if args.quick else mcfg["attention"]
    res.to_csv(out / f"stage5_deep_results_{suffix}.csv", index=False)
    print(f"\nSaved results, histories, test predictions and checkpoints to {out}")
    print("Reminder: synthetic labels. Not findings.")


if __name__ == "__main__":
    main()
