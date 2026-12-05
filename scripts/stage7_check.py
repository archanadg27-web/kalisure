"""Stage 7: explain the trained deep model - Integrated Gradients, T-wave masking, sanity checks.

Run from the project root, AFTER stage5_check.py has trained and saved the checkpoints:
    python scripts/stage7_check.py --leads II                 # one lead configuration (recommended first)
    python scripts/stage7_check.py --leads II I 12lead        # all three
    python scripts/stage7_check.py --leads II --n-ecgs 40 --n-steps 16 --n-sanity 10   # quick smoke test
    python scripts/stage7_check.py --twave-source fallback    # without neurokit2 (rough windows)

Needs PyTorch + Captum (pip install captum). CPU time is dominated by Integrated Gradients and the 6-level
randomization check: expect several minutes per lead configuration at the default sizes.

Everything is computed on a sample of TEST ECGs. On synthetic data the numbers only show the pipeline works.
With few ECGs the confidence intervals (resampling PATIENTS) are wide - that is the honest answer.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from kalisure.data import get_dataset
from kalisure.data.base import LEAD_NAMES
from kalisure.explain_metrics import (attribution_share, cluster_bootstrap_ci, control_mask, mask_signal,
                                      masking_summary, qrs_mask, rank_correlation)
from kalisure.pipeline import build_preprocessed
from kalisure.splits import attach_splits, check_no_patient_leakage, split_patients
from kalisure.twave import detect_twave_windows, fallback_delineator
from kalisure.utils import load_config, results_dir, set_seed


def pick_ecgs(test_idx, k, thr, n, seed):
    """Severe test ECGs first (up to n/2), then random non-severe ones, then any severe ones left over."""
    rng = np.random.default_rng(seed)
    sev = [i for i in test_idx if k[i] >= thr]
    oth = [i for i in test_idx if k[i] < thr]
    rng.shuffle(sev)
    rng.shuffle(oth)
    chosen = sev[: n // 2]
    chosen += oth[: n - len(chosen)]
    chosen += sev[n // 2:][: max(0, n - len(chosen))]
    return np.array(sorted(chosen))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "ptbxl"], default=None)
    ap.add_argument("--leads", nargs="+", choices=["12lead", "I", "II"], default=["II"])
    ap.add_argument("--attention", choices=["none", "pool"], default="none")
    ap.add_argument("--twave-source", choices=["neurokit2", "fallback"], default="neurokit2")
    ap.add_argument("--n-ecgs", type=int, default=None)
    ap.add_argument("--n-steps", type=int, default=None)
    ap.add_argument("--n-sanity", type=int, default=None)
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()

    try:
        import torch  # noqa: F401
        import captum  # noqa: F401
    except ImportError as e:
        sys.exit(f"{e}. Install with: pip install torch captum")
    from kalisure.deep_data import to_model_array
    from kalisure.deep_train import TrainedModel
    from kalisure.explain import RANDOMIZATION_LEVELS, integrated_gradients, randomize_weights

    cfg = load_config()
    seed, thr, ecfg = cfg["project"]["seed"], cfg["labels"]["severe_threshold"], dict(cfg["explain"])
    for key, val in (("n_ecgs", args.n_ecgs), ("n_steps", args.n_steps), ("n_sanity_ecgs", args.n_sanity)):
        if val is not None:
            ecfg[key] = val
    set_seed(seed)
    ds = get_dataset(cfg, args.source)
    out = results_dir(cfg, ds)
    print("=" * 78, f"\n{ds.banner()}\nexplaining output '{ecfg['output']}' | T-wave source {args.twave_source}", sep="")
    print("=" * 78)

    pre = build_preprocessed(ds, cfg)
    splits, _ = split_patients(ds.metadata(), cfg["splits"]["fractions"], seed, cfg["labels"]["severity_edges"])
    check_no_patient_leakage(splits, ds.metadata())
    meta = attach_splits(pre.meta, splits).reset_index(drop=True)
    k = meta["potassium"].to_numpy()
    test_idx = np.array(meta.index[meta["split"] == "test"])
    delin = fallback_delineator if args.twave_source == "fallback" else None
    fs = pre.fs

    summary_rows, sanity_rows = [], []
    for lead in args.leads:
        t0 = time.time()
        ck = out / "checkpoints" / f"deep_{lead}_{args.attention}.pt"
        if not ck.exists():
            sys.exit(f"{ck} not found. Run first: python scripts/stage5_check.py --leads {lead}")
        tm = TrainedModel.load(ck)
        X = to_model_array(pre.X, lead)                                  # (N, C, T) mV
        win_lead = LEAD_NAMES.index("I" if lead == "I" else "II")        # 12-lead model uses Lead II windows

        # ---- which ECGs, and their T-wave windows (own lead for single-lead models) -----------------
        idx = pick_ecgs(test_idx, k, thr, ecfg["n_ecgs"], seed)
        keep, tmasks, rmasks, fb = [], [], [], []
        for i in idx:
            res = detect_twave_windows(pre.X[i][:, win_lead].astype(float), fs, cfg["twave"], delineator=delin)
            m = res.mask()
            if m.any():
                keep.append(i)
                tmasks.append(m)
                rmasks.append(qrs_mask(res.r_peaks, len(m), fs, ecfg["qrs_half_width_s"]))
                fb.append(res.fallback_fraction)
        idx = np.array(keep)
        print(f"\n[{lead}] explaining {len(idx)} test ECGs ({int((k[idx] >= thr).sum())} severe); "
              f"mean T-window share of recording {np.mean([m.mean() for m in tmasks]):.1%}; "
              f"fallback windows {np.mean(fb):.1%}")

        # ---- Integrated Gradients ------------------------------------------------------------------
        Z = tm.lead_scaler.transform(X[idx])
        attr, delta = integrated_gradients(tm.model, Z, ecfg["output"], ecfg["n_steps"], device=tm.device)
        sh = [attribution_share(attr[j], tmasks[j]) for j in range(len(idx))]
        share = np.array([s["share"] for s in sh])
        chance = np.array([s["chance"] for s in sh])
        ratio = np.array([s["ratio"] for s in sh])
        print(f"  IG convergence: median |delta| {np.nanmedian(np.abs(delta)):.3f} "
              f"(compare with typical attribution total; large = raise explain.n_steps)")

        # ---- masking test (raw mV space; the model scales internally) --------------------------------
        rng = np.random.default_rng(seed)
        base = tm.predict(X[idx])["k"]
        xt = np.stack([mask_signal(X[i], tmasks[j]) for j, i in enumerate(idx)])
        ctrl = [control_mask(tmasks[j], rmasks[j], rng) for j in range(len(idx))]
        ok = np.array([c is not None for c in ctrl])
        xc = np.stack([mask_signal(X[i], ctrl[j]) if ok[j] else X[i] for j, i in enumerate(idx)])
        d_t = tm.predict(xt)["k"] - base
        d_c = np.where(ok, tm.predict(xc)["k"] - base, np.nan)
        ms = masking_summary(d_t, d_c)
        mae_before = np.abs(base - k[idx])
        mae_after = np.abs(base + d_t - k[idx])
        pid = meta["patient_id"].to_numpy()[idx]
        nb = ecfg["n_boot"]
        s_mean, s_lo, s_hi = cluster_bootstrap_ci(share, pid, nb, seed)
        c_mean = float(np.mean(chance))
        r_mean, r_lo, r_hi = cluster_bootstrap_ci(ratio, pid, nb, seed)
        dm, dm_lo, dm_hi = cluster_bootstrap_ci(np.abs(d_t) - np.abs(d_c), pid, nb, seed)
        sev = k[idx] >= thr
        sev_share = float(np.nanmean(share[sev])) if sev.any() else float("nan")

        print(f"  Attribution share in T-wave windows: {s_mean:.1%} (95% CI {s_lo:.1%}-{s_hi:.1%}) "
              f"vs chance {c_mean:.1%}; ratio {r_mean:.2f} ({r_lo:.2f}-{r_hi:.2f}); severe ECGs only {sev_share:.1%}")
        print(f"  Masking the T-wave changes the estimate by {ms['mean_abs_change_twave']:.3f} mEq/L on average; "
              f"a same-size control window by {ms['mean_abs_change_control']:.3f} "
              f"(n={ms['n']} with a valid control); T-wave larger in {ms['frac_twave_larger']:.0%} of ECGs, "
              f"Wilcoxon p={ms['wilcoxon_p']:.2g}")
        print(f"  Mean difference |T-mask change| - |control change| = {dm:+.3f} (95% CI {dm_lo:+.3f} to {dm_hi:+.3f})")
        print(f"  MAE vs true potassium: {mae_before.mean():.3f} -> {mae_after.mean():.3f} mEq/L after masking the T-wave")

        summary_rows.append({"lead_config": lead, "n_ecgs": len(idx), "n_severe": int(sev.sum()),
                             "share_mean": s_mean, "share_ci_lo": s_lo, "share_ci_hi": s_hi, "chance": c_mean,
                             "ratio_mean": r_mean, "ratio_ci_lo": r_lo, "ratio_ci_hi": r_hi,
                             "share_severe_only": sev_share, **{f"mask_{a}": b for a, b in ms.items()},
                             "mask_diff_mean": dm, "mask_diff_ci_lo": dm_lo, "mask_diff_ci_hi": dm_hi,
                             "mae_before": float(mae_before.mean()), "mae_after_twave_mask": float(mae_after.mean()),
                             "ig_median_abs_delta": float(np.nanmedian(np.abs(delta)))})
        pd.DataFrame({"ecg_id": meta.loc[idx, "ecg_id"].to_numpy(), "patient_id": pid, "k_true": k[idx],
                      "k_pred": base, "share": share, "chance": chance, "ratio": ratio,
                      "delta_twave_mask": d_t, "delta_control_mask": d_c}).to_csv(
            out / f"stage7_per_ecg_{lead}.csv", index=False)
        np.savez_compressed(out / f"stage7_attributions_{lead}.npz", ecg_id=meta.loc[idx, "ecg_id"].to_numpy(),
                            attr=attr.astype(np.float32), signal=X[idx], tmask=np.stack(tmasks), fs=fs,
                            k_true=k[idx], k_pred=base)

        # ---- sanity check: cascading weight randomization --------------------------------------------
        ns = min(ecfg["n_sanity_ecgs"], len(idx))
        print(f"  Sanity check (weight randomization) on {ns} ECGs ...")
        a0 = attr[:ns]
        sanity_rows.append({"lead_config": lead, "level": "trained model", "rank_corr": 1.0,
                            "twave_share": float(np.nanmean(share[:ns])), "chance": float(np.mean(chance[:ns]))})
        for lvl in RANDOMIZATION_LEVELS:
            rm = randomize_weights(tm.model, lvl, seed)
            ar, _ = integrated_gradients(rm, Z[:ns], ecfg["output"], ecfg["n_steps"], device=tm.device)
            corr = np.nanmean([rank_correlation(a0[j], ar[j]) for j in range(ns)])
            shr = np.nanmean([attribution_share(ar[j], tmasks[j])["share"] for j in range(ns)])
            sanity_rows.append({"lead_config": lead, "level": f"randomized up to {lvl}", "rank_corr": float(corr),
                                "twave_share": float(shr), "chance": float(np.mean(chance[:ns]))})
        sd = pd.DataFrame([r for r in sanity_rows if r["lead_config"] == lead]).round(3)
        print(sd.drop(columns="lead_config").to_string(index=False))
        print("  Expect rank_corr to fall towards 0 and twave_share towards chance as more layers are randomized.")

        if not args.no_figure:
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
            except ImportError:
                print("  (matplotlib missing: figure skipped)")
            else:
                err = np.abs(base - k[idx])
                picks = [("severe, small error", np.where(sev)[0][np.argmin(err[sev])] if sev.any() else None),
                         ("not severe, small error", np.where(~sev)[0][np.argmin(err[~sev])] if (~sev).any() else None),
                         ("largest error", int(np.argmax(err)))]
                picks = [(t, j) for t, j in picks if j is not None]
                fig, axes = plt.subplots(len(picks), 1, figsize=(7.0, 2.2 * len(picks)), squeeze=False)
                ch = 0 if lead != "12lead" else LEAD_NAMES.index("II")
                for ax, (title, j) in zip(axes[:, 0], picks):
                    t = np.arange(X.shape[2]) / fs
                    a = np.abs(attr[j]).sum(axis=0)
                    ax.plot(t, X[idx[j]][ch], color="black", lw=0.7)
                    ax.fill_between(t, ax.get_ylim()[0], ax.get_ylim()[1], where=tmasks[j], color="tab:blue", alpha=0.12,
                                    label="T-wave window")
                    ax2 = ax.twinx()
                    ax2.fill_between(t, 0, a / (a.max() + 1e-12), color="tab:red", alpha=0.35, label="|IG| (summed over leads)")
                    ax2.set_ylim(0, 1.05)
                    ax2.set_yticks([])
                    ax.set_title(f"{title}: true K {k[idx[j]]:.1f}, predicted {base[j]:.1f} mEq/L", fontsize=8)
                    ax.set_ylabel("mV", fontsize=7)
                    ax.tick_params(labelsize=7)
                axes[-1, 0].set_xlabel("time (s)", fontsize=7)
                fig.tight_layout()
                fdir = out / "figures"
                fdir.mkdir(exist_ok=True)
                fig.savefig(fdir / f"stage7_examples_{lead}.png", dpi=200)
                plt.close(fig)
                print(f"  Saved example figure to {fdir / f'stage7_examples_{lead}.png'}")
        print(f"  [{lead}] done in {time.time() - t0:.0f}s")

    pd.DataFrame(summary_rows).to_csv(out / "stage7_summary.csv", index=False)
    pd.DataFrame(sanity_rows).to_csv(out / "stage7_sanity.csv", index=False)
    print(f"\nSaved summary, sanity table, per-ECG tables and attributions to {out}")
    print("Reminder: synthetic labels. Not findings. A high T-wave share is evidence of plausibility, not proof.")


if __name__ == "__main__":
    main()
