"""Stage 8: full evaluation on the TEST split with patient-level bootstrap CIs, tables and figures.

Run from the project root, after stage5_check.py has saved the deep checkpoints:
    python scripts/stage8_check.py                         # all three lead configs, deep + T-wave baseline
    python scripts/stage8_check.py --n-boot 200            # quicker (wider, noisier intervals)
    python scripts/stage8_check.py --twave-source fallback # without neurokit2
    python scripts/stage8_check.py --leads II I            # subset

Models: mean_floor, ridge, gbm_reg, gbm_clf (T-wave features), deep_reg, deep_clf (KaliNet).
Fitted on TRAIN; conformal quantile from CALIBRATION; everything reported on TEST. Needs PyTorch for the deep
models (skipped with a message if absent or if a checkpoint is missing).

Outputs (results/<SYNTHETIC|real>/): stage8_main_table, stage8_metrics_long, stage8_rq1_paired, stage8_rq4_paired,
stage8_rq2_abstention, stage8_confusion_<lead>, stage8_tables.md, figures/stage8_*.png|pdf
On synthetic data these are pipeline checks, never findings.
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
from kalisure.evaluation import METRICS, bootstrap_models, paired_difference, percentile_ci, summarize
from kalisure.features import build_features, select_feature_columns
from kalisure.pipeline import build_preprocessed
from kalisure.splits import attach_splits, check_no_patient_leakage, split_patients
from kalisure.twave import fallback_delineator
from kalisure.utils import load_config, results_dir, set_seed, severity_class

CLASS_NAMES = ["<3.5", "3.5-5.0", ">5.0-<6.0", ">=6.0"]


def fmt(est, lo, hi, d=3):
    return f"{est:.{d}f} ({lo:.{d}f}-{hi:.{d}f})" if np.isfinite(est) and np.isfinite(lo) else (
        f"{est:.{d}f}" if np.isfinite(est) else "")


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "ptbxl"], default=None)
    ap.add_argument("--leads", nargs="+", choices=["12lead", "I", "II"], default=["12lead", "I", "II"])
    ap.add_argument("--attention", choices=["none", "pool"], default="none")
    ap.add_argument("--twave-source", choices=["neurokit2", "fallback"], default="neurokit2")
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    seed, thr = cfg["project"]["seed"], cfg["labels"]["severe_threshold"]
    edges = tuple(cfg["labels"]["severity_edges"])
    ecfg, ccfg = cfg["evaluation"], cfg["conformal"]
    n_boot = args.n_boot or ecfg["n_boot"]
    set_seed(seed)
    ds = get_dataset(cfg, args.source)
    out = results_dir(cfg, ds)
    print("=" * 78, f"\n{ds.banner()}\nbootstrap: {n_boot} patient-level resamples | alpha {ccfg['alpha']}", sep="")
    print("=" * 78)

    pre = build_preprocessed(ds, cfg)
    splits, _ = split_patients(ds.metadata(), cfg["splits"]["fractions"], seed, cfg["labels"]["severity_edges"])
    check_no_patient_leakage(splits, ds.metadata())
    meta = attach_splits(pre.meta, splits).reset_index(drop=True)
    k = meta["potassium"].to_numpy()
    pid = meta["patient_id"].to_numpy()
    sp = meta["split"].to_numpy()
    tr, ca, te = sp == "train", sp == "calibration", sp == "test"
    n_sev_pat = len(np.unique(pid[te & (k >= thr)]))
    print(f"test: {te.sum()} ECGs, {len(np.unique(pid[te]))} patients; severe: {(k[te] >= thr).sum()} ECGs "
          f"from {n_sev_pat} patients")
    if n_sev_pat < 20:
        print(f"WARNING: only {n_sev_pat} severe test patients - confidence intervals will be very wide and "
              "percentile bootstrap intervals are unreliable at this size.")

    # ---- predictions on ALL ECGs, from models fitted on TRAIN only ----------------------------------
    dl = (lambda ecg_id: fallback_delineator) if args.twave_source == "fallback" else None
    if dl is None:
        try:
            import neurokit2  # noqa: F401
        except ImportError:
            sys.exit("neurokit2 not installed; use --twave-source fallback or pip install neurokit2")
    feats = build_features(pre, cfg, ds.signature(), dl, args.twave_source, args.n_jobs)
    assert feats["ecg_id"].tolist() == meta["ecg_id"].tolist()

    try:
        from kalisure.deep_data import to_model_array
        from kalisure.deep_train import TrainedModel
        have_torch = True
    except ImportError:
        have_torch = False
        print("PyTorch not available: deep models skipped.")

    P = {}                                              # (lead, model) -> dict(k_pred, score) over ALL ECGs
    for lead in args.leads:
        cols = select_feature_columns(feats, lead)
        X = feats[cols].to_numpy(dtype=float)
        bm = BaselineModels(cfg["baseline"], thr, seed).fit(X[tr], k[tr], pid[tr])
        kp, sc = bm.predict_k(X), bm.severe_scores(X)
        P[(lead, "mean_floor")] = {"k_pred": kp["mean_floor"], "score": None}
        P[(lead, "ridge")] = {"k_pred": kp["ridge"], "score": sc["ridge"]}
        P[(lead, "gbm_reg")] = {"k_pred": kp["gbm_reg"], "score": sc["gbm_reg"]}
        P[(lead, "gbm_clf")] = {"k_pred": None, "score": sc["gbm_clf"]}
        if have_torch:
            ck = out / "checkpoints" / f"deep_{lead}_{args.attention}.pt"
            if ck.exists():
                d = TrainedModel.load(ck).predict(to_model_array(pre.X, lead))
                P[(lead, "deep_reg")] = {"k_pred": d["k"], "score": d["k"]}
                P[(lead, "deep_clf")] = {"k_pred": None, "score": d["p_severe"]}
            else:
                print(f"[{lead}] no checkpoint {ck.name}: deep models skipped (run stage5_check.py)")
        print(f"[{lead}] predictions ready")

    # ---- bootstrap metrics on TEST -------------------------------------------------------------------
    key = lambda lead, model: f"{lead}|{model}"        # noqa: E731
    models = {key(*kk): {"k_pred": None if v["k_pred"] is None else v["k_pred"][te],
                         "score": None if v["score"] is None else v["score"][te]} for kk, v in P.items()}
    point, boots, resamples = bootstrap_models(k[te], pid[te], models, thr, n_boot, seed, edges)
    long = summarize(point, boots, ecfg["ci_level"])
    long[["lead_config", "model"]] = long["model"].str.split("|", expand=True)
    long.to_csv(out / "stage8_metrics_long.csv", index=False)
    scored = [n for n in boots if boots[n]["AUROC"].notna().any()]       # mean_floor has no ranking score
    n_valid = int(boots[scored[0]]["AUROC"].notna().sum()) if scored else 0
    print(f"resamples with at least one severe ECG: {n_valid}/{n_boot}")

    rows = []
    for (lead, model) in P:
        r = {"lead_config": lead, "model": model}
        for m in METRICS:
            s = long[(long.lead_config == lead) & (long.model == model) & (long.metric == m)]
            r[m] = fmt(*s[["estimate", "ci_lo", "ci_hi"]].iloc[0].to_numpy()) if len(s) else ""
        rows.append(r)
    main_tab = pd.DataFrame(rows)
    main_tab.to_csv(out / "stage8_main_table.csv", index=False)
    print("\nTEST SET, 95% patient-level bootstrap CIs (pipeline check only on synthetic data):")
    print(main_tab.to_string(index=False))

    # ---- RQ1: 12-lead vs Lead I vs Lead II (paired) ---------------------------------------------------
    rq1 = []
    for model in ("deep_reg", "deep_clf", "gbm_reg", "gbm_clf"):
        for a, b in (("I", "12lead"), ("II", "12lead"), ("I", "II")):
            if a in args.leads and b in args.leads and key(a, model) in boots and key(b, model) in boots:
                dfm = paired_difference(point, boots, key(a, model), key(b, model), ecfg["ci_level"])
                dfm.insert(0, "model", model)
                dfm["a"], dfm["b"] = a, b
                rq1.append(dfm)
    rq1 = pd.concat(rq1) if rq1 else pd.DataFrame()
    rq1.to_csv(out / "stage8_rq1_paired.csv", index=False)
    if len(rq1):
        show = rq1[rq1.metric.isin(["AUROC", "MAE", "Sens@90Spec"])].copy()
        show["diff (95% CI)"] = [fmt(r.difference_a_minus_b, r.ci_lo, r.ci_hi) for r in show.itertuples()]
        print("\nRQ1 - paired differences (a minus b); 'excludes 0' = the interval does not contain 0:")
        print(show[["model", "a", "b", "metric", "diff (95% CI)", "excludes_zero"]].to_string(index=False))

    # ---- RQ4: deep vs T-wave baseline (paired) ---------------------------------------------------------
    rq4 = []
    for lead in args.leads:
        for da, db in (("deep_clf", "gbm_clf"), ("deep_reg", "gbm_reg")):
            if key(lead, da) in boots:
                dfm = paired_difference(point, boots, key(lead, da), key(lead, db), ecfg["ci_level"])
                dfm.insert(0, "lead_config", lead)
                dfm["a"], dfm["b"] = da, db
                rq4.append(dfm)
    rq4 = pd.concat(rq4) if rq4 else pd.DataFrame()
    rq4.to_csv(out / "stage8_rq4_paired.csv", index=False)
    if len(rq4):
        show = rq4[rq4.metric.isin(["AUROC", "AUPRC", "MAE"])].copy()
        show["diff (95% CI)"] = [fmt(r.difference_a_minus_b, r.ci_lo, r.ci_hi) for r in show.itertuples()]
        print("\nRQ4 - deep minus T-wave baseline (paired):")
        print(show[["lead_config", "a", "b", "metric", "diff (95% CI)", "excludes_zero"]].to_string(index=False))

    # ---- RQ2: abstention safety with the same resamples ----------------------------------------------
    ab_rows, ab_point = [], {}
    keys_ab = ("fraction_severe_caught", "fraction_severe_referred", "fraction_severe_missed",
               "fraction_severe_missed_without_abstention", "sensitivity_after_abstention", "abstention_rate",
               "coverage", "coverage_severe")
    for (lead, model), v in P.items():
        if model not in ("gbm_reg", "deep_reg"):
            continue
        sc = SplitConformal(ccfg["alpha"]).fit(k[ca], v["k_pred"][ca])
        lo, hi = sc.interval(v["k_pred"][te])
        ab = abstain_rule(lo, hi, thr, ccfg["max_width"])

        def metrics(idx):
            r = evaluate_abstention(k[te][idx], v["k_pred"][te][idx], lo[idx], hi[idx], ab[idx], thr)
            ns = r["n_severe"]
            f = (lambda c: r[c] / ns if ns else np.nan)
            return {"fraction_severe_caught": f("severe_caught"), "fraction_severe_referred": f("severe_referred"),
                    "fraction_severe_missed": f("severe_missed"),
                    "fraction_severe_missed_without_abstention": f("severe_missed_without_abstention"),
                    "sensitivity_after_abstention": r["sensitivity_after_abstention"],
                    "abstention_rate": r["abstention_rate"], "coverage": r["coverage"],
                    "coverage_severe": r["coverage_severe"]}

        pt = metrics(np.arange(te.sum()))
        samples = pd.DataFrame([metrics(i) for i in resamples])
        for name in keys_ab:
            l, h = percentile_ci(samples[name].to_numpy(), ecfg["ci_level"])
            ab_rows.append({"lead_config": lead, "model": model, "alpha": ccfg["alpha"], "q": sc.q_,
                            "metric": name, "estimate": pt[name], "ci_lo": l, "ci_hi": h})
    ab = pd.DataFrame(ab_rows)
    ab.to_csv(out / "stage8_rq2_abstention.csv", index=False)
    if len(ab):
        wide = ab.assign(v=[fmt(r.estimate, r.ci_lo, r.ci_hi) for r in ab.itertuples()]).pivot(
            index=["lead_config", "model"], columns="metric", values="v").reset_index()
        print(f"\nRQ2 - abstention at alpha={ccfg['alpha']} (fractions are of severe ECGs; CIs cover test sampling only,"
              " not calibration-set variability):")
        print(wide[["lead_config", "model", "fraction_severe_caught", "fraction_severe_referred",
                    "fraction_severe_missed", "fraction_severe_missed_without_abstention", "abstention_rate",
                    "coverage", "coverage_severe"]].to_string(index=False))

    # ---- confusion matrices (4 classes, from potassium estimates) ---------------------------------------
    for lead in args.leads:
        for model in ("deep_reg", "gbm_reg"):
            if (lead, model) in P:
                t_cls = severity_class(k[te], edges)
                p_cls = severity_class(P[(lead, model)]["k_pred"][te], edges)
                cm = pd.crosstab(pd.Categorical(t_cls, range(4)), pd.Categorical(p_cls, range(4)), dropna=False)
                cm.index = [f"true {c}" for c in CLASS_NAMES]
                cm.columns = [f"pred {c}" for c in CLASS_NAMES]
                cm.to_csv(out / f"stage8_confusion_{lead}_{model}.csv")

    # ---- markdown tables -----------------------------------------------------------------------------------
    md = [f"# KaliSure Stage 8 tables\n\n{ds.banner()}\n",
          f"Test ECGs {te.sum()} ({(k[te] >= thr).sum()} severe, {n_sev_pat} severe patients). "
          f"{n_boot} patient-level bootstrap resamples, {n_valid} usable for severe-class metrics.\n",
          "## Main table (estimate, 95% CI)\n", md_table(main_tab)]
    if len(rq1):
        s = rq1.copy()
        s["diff (95% CI)"] = [fmt(r.difference_a_minus_b, r.ci_lo, r.ci_hi) for r in s.itertuples()]
        md += ["\n## RQ1: paired differences, a minus b\n", md_table(s[["model", "a", "b", "metric", "diff (95% CI)", "excludes_zero"]])]
    if len(rq4):
        s = rq4.copy()
        s["diff (95% CI)"] = [fmt(r.difference_a_minus_b, r.ci_lo, r.ci_hi) for r in s.itertuples()]
        md += ["\n## RQ4: deep minus T-wave baseline\n", md_table(s[["lead_config", "a", "b", "metric", "diff (95% CI)", "excludes_zero"]])]
    if len(ab):
        md += ["\n## RQ2: abstention\n", md_table(wide)]
    s7 = out / "stage7_summary.csv"
    if s7.exists():
        md += ["\n## RQ3: explainability summary (Stage 7)\n", md_table(pd.read_csv(s7).round(3))]
    (out / "stage8_tables.md").write_text("\n".join(md), encoding="utf-8")

    if not args.no_figures:
        make_figures(out, long, ab, P, k, te, args, ccfg)
    print(f"\nSaved tables to {out}")
    print("Reminder: synthetic labels. Not findings. Intervals reflect test-patient sampling only.")


def make_figures(out, long, ab, P, k, te, args, ccfg):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve
    except ImportError:
        print("matplotlib missing: figures skipped")
        return
    plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fdir = out / "figures"
    fdir.mkdir(exist_ok=True)
    col = {"12lead": "#0072B2", "I": "#D55E00", "II": "#009E73"}
    mk = {"12lead": "o", "I": "s", "II": "^"}
    leads = [l for l in ("12lead", "I", "II") if l in args.leads]
    W = 3.5                                                           # IEEE single-column width, inches

    # Fig A: forest plot - one row per (model family, lead); AUROC from the classifier, MAE from the regressor
    fams = [f for f in ("gbm", "deep") if any(long.model == f"{f}_clf") or any(long.model == f"{f}_reg")]
    rows_ = [(f, lead) for f in fams for lead in leads]
    fig, axes = plt.subplots(1, 2, figsize=(W, 0.5 + 0.28 * len(rows_) + 0.5), sharey=True)
    for ax, metric, suffix in ((axes[0], "AUROC", "clf"), (axes[1], "MAE", "reg")):
        for y, (f, lead) in enumerate(rows_):
            s_ = long[(long.model == f"{f}_{suffix}") & (long.lead_config == lead) & (long.metric == metric)]
            if len(s_):
                r = s_.iloc[0]
                ax.errorbar(r.estimate, y, xerr=[[r.estimate - r.ci_lo], [r.ci_hi - r.estimate]], fmt=mk[lead],
                            color=col[lead], ms=3.5, lw=0.8, capsize=1.5)
        ax.set_xlabel(metric + (" (mEq/L)" if metric == "MAE" else "") + f"  [{suffix}]")
        ax.grid(axis="x", lw=0.3, alpha=0.5)
    axes[0].set_yticks(range(len(rows_)))
    axes[0].set_yticklabels([f"{f} {lead}" for f, lead in rows_], fontsize=6)
    axes[0].set_ylim(len(rows_) - 0.5, -0.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fdir / f"stage8_forest.{ext}", dpi=300)
    plt.close(fig)

    # Fig B: ROC curves of the deep severe classifier (or baseline if no deep)
    mod = "deep_clf" if any(m == "deep_clf" for _, m in P) else "gbm_clf"
    fig, ax = plt.subplots(figsize=(W, 2.8))
    for lead in leads:
        if (lead, mod) in P:
            y = (k[te] >= 6.0).astype(int)
            fpr, tpr, _ = roc_curve(y, P[(lead, mod)]["score"][te])
            ax.plot(fpr, tpr, color=col[lead], lw=1.0, label=f"{lead}")
    ax.plot([0, 1], [0, 1], color="grey", lw=0.6, ls=":")
    ax.axvline(0.10, color="grey", lw=0.5, ls="--")
    ax.set_xlabel("False-positive rate (1 - specificity)")
    ax.set_ylabel("Sensitivity")
    ax.set_title(f"{mod}: severe hyperkalemia (>= 6.0 mEq/L)", fontsize=7)
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fdir / f"stage8_roc.{ext}", dpi=300)
    plt.close(fig)

    # Fig C: abstention outcomes for severe ECGs
    if len(ab):
        fig, ax = plt.subplots(figsize=(W, 2.6))
        labels, x = [], 0
        for model in ("gbm_reg", "deep_reg"):
            for lead in leads:
                sub = ab[(ab.model == model) & (ab.lead_config == lead)].set_index("metric")
                if not len(sub):
                    continue
                c, r_, m_ = (sub.loc[f"fraction_severe_{n}", "estimate"] for n in ("caught", "referred", "missed"))
                ax.bar(x, c, color="#0072B2", label="caught" if x == 0 else None)
                ax.bar(x, r_, bottom=c, color="#E69F00", label="referred (blood test)" if x == 0 else None)
                ax.bar(x, m_, bottom=c + r_, color="#CC3311", label="missed" if x == 0 else None)
                wo = sub.loc["fraction_severe_missed_without_abstention", "estimate"]
                ax.plot([x - 0.4, x + 0.4], [1 - wo, 1 - wo], color="black", lw=0.9, ls="--",
                        label="caught if never abstaining" if x == 0 else None)
                labels.append(f"{model.split('_')[0]}\n{lead}")
                x += 1
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=6)
        ax.set_ylabel("Fraction of severe ECGs")
        ax.set_ylim(0, 1.18)
        ax.legend(frameon=False, fontsize=5.8, ncol=2, loc="upper center")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(fdir / f"stage8_abstention.{ext}", dpi=300)
        plt.close(fig)
    print(f"figures saved to {fdir}")


if __name__ == "__main__":
    main()
