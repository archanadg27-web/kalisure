"""Stage 10: paper assets from the Stage 7/8 result files - figures (IEEE widths), tables, draft results text,
methods details, key numbers.

Run from the project root, after stage7_check.py and stage8_check.py:
    python scripts/stage10_paper_assets.py                       # uses results/real if it has Stage 8 files, else SYNTHETIC
    python scripts/stage10_paper_assets.py --results-sub SYNTHETIC
    python scripts/stage10_paper_assets.py --no-figures          # tables and text only

Everything is READ from CSV files written by earlier stages; no number is typed by hand.
SYNTHETIC results: every data figure carries a red "SYNTHETIC DATA" tag, tables and captions say so, and the draft
results text uses [XX] instead of numbers (a separate DRY-RUN file shows the synthetic numbers with a warning).
Output folder: results/<SYNTHETIC|real>/paper/
"""

import argparse
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml

from kalisure.paper import (DRYRUN_BANNER, LEAD_NAMES, MASKED_BANNER, MODEL_NAMES, MULTIPLE_COMPARISONS, SYNTH_TAG,
                            is_synthetic_dir, latex_table, main_results_table, md_table, rq1_text, rq2_text,
                            rq3_text, rq4_text, severity_table)
from kalisure.utils import load_config, resolve_path

W1, W2 = 3.5, 7.16                                  # IEEE single- and double-column widths, inches
COL = {"12lead": "#0072B2", "I": "#D55E00", "II": "#009E73"}
MK = {"12lead": "o", "I": "s", "II": "^"}


def read(rd: Path, name: str):
    p = rd / name
    if not p.exists():
        return None
    try:
        df = pd.read_csv(p)
    except pd.errors.EmptyDataError:                 # e.g. a comparison file written when only one model existed
        return None
    return df if len(df) else None


# ---------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------
def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 7, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "legend.fontsize": 6.5})
    return plt


def finish(plt, fig, figdir: Path, name: str, synthetic: bool):
    """Tag synthetic figures, then save vector PDF + 300 dpi PNG."""
    if synthetic:
        fig.text(0.5, 0.997, SYNTH_TAG, color="#B3261E", fontsize=5.5, ha="center", va="top", weight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
    else:
        fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figdir / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def fig_pipeline(plt, figdir):
    from matplotlib.patches import FancyBboxPatch, Polygon
    fig, ax = plt.subplots(figsize=(W1, 4.9))
    ax.set_xlim(0, 10)
    ax.set_ylim(-1.7, 14)
    ax.axis("off")

    def box(cx, cy, w, h, text, fc="#F4F4F4", ls="-", fs=5.8):
        ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc=fc, ec="#333", lw=0.6, ls=ls))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs)

    def arrow(x0, y0, x1, y1, ls="-"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#333", ls=ls,
                                                                   shrinkA=0, shrinkB=0))

    box(5, 13, 8.8, 1.1, "Linked 12-lead ECG + laboratory potassium\n(nearest lab within a time window)")
    box(5, 11.3, 8.8, 1.1, "Quality screening; band-pass 0.5-40 Hz;\nresample to 250 Hz; 10 s")
    box(5, 9.6, 8.8, 1.1, "Single-lead input (Lead I or Lead II)\npatient-level train / calibration / test split")
    box(2.75, 7.6, 4.3, 1.3, "KaliNet\n(1D residual network)", fc="#DCEBF7")
    box(7.25, 7.6, 4.3, 1.3, "T-wave feature\nbaseline", fc="#DCEBF7")
    box(5, 5.7, 8.8, 1.1, "Split-conformal interval [lo, hi]\n(quantile from calibration split)", fc="#E8E1F0")
    for y0, y1 in ((12.45, 11.85), (10.75, 10.15)):
        arrow(5, y0, 5, y1)
    arrow(3.2, 9.05, 2.75, 8.25)
    arrow(6.8, 9.05, 7.25, 8.25)
    arrow(2.75, 6.95, 3.6, 6.25)
    arrow(7.25, 6.95, 6.4, 6.25)
    arrow(5, 5.15, 5, 4.75)
    ax.add_patch(Polygon([(5, 4.75), (8.3, 3.6), (5, 2.45), (1.7, 3.6)], closed=True, fc="#FFF3D6", ec="#333", lw=0.6))
    ax.text(5, 3.6, "interval contains 6.0\nor is too wide?", ha="center", va="center", fontsize=5.6)
    box(2.0, 0.9, 3.8, 1.4, "ACCEPT\nrange + severity\nclass", fc="#DDF0DD")
    box(8.0, 0.9, 3.8, 1.4, "ABSTAIN\n\"Uncertain: order\nvenous blood draw\"", fc="#F2D9F2")
    arrow(2.9, 3.0, 2.0, 1.65)
    arrow(7.1, 3.0, 8.0, 1.65)
    ax.text(1.7, 2.45, "no", fontsize=5.5, ha="right", va="center", style="italic")
    ax.text(8.3, 2.45, "yes", fontsize=5.5, ha="left", va="center", style="italic")
    box(5, -1.0, 8.8, 1.3, "Explainability on the trained model: Integrated Gradients,\nT-wave masking vs control, weight-randomization check",
        fc="white", ls="--", fs=5.4)
    finish(plt, fig, figdir, "fig1_pipeline", False)


def fig_performance(plt, figdir, long, leads, syn):
    fams = [f for f in ("gbm", "deep") if ((long.model == f"{f}_clf") | (long.model == f"{f}_reg")).any()]
    rows = [(f, l) for f in fams for l in leads]
    fig, axes = plt.subplots(1, 2, figsize=(W1, 0.9 + 0.26 * len(rows)), sharey=True)
    for ax, metric, suf in ((axes[0], "AUROC", "clf"), (axes[1], "MAE", "reg")):
        for y, (f, l) in enumerate(rows):
            s = long[(long.model == f"{f}_{suf}") & (long.lead_config == l) & (long.metric == metric)]
            if len(s):
                r = s.iloc[0]
                ax.errorbar(r.estimate, y, xerr=[[r.estimate - r.ci_lo], [r.ci_hi - r.estimate]], fmt=MK[l], color=COL[l],
                            ms=3.2, lw=0.8, capsize=1.5)
        ax.set_xlabel("AUROC (severe vs not)" if metric == "AUROC" else "MAE (mEq/L)")
        ax.grid(axis="x", lw=0.3, alpha=0.5)
    names = {"gbm": "T-wave baseline", "deep": "Deep model"}
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([f"{names[f]}, {LEAD_NAMES[l]}" for f, l in rows])
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    finish(plt, fig, figdir, "fig2_performance", syn)


def fig_paired(plt, figdir, rq1, rq4, leads, syn):
    items = []                                              # (label, group, auroc row, mae row)
    pick = lambda df, **kw: (lambda s: s.iloc[0] if len(s) else None)(  # noqa: E731
        df[np.logical_and.reduce([df[k] == v for k, v in kw.items()])])
    if rq1 is not None:
        for fam, nm in (("deep", "Deep"), ("gbm", "T-wave")):
            for a in ("I", "II"):
                items.append((f"{nm}: {LEAD_NAMES[a]} - 12-lead", 1,
                              pick(rq1, model=f"{fam}_clf", a=a, b="12lead", metric="AUROC"),
                              pick(rq1, model=f"{fam}_reg", a=a, b="12lead", metric="MAE")))
    if rq4 is not None:
        for l in leads:
            items.append((f"Deep - T-wave, {LEAD_NAMES[l]}", 4,
                          pick(rq4, lead_config=l, a="deep_clf", metric="AUROC"),
                          pick(rq4, lead_config=l, a="deep_reg", metric="MAE")))
    items = [it for it in items if it[2] is not None or it[3] is not None]
    if not items:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(W1, 0.9 + 0.24 * len(items)), sharey=True)
    for ax, k, xl in ((axes[0], 2, "Difference in\nAUROC"), (axes[1], 3, "Difference in\nMAE (mEq/L)")):
        for y, it in enumerate(items):
            r = it[k]
            if r is not None:
                c = "#0072B2" if it[1] == 1 else "#D55E00"
                ax.errorbar(r.difference_a_minus_b, y, xerr=[[r.difference_a_minus_b - r.ci_lo], [r.ci_hi - r.difference_a_minus_b]],
                            fmt="o", color=c, ms=3, lw=0.8, capsize=1.5)
        ax.axvline(0, color="#444", lw=0.6, ls="--")
        ax.set_xlabel(xl)
        ax.grid(axis="x", lw=0.3, alpha=0.5)
    axes[0].set_yticks(range(len(items)))
    axes[0].set_yticklabels([it[0] for it in items], fontsize=5.8)
    axes[0].set_ylim(len(items) - 0.5, -0.5)
    finish(plt, fig, figdir, "fig3_paired_differences", syn)
    return True


def fig_abstention(plt, figdir, ab, leads, syn):
    cols = [(m, l) for m in ("gbm_reg", "deep_reg") for l in leads if ((ab.model == m) & (ab.lead_config == l)).any()]
    if not cols:
        return False
    fig, ax = plt.subplots(figsize=(W1, 2.5))
    for x, (m, l) in enumerate(cols):
        v = ab[(ab.model == m) & (ab.lead_config == l)].set_index("metric")["estimate"]
        c, r, mi = (v[f"fraction_severe_{n}"] for n in ("caught", "referred", "missed"))
        ax.bar(x, c, color="#0072B2", label="caught" if x == 0 else None)
        ax.bar(x, r, bottom=c, color="#E69F00", label="referred for blood draw" if x == 0 else None)
        ax.bar(x, mi, bottom=c + r, color="#CC3311", label="missed" if x == 0 else None)
        w = v["fraction_severe_missed_without_abstention"]
        ax.plot([x - 0.4, x + 0.4], [1 - w, 1 - w], color="black", lw=0.9, ls="--",
                label="caught if never abstaining" if x == 0 else None)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{'T-wave' if m.startswith('gbm') else 'Deep'}\n{LEAD_NAMES[l]}" for m, l in cols], fontsize=5.8)
    ax.set_ylabel("Fraction of severe ECGs")
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=5.8)
    finish(plt, fig, figdir, "fig4_abstention", syn)
    return True


def fig_explain(plt, figdir, summ, leads, syn):
    fig, axes = plt.subplots(1, 2, figsize=(W1, 1.9))
    ls = [l for l in leads if (summ.lead_config == l).any()]
    for y, l in enumerate(ls):
        r = summ[summ.lead_config == l].iloc[0]
        axes[0].errorbar(r.share_mean, y, xerr=[[r.share_mean - r.share_ci_lo], [r.share_ci_hi - r.share_mean]], fmt=MK[l],
                         color=COL[l], ms=3.2, lw=0.8, capsize=1.5)
        axes[0].plot([r.chance], [y], marker="|", color="black", ms=8, ls="none")
        axes[1].errorbar(r.mask_diff_mean, y, xerr=[[r.mask_diff_mean - r.mask_diff_ci_lo], [r.mask_diff_ci_hi - r.mask_diff_mean]],
                         fmt=MK[l], color=COL[l], ms=3.2, lw=0.8, capsize=1.5)
    for ax in axes:
        ax.set_yticks(range(len(ls)))
        ax.set_ylim(len(ls) - 0.5, -0.5)
        ax.grid(axis="x", lw=0.3, alpha=0.5)
    axes[0].set_yticklabels([LEAD_NAMES[l] for l in ls])
    axes[1].set_yticklabels([])
    axes[0].set_xlabel("Attribution share in\nT-wave windows (| = chance)")
    axes[1].set_xlabel("Masking effect: T-wave\nminus control (mEq/L)")
    axes[1].axvline(0, color="#444", lw=0.6, ls="--")
    finish(plt, fig, figdir, "fig5_explainability", syn)


def fig_sanity(plt, figdir, san, leads, syn):
    fig, axes = plt.subplots(1, 2, figsize=(W1, 2.1))
    for l in leads:
        s = san[san.lead_config == l]
        if not len(s):
            continue
        x = range(len(s))
        axes[0].plot(x, s.rank_corr, marker=MK[l], color=COL[l], ms=3, lw=0.8, label=LEAD_NAMES[l])
        axes[1].plot(x, s.twave_share, marker=MK[l], color=COL[l], ms=3, lw=0.8)
        axes[1].plot(x, s.chance, color=COL[l], lw=0.5, ls=":")
    lv = [str(t).replace("randomized up to ", "") for t in san[san.lead_config == san.lead_config.iloc[0]].level]
    for ax in axes:
        ax.set_xticks(range(len(lv)))
        ax.set_xticklabels(["trained" if t.startswith("trained") else t for t in lv], rotation=60, ha="right", fontsize=5.5)
    axes[0].set_ylabel("Rank correlation with\ntrained-model attribution")
    axes[1].set_ylabel("T-wave attribution share\n(dotted = chance)")
    axes[0].legend(frameon=False, fontsize=5.5)
    finish(plt, fig, figdir, "fig6_randomization_check", syn)


# ---------------------------------------------------------------------------------------------
def methods_details(cfg) -> str:
    keep = ("project", "linking", "labels", "preprocessing", "quality", "twave", "splits", "features", "baseline",
            "deep", "conformal", "explain", "evaluation")
    dump = yaml.safe_dump({k: cfg[k] for k in keep if k in cfg}, sort_keys=False, default_flow_style=False)
    ver = {"python": platform.python_version()}
    for mod in ("numpy", "scipy", "pandas", "sklearn", "torch", "captum", "neurokit2", "matplotlib"):
        try:
            ver[mod] = __import__(mod).__version__
        except Exception:
            ver[mod] = "not installed"
    params = ""
    try:
        from kalisure.deep_model import build_model, count_parameters
        for n in (12, 1):
            params += f"- KaliNet with {n} input lead(s): {count_parameters(build_model(n, cfg['deep']['model'])):,} trainable parameters\n"
    except Exception:
        params = "- (PyTorch not available: parameter counts not computed)\n"
    return ("# Methods details (generated from config.yaml and the installed packages)\n\n"
            "Copy the relevant values into the paper's Method section; cite package versions.\n\n"
            f"## Environment\n" + "\n".join(f"- {k}: {v}" for k, v in ver.items()) + f"\n\n## Model size\n{params}\n"
            f"## Configuration\n```yaml\n{dump}```\n")


def key_numbers(long, ab, summ, n_cfg) -> dict:
    out = {}
    if long is not None:
        for _, r in long[long.metric.isin(["AUROC", "AUPRC", "Sens@90Spec", "MAE"])].iterrows():
            out[f"{r.lead_config}.{r.model}.{r.metric}"] = {"estimate": r.estimate, "ci_lo": r.ci_lo, "ci_hi": r.ci_hi}
    if ab is not None:
        for _, r in ab.iterrows():
            out[f"abstention.{r.lead_config}.{r.model}.{r.metric}"] = {"estimate": r.estimate, "ci_lo": r.ci_lo, "ci_hi": r.ci_hi}
    if summ is not None:
        for _, r in summ.iterrows():
            out[f"explain.{r.lead_config}"] = {k: (None if pd.isna(v) else float(v)) for k, v in r.items() if k != "lead_config"}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-sub", choices=["SYNTHETIC", "real"], default=None)
    ap.add_argument("--results-dir", default=None, help="explicit folder with the Stage 7/8 files (name decides SYNTHETIC)")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config()
    base = resolve_path(cfg["results"]["dir"])
    if args.results_dir:
        rd = Path(args.results_dir)
    else:
        sub = args.results_sub or ("real" if (base / "real" / "stage8_metrics_long.csv").exists() else "SYNTHETIC")
        rd = base / sub
    if not (rd / "stage8_metrics_long.csv").exists():
        sys.exit(f"{rd / 'stage8_metrics_long.csv'} not found. Run stage8_check.py first.")
    syn = is_synthetic_dir(rd)
    out = rd / "paper"
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    print(f"results folder: {rd}  ({'SYNTHETIC: figures are tagged, text uses [XX]' if syn else 'real'})")

    long, main_tab = read(rd, "stage8_metrics_long.csv"), read(rd, "stage8_main_table.csv")
    rq1, rq4, ab = read(rd, "stage8_rq1_paired.csv"), read(rd, "stage8_rq4_paired.csv"), read(rd, "stage8_rq2_abstention.csv")
    summ, san = read(rd, "stage7_summary.csv"), read(rd, "stage7_sanity.csv")
    leads = [l for l in ("12lead", "I", "II") if (long.lead_config == l).any()]
    for name, df in (("stage8_rq1_paired", rq1), ("stage8_rq4_paired", rq4), ("stage8_rq2_abstention", ab),
                     ("stage7_summary", summ), ("stage7_sanity", san)):
        if df is None:
            print(f"  (missing {name}.csv: the matching figure/text is skipped)")

    # ---- tables -------------------------------------------------------------------------------
    t1 = severity_table()
    t2 = main_results_table(long, leads)
    tex = [latex_table(t1, "Severity classes.", "tab:classes", False),
           latex_table(t2, "Test-set performance (estimate with 95\\% patient-level bootstrap CI).", "tab:main", syn)]
    md = ["# Tables for the paper\n", f"{SYNTH_TAG}\n" if syn else "", "## Table I. Severity classes\n", md_table(t1),
          "\n## Table II. Test-set performance (estimate, 95% patient-level bootstrap CI)\n", md_table(t2)]
    if ab is not None:
        wide = ab.assign(v=[f"{r.estimate:.3f} ({r.ci_lo:.3f} to {r.ci_hi:.3f})" for r in ab.itertuples()]).pivot(
            index=["lead_config", "model"], columns="metric", values="v").reset_index()
        t4 = wide[["lead_config", "model", "fraction_severe_caught", "fraction_severe_referred", "fraction_severe_missed",
                   "fraction_severe_missed_without_abstention", "abstention_rate", "coverage", "coverage_severe"]]
        t4.columns = ["Input", "Model", "Caught", "Referred", "Missed", "Missed without abstention", "Abstained (all ECGs)",
                      "Coverage", "Coverage (severe)"]
        t4["Input"] = t4["Input"].map(LEAD_NAMES)
        t4["Model"] = t4["Model"].map(MODEL_NAMES)
        md += ["\n## Table III. Abstention (fractions of severe ECGs unless stated)\n", md_table(t4)]
        tex.append(latex_table(t4, "Abstention results (fractions of severe ECGs unless stated).", "tab:abstain", syn))
    (out / "paper_tables.md").write_text("\n".join(md), encoding="utf-8")
    (out / "paper_tables.tex").write_text("\n\n".join(tex), encoding="utf-8")

    # ---- draft results text ---------------------------------------------------------------------
    def draft(mask: bool) -> str:
        parts = ["# Draft results text (generated; edit freely)\n", MASKED_BANNER if mask else (DRYRUN_BANNER if syn else ""),
                 "All results are on the held-out TEST patients; intervals are 95% patient-level bootstrap intervals "
                 "and cover test-patient sampling only.\n"]
        if rq1 is not None:
            parts += ["\n## RQ1: 12-lead versus Lead I and Lead II\n", *rq1_text(rq1, mask), "\n" + MULTIPLE_COMPARISONS]
        if rq4 is not None:
            parts += ["\n## RQ4: deep model versus T-wave feature baseline\n", *rq4_text(rq4, mask)]
        if ab is not None:
            parts += ["\n## RQ2: abstention\n", *rq2_text(ab, mask)]
        if summ is not None:
            parts += ["\n## RQ3: T-wave reliance\n", *rq3_text(summ, san, mask)]
        return "\n".join(parts) + "\n"

    if syn:
        (out / "results_draft.md").write_text(draft(True), encoding="utf-8")
        (out / "results_draft_SYNTHETIC_DRYRUN.md").write_text(draft(False), encoding="utf-8")
    else:
        (out / "results_draft.md").write_text(draft(False), encoding="utf-8")

    (out / "methods_details.md").write_text(methods_details(cfg), encoding="utf-8")
    (out / "paper_numbers.json").write_text(json.dumps({"synthetic": syn, "numbers": key_numbers(long, ab, summ, cfg)},
                                                       indent=1, default=float), encoding="utf-8")

    # ---- figures --------------------------------------------------------------------------------
    made = []
    if not args.no_figures:
        try:
            plt = setup_mpl()
        except ImportError:
            print("matplotlib not installed: figures skipped")
            plt = None
        if plt:
            fig_pipeline(plt, figdir)
            made.append("fig1_pipeline")
            fig_performance(plt, figdir, long, leads, syn)
            made.append("fig2_performance")
            if fig_paired(plt, figdir, rq1, rq4, leads, syn):
                made.append("fig3_paired_differences")
            if ab is not None and fig_abstention(plt, figdir, ab, leads, syn):
                made.append("fig4_abstention")
            if summ is not None:
                fig_explain(plt, figdir, summ, leads, syn)
                made.append("fig5_explainability")
            if san is not None:
                fig_sanity(plt, figdir, san, leads, syn)
                made.append("fig6_randomization_check")
    print(f"\nWrote to {out}:")
    for f in ("paper_tables.md", "paper_tables.tex", "results_draft.md", "methods_details.md", "paper_numbers.json"):
        print(f"  {f}")
    if syn:
        print("  results_draft_SYNTHETIC_DRYRUN.md   (dry run only: never paste into the paper)")
    for m in made:
        print(f"  figures/{m}.pdf / .png")
    print("Also see paper/limitations.md, paper/ethics_and_data_statement.md, paper/paper_outline.md")
    if syn:
        print("Reminder: these are SYNTHETIC results. Re-run Stages 1-8 on real data, then run this script again.")


if __name__ == "__main__":
    main()
