"""Stage 10a: wording and table helpers for the paper (pure Python/pandas; unit-tested).

Honesty rules built into the sentences
  * Numbers come from the Stage 7/8 CSV files, never typed by hand.
  * For SYNTHETIC results the draft text is generated with placeholders ([XX]) instead of numbers: synthetic
    numbers must not be copy-pasted into a paper as findings. A separate DRY-RUN file shows the same sentences
    with the synthetic numbers and a warning banner, only so you can see how the final text will read.
  * A confidence interval is described by whether it includes 0 - never as "significant". Every paired
    comparison carries the reminder that with many comparisons some intervals will exclude 0 by chance.
  * Explainability evidence is worded as "consistent with" or "no clear evidence", never as proof.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SYNTH_TAG = "SYNTHETIC DATA: pipeline check, not a finding"
DRYRUN_BANNER = ("> **DRY RUN ON SYNTHETIC DATA.** The numbers below come from simulated ECGs and simulated potassium "
                 "labels. They are here only to show how the final text will read. Do NOT use them in the paper.\n")
MASKED_BANNER = ("> The numbers are replaced by [XX] because the results come from SYNTHETIC data. Re-run Stages 1-8 "
                 "on the real linked dataset, then run stage10_paper_assets.py again to fill them in.\n")
MULTIPLE_COMPARISONS = ("With many paired comparisons, some intervals will exclude 0 by chance alone; "
                        "none of these intervals is adjusted for multiplicity.")

LEAD_NAMES = {"12lead": "12-lead", "I": "Lead I", "II": "Lead II"}
MODEL_NAMES = {"deep_reg": "deep model (regression)", "deep_clf": "deep model (severe classifier)",
               "gbm_reg": "T-wave baseline (regression)", "gbm_clf": "T-wave baseline (severe classifier)",
               "ridge": "ridge regression", "mean_floor": "mean predictor"}


def is_synthetic_dir(path) -> bool:
    return Path(path).name.upper() == "SYNTHETIC"


def fmt_ci(est: float, lo: float, hi: float, d: int = 3) -> str:
    if not np.isfinite(est):
        return ""
    return f"{est:.{d}f} ({lo:.{d}f} to {hi:.{d}f})" if np.isfinite(lo) and np.isfinite(hi) else f"{est:.{d}f}"


def pct(x: float, mask: bool) -> str:
    return "[XX]%" if mask else f"{100 * x:.0f}%"


def num(x: float, mask: bool, d: int = 3, signed: bool = False) -> str:
    if mask:
        return "[XX]"
    return f"{x:+.{d}f}" if signed else f"{x:.{d}f}"


# ---------------------------------------------------------------------------------------------
# sentences
# ---------------------------------------------------------------------------------------------
def paired_sentence(metric: str, a: str, b: str, diff: float, lo: float, hi: float, mask: bool,
                    higher_is_better: bool = True) -> str:
    """One sentence about a paired difference a - b with its 95% bootstrap interval."""
    head = (f"{a} minus {b} in {metric} was {num(diff, mask, signed=True)} "
            f"(95% CI {num(lo, mask, signed=True)} to {num(hi, mask, signed=True)}); ")
    if mask:
        return head + "[state whether the interval includes 0]."
    if lo <= 0 <= hi:
        return head + "the interval includes 0, so these data do not show a difference."
    better = (diff > 0) == higher_is_better
    return head + f"the interval excludes 0, with {a} {'better' if better else 'worse'} on this metric in this test sample."


def rq1_text(rq1: pd.DataFrame, mask: bool) -> list[str]:
    """RQ1: 12-lead vs Lead I vs Lead II. AUROC from the classifiers, MAE from the regressors."""
    lines = []
    for model, metric, hib in (("deep_clf", "AUROC", True), ("gbm_clf", "AUROC", True),
                               ("deep_reg", "MAE", False), ("gbm_reg", "MAE", False)):
        sub = rq1[(rq1["model"] == model) & (rq1["metric"] == metric)]
        for r in sub.itertuples():
            lines.append("- " + MODEL_NAMES[model] + ": " + paired_sentence(
                metric, LEAD_NAMES.get(r.a, r.a), LEAD_NAMES.get(r.b, r.b), r.difference_a_minus_b, r.ci_lo, r.ci_hi,
                mask, hib))
    return lines


def rq4_text(rq4: pd.DataFrame, mask: bool) -> list[str]:
    lines = []
    for metric, a, hib in (("AUROC", "deep_clf", True), ("MAE", "deep_reg", False)):
        sub = rq4[(rq4["a"] == a) & (rq4["metric"] == metric)]
        for r in sub.itertuples():
            lines.append(f"- {LEAD_NAMES.get(r.lead_config, r.lead_config)}: " + paired_sentence(
                metric, "deep model", "T-wave baseline", r.difference_a_minus_b, r.ci_lo, r.ci_hi, mask, hib))
    return lines


def rq2_text(ab: pd.DataFrame, mask: bool) -> list[str]:
    lines = []
    for (lead, model), g in ab.groupby(["lead_config", "model"], sort=False):
        v = g.set_index("metric")
        alpha = float(g["alpha"].iloc[0])

        def p(name):
            return pct(float(v.loc[name, "estimate"]), mask)

        lines.append(
            f"- {LEAD_NAMES.get(lead, lead)}, {MODEL_NAMES.get(model, model)}, alpha = {alpha:g}: of severe ECGs, "
            f"{p('fraction_severe_caught')} were caught, {p('fraction_severe_referred')} were referred for a venous blood draw "
            f"and {p('fraction_severe_missed')} were missed; without abstention {p('fraction_severe_missed_without_abstention')} "
            f"would have been missed. The system abstained on {p('abstention_rate')} of all test ECGs. "
            f"Empirical coverage was {p('coverage')} overall and {p('coverage_severe')} among severe ECGs "
            f"(nominal {100 * (1 - alpha):.0f}%).")
    return lines


def rq3_text(summary: pd.DataFrame, sanity: pd.DataFrame | None, mask: bool) -> list[str]:
    lines = []
    for r in summary.itertuples():
        lead = LEAD_NAMES.get(r.lead_config, r.lead_config)
        if mask:
            verdict = "[state whether the evidence is consistent with reliance on the T-wave region]"
        else:
            supportive = r.ratio_ci_lo > 1 and r.mask_diff_ci_lo > 0
            verdict = ("Together this is consistent with the model using the T-wave region, which is not proof "
                       "of how it reaches its output." if supportive else
                       "These data show no clear evidence that the model relies on the T-wave region.")
        lines.append(
            f"- {lead}: {pct(r.share_mean, mask)} of Integrated Gradients attribution fell inside T-wave windows that cover "
            f"{pct(r.chance, mask)} of the recording (ratio {num(r.ratio_mean, mask, 2)}, 95% CI "
            f"{num(r.ratio_ci_lo, mask, 2)} to {num(r.ratio_ci_hi, mask, 2)}). Flattening the T-wave changed the potassium "
            f"estimate by {num(r.mask_mean_abs_change_twave, mask)} mEq/L on average, against "
            f"{num(r.mask_mean_abs_change_control, mask)} for a same-size control window (difference "
            f"{num(r.mask_diff_mean, mask, signed=True)}, 95% CI {num(r.mask_diff_ci_lo, mask, signed=True)} to "
            f"{num(r.mask_diff_ci_hi, mask, signed=True)}). {verdict}")
        if sanity is not None and len(sanity):
            s = sanity[sanity["lead_config"] == r.lead_config]
            if len(s) > 1:
                last = s.iloc[-1]
                lines.append(
                    f"  - Weight-randomization check ({LEAD_NAMES.get(r.lead_config, r.lead_config)}): with all layers "
                    f"re-initialised the rank correlation with the trained model's attributions was {num(last.rank_corr, mask, 2)} "
                    f"and the T-wave share {pct(last.twave_share, mask)} (chance {pct(last.chance, mask)}). "
                    "Attributions scale with input amplitude, so a residual correlation is expected and is reported.")
    return lines


# ---------------------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------------------
def tex_escape(s) -> str:
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), (">=", r"$\geq$")):
        s = s.replace(a, b)
    return s


def latex_table(df: pd.DataFrame, caption: str, label: str, synthetic: bool = False) -> str:
    cap = (f"{SYNTH_TAG}. " if synthetic else "") + caption
    cols = "l" * 1 + "c" * (len(df.columns) - 1)
    out = ["\\begin{table}[t]", "\\centering", f"\\caption{{{tex_escape(cap)}}}", f"\\label{{{label}}}",
           "\\footnotesize", f"\\begin{{tabular}}{{{cols}}}", "\\hline",
           " & ".join(tex_escape(c) for c in df.columns) + " \\\\", "\\hline"]
    for _, r in df.iterrows():
        out.append(" & ".join(tex_escape(v) for v in r) + " \\\\")
    out += ["\\hline", "\\end{tabular}", "\\end{table}"]
    return "\n".join(out)


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r) + " |")
    return "\n".join(lines)


def severity_table() -> pd.DataFrame:
    return pd.DataFrame({"Class": ["Low", "Usual range", "Raised", "Severe"],
                         "Potassium (mEq/L)": ["< 3.5", "3.5 to 5.0", "> 5.0 to < 6.0", ">= 6.0"]})


def main_results_table(long: pd.DataFrame, leads=("12lead", "I", "II"),
                       models=("gbm_clf", "deep_clf", "gbm_reg", "deep_reg")) -> pd.DataFrame:
    """Rows = (input, model); columns = AUROC, AUPRC, Sens@90Spec, MAE with 95% CI."""
    rows = []
    for lead in leads:
        for m in models:
            g = long[(long["lead_config"] == lead) & (long["model"] == m)].set_index("metric")
            if not len(g):
                continue
            row = {"Input": LEAD_NAMES.get(lead, lead), "Model": MODEL_NAMES.get(m, m)}
            for metric, col in (("AUROC", "AUROC"), ("AUPRC", "AUPRC"), ("Sens@90Spec", "Sens. at 90% spec."), ("MAE", "MAE (mEq/L)")):
                row[col] = fmt_ci(*g.loc[metric, ["estimate", "ci_lo", "ci_hi"]].to_numpy(float), 3) if metric in g.index else ""
            rows.append(row)
    return pd.DataFrame(rows)
