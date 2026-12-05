"""Tests for Stage 10: honest wording, masking of synthetic numbers, tags on synthetic figures, no banned phrases."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kalisure.paper import (SYNTH_TAG, is_synthetic_dir, latex_table, main_results_table, paired_sentence, rq2_text,
                            rq3_text, tex_escape)

ROOT = Path(__file__).resolve().parents[1]
BANNED = ["exact potassium", "guarantee", "replaces blood test", "replace blood test", "wearable-ready",
          "wearable ready", "significant", "proves", "prove that"]


def test_paired_sentence_wording_for_each_case():
    inc = paired_sentence("AUROC", "Lead I", "12-lead", -0.002, -0.008, 0.004, False)
    assert "includes 0" in inc and "do not show a difference" in inc
    exc = paired_sentence("MAE", "deep", "baseline", 0.02, 0.005, 0.04, False, higher_is_better=False)
    assert "excludes 0" in exc and "worse" in exc                     # higher MAE is worse
    exc2 = paired_sentence("AUROC", "a", "b", 0.02, 0.01, 0.03, False, higher_is_better=True)
    assert "better" in exc2
    for s in (inc, exc, exc2):
        assert "significant" not in s.lower()


def test_masked_sentences_contain_no_numbers():
    s = paired_sentence("AUROC", "Lead I", "12-lead", -0.0123, -0.0456, 0.0789, True)
    assert "[XX]" in s and "0.0123" not in s and "0.0456" not in s and "[state whether" in s


def _fixture(tmp: Path, name: str):
    d = tmp / name
    d.mkdir()
    leads = ["12lead", "I", "II"]
    rows = []
    for l in leads:
        for m in ("gbm_clf", "deep_clf", "gbm_reg", "deep_reg"):
            for metric in ("AUROC", "AUPRC", "Sens@90Spec"):
                rows.append((m, metric, 0.9, 0.85, 0.95, 100, l))
            rows.append((m, "MAE", 0.2, 0.15, 0.25, 100, l))
    pd.DataFrame(rows, columns=["model", "metric", "estimate", "ci_lo", "ci_hi", "n_valid_resamples", "lead_config"]).to_csv(
        d / "stage8_metrics_long.csv", index=False)
    r1 = []
    for model, metric in (("deep_clf", "AUROC"), ("gbm_clf", "AUROC"), ("deep_reg", "MAE"), ("gbm_reg", "MAE")):
        for a, b in (("I", "12lead"), ("II", "12lead"), ("I", "II")):
            r1.append((model, a, b, metric, 0.001, -0.004, 0.006, False))
    pd.DataFrame(r1, columns=["model", "a", "b", "metric", "difference_a_minus_b", "ci_lo", "ci_hi", "excludes_zero"]).to_csv(
        d / "stage8_rq1_paired.csv", index=False)
    r4 = []
    for l in leads:
        for a, b, metric in (("deep_clf", "gbm_clf", "AUROC"), ("deep_reg", "gbm_reg", "MAE")):
            r4.append((l, a, b, metric, -0.001, -0.005, 0.003, False))
    pd.DataFrame(r4, columns=["lead_config", "a", "b", "metric", "difference_a_minus_b", "ci_lo", "ci_hi", "excludes_zero"]).to_csv(
        d / "stage8_rq4_paired.csv", index=False)
    ab = []
    for l in leads:
        for m in ("gbm_reg", "deep_reg"):
            for k, v in (("fraction_severe_caught", .6), ("fraction_severe_referred", .4), ("fraction_severe_missed", 0.0),
                         ("fraction_severe_missed_without_abstention", .2), ("sensitivity_after_abstention", 1.0),
                         ("abstention_rate", .1), ("coverage", .9), ("coverage_severe", .8)):
                ab.append((l, m, 0.1, 0.3, k, v, max(v - .1, 0), min(v + .1, 1)))
    pd.DataFrame(ab, columns=["lead_config", "model", "alpha", "q", "metric", "estimate", "ci_lo", "ci_hi"]).to_csv(
        d / "stage8_rq2_abstention.csv", index=False)
    sm = [dict(lead_config=l, n_ecgs=100, n_severe=31, share_mean=.26, share_ci_lo=.25, share_ci_hi=.28, chance=.19,
               ratio_mean=1.4, ratio_ci_lo=1.3, ratio_ci_hi=1.5, share_severe_only=.2, mask_n=97,
               mask_mean_abs_change_twave=.8, mask_mean_abs_change_control=.04, mask_ratio=20, mask_frac_twave_larger=.9,
               mask_wilcoxon_p=1e-9, mask_diff_mean=.75, mask_diff_ci_lo=.6, mask_diff_ci_hi=.9, mae_before=.2,
               mae_after_twave_mask=.9, ig_median_abs_delta=.02) for l in leads]
    pd.DataFrame(sm).to_csv(d / "stage7_summary.csv", index=False)
    sn = []
    for l in leads:
        for lvl, c, s in (("trained model", 1, .26), ("randomized up to head", .5, .16), ("randomized up to stem", .3, .17)):
            sn.append((l, lvl, c, s, .19))
    pd.DataFrame(sn, columns=["lead_config", "level", "rank_corr", "twave_share", "chance"]).to_csv(d / "stage7_sanity.csv", index=False)
    return d


@pytest.mark.parametrize("name,synthetic", [("SYNTHETIC", True), ("real", False)])
def test_script_end_to_end_on_fixture_files(tmp_path, name, synthetic):
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import stage10_paper_assets as s10
    d = _fixture(tmp_path, name)
    s10.main(["--results-dir", str(d)])
    out = d / "paper"
    for f in ("paper_tables.md", "paper_tables.tex", "results_draft.md", "methods_details.md", "paper_numbers.json",
              "figures/fig1_pipeline.pdf", "figures/fig2_performance.png", "figures/fig3_paired_differences.png",
              "figures/fig4_abstention.png", "figures/fig5_explainability.png", "figures/fig6_randomization_check.png"):
        assert (out / f).exists(), f
    draft = (out / "results_draft.md").read_text(encoding="utf-8")
    dry = out / "results_draft_SYNTHETIC_DRYRUN.md"
    tables = (out / "paper_tables.tex").read_text(encoding="utf-8")
    if synthetic:
        assert "[XX]" in draft and "0.001" not in draft                # no synthetic numbers in the draft
        assert dry.exists() and "DRY RUN ON SYNTHETIC" in dry.read_text(encoding="utf-8")
        assert tex_escape(SYNTH_TAG) in tables                          # tables are labelled too
    else:
        assert "[XX]" not in draft and not dry.exists()
        assert SYNTH_TAG not in tables
    for f in (draft, (out / "paper_tables.md").read_text(encoding="utf-8")):
        for phrase in BANNED:
            assert phrase not in f.lower(), phrase


def test_missing_optional_files_are_skipped_not_fatal(tmp_path):
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import stage10_paper_assets as s10
    d = _fixture(tmp_path, "SYNTHETIC")
    for f in ("stage7_summary.csv", "stage7_sanity.csv", "stage8_rq4_paired.csv"):
        (d / f).unlink()
    s10.main(["--results-dir", str(d), "--no-figures"])
    assert (d / "paper" / "results_draft.md").exists()
    with pytest.raises(SystemExit):
        s10.main(["--results-dir", str(tmp_path / "nowhere")])


def test_rq3_wording_is_hedged_when_unmasked(tmp_path):
    d = _fixture(tmp_path, "real")
    text = "\n".join(rq3_text(pd.read_csv(d / "stage7_summary.csv"), pd.read_csv(d / "stage7_sanity.csv"), False))
    assert "consistent with" in text and "not proof" in text
    weak = pd.read_csv(d / "stage7_summary.csv")
    weak["ratio_ci_lo"] = 0.9
    assert "no clear evidence" in "\n".join(rq3_text(weak, None, False))


def test_rq2_text_reports_nominal_coverage_and_misses(tmp_path):
    d = _fixture(tmp_path, "real")
    t = "\n".join(rq2_text(pd.read_csv(d / "stage8_rq2_abstention.csv"), False))
    assert "nominal 90%" in t and "were missed" in t and "without abstention 20% would have been missed" in t


def test_main_table_and_latex_escaping(tmp_path):
    d = _fixture(tmp_path, "real")
    t = main_results_table(pd.read_csv(d / "stage8_metrics_long.csv"))
    assert list(t.columns)[:2] == ["Input", "Model"] and len(t) == 12
    tex = latex_table(pd.DataFrame({"a_b": ["50% & more"]}), "cap", "tab:x")
    assert r"a\_b" in tex and r"50\% \& more" in tex
    assert is_synthetic_dir("results/SYNTHETIC") and not is_synthetic_dir("results/real")


def test_static_paper_documents_contain_no_overclaiming_phrases():
    for rel in ("paper/limitations.md", "paper/ethics_and_data_statement.md", "kalisure/paper.py"):
        text = (ROOT / rel).read_text(encoding="utf-8").lower()
        for phrase in ("exact potassium", "replaces blood test", "wearable-ready", "wearable ready"):
            assert phrase not in text, f"{rel}: {phrase}"
    lim = (ROOT / "paper/limitations.md").read_text(encoding="utf-8").lower()
    for must in ("12-lead", "conformal coverage is marginal", "synthetic", "not a diagnostic device", "exchangeab"):
        assert must in lim
