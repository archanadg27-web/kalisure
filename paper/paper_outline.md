# Paper outline: where each Stage output goes

| Section | Content | Source file (in results/real/ and results/real/paper/) |
|---|---|---|
| Abstract | Four numbers: AUROC (deep, Lead II), severe cases referred/missed, T-wave share | paper_numbers.json |
| I. Introduction | Hyperkalemia in CKD, ECG signs, gaps: uncertainty, explainability, single lead | (your text) |
| II. Related work | ECG potassium estimation, selective prediction, conformal, attribution | (your references) |
| III. Data and problem | Cohort, linking window, severity classes, patient-level splits | Table I (severity classes); stage3_split_table.csv |
| IV. Method | Preprocessing, T-wave baseline, KaliNet, conformal + abstention, explainability | methods_details.md; Fig. 1 (pipeline) |
| V. Results | RQ1-RQ4 | Table II, Fig. 2-6, results_draft.md |
| VI. Discussion | What the results do and do not show | limitations.md |
| VII. Conclusion | Hedged summary | (your text) |
| Statements | Data, ethics, code | ethics_and_data_statement.md |

## Claims you may make (if the real results support them)
- "On a held-out set of test patients, the model reached AUROC X (95% CI ...) for severe hyperkalemia."
- "With abstention at alpha = 0.10, N% of severe test ECGs were referred and M% were missed."
- "The data are consistent with the model using the T-wave region."

## Claims you must not make
- Anything about exact potassium values, guarantees, replacing blood tests, or wearable readiness.
- "Significant", "proves", or "validated clinically" for anything evaluated on one dataset only.
- Any number from SYNTHETIC runs presented as a result.

## Before submitting
- Re-run Stages 1-8 on the real linked data; re-run stage10_paper_assets.py.
- Report the number of severe test PATIENTS next to every performance result.
- Report model size and training effort for both the deep model and the baseline.
- Consider checking the manuscript against a prediction-model reporting guideline such as TRIPOD+AI [verify the
  current version and requirements].
- Check the conference's own word limit, template and reference style; the call text did not fix them.
