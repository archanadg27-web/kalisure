# Limitations (paper-ready; edit to match your final study)

Write these in the Discussion or a dedicated Limitations section. Items marked **[CHECK]** depend on what you
finally do; delete or reword them if they do not apply.

## Data and labels
1. **Single-lead signals are derived from 12-lead recordings.** Lead I and Lead II are taken from standard
   12-lead ECGs, recorded under clinical conditions. The results say nothing about signals from consumer or
   wearable devices, whose electrode placement, noise and filtering differ.
2. **One health system.** MIMIC-IV-ECG and MIMIC-IV come from a single academic centre. Performance and
   calibration may differ at other hospitals, on other ECG machines, and in other populations. No external
   validation was done. **[CHECK]**
3. **Label noise from the ECG-to-laboratory gap.** Each ECG is paired with the nearest laboratory potassium
   inside a time window (default +/- 2 h). Potassium can change within that window, especially during dialysis or
   treatment. ECG timestamps in the waveform subset may not be perfectly synchronised with clinical records,
   so the window is approximate.
4. **Cohort definition.** How CKD patients were identified (codes, eGFR, or both) affects who is included.
   Patients on dialysis may have large short-term potassium swings. **[CHECK]**
5. **Class imbalance and few severe cases.** Severe hyperkalemia (>= 6.0 mEq/L) is rare. The number of severe
   test patients limits statistical precision, and percentile bootstrap intervals are approximate with few severe
   patients. Report the number of severe patients next to every result.
6. **Medications and other conditions that change the ECG** (for example digoxin, antiarrhythmic drugs,
   ischaemia, hypocalcaemia, pacing, bundle-branch block) are not modelled and may confound T-wave morphology.
7. **The 6.0 mEq/L threshold** is a convention. Clinical risk also depends on the rate of rise, kidney function and
   other factors that the model does not see.

## Methods
8. **Conformal coverage is marginal, not conditional.** Split-conformal intervals have the stated coverage on
   average over test ECGs, assuming calibration and test data are exchangeable. Coverage among severe ECGs can be
   lower; we report it separately. Several ECGs from one patient are not independent, and a change of hospital or
   device breaks exchangeability.
9. **Constant-width intervals.** Absolute-residual intervals have the same width for every ECG, so the width rule
   acts as a global switch and the per-ECG signal is whether the interval contains 6.0. Locally adaptive
   (normalised) intervals could be better and were not tried.
10. **Abstention has a cost.** Referring uncertain cases for a venous blood draw lowers the number of missed severe
    cases but also refers many that were correctly flagged. The abstention rate and the share of severe cases referred
    must be read together with the miss rate.
11. **Fair comparison depends on tuning effort.** The T-wave baseline was tuned by patient-grouped cross-validation;
    the deep model was tuned only lightly. Say what each received. A better tuned deep model might differ.
12. **Bootstrap intervals cover test-patient sampling only.** They do not include training-set variability, random
    seeds, or the variability of the calibration set. Many paired comparisons were made and none is adjusted for
    multiplicity.
13. **T-wave delineation** relies on a wavelet-based detector with a flagged fallback window. Errors in delineation
    affect both the baseline features and the explainability analysis. Report the fallback fraction.

## Explainability
14. **Attribution methods are approximations.** Integrated Gradients depends on the baseline (an all-zero ECG here).
    Attributions scale with input amplitude, so after weight randomization a residual correlation remains.
15. **A high T-wave share or a large masking effect is evidence that the model uses the T-wave region, not proof of
    how it reaches its output or that its reasoning is clinically correct.** Flattening the T-wave also changes the
    signal in other ways; the control window addresses this only partly.

## Scope and use
16. **Pipeline development and testing used SYNTHETIC ECGs and simulated potassium values.** Those runs show only
    that the software works. No synthetic number is a finding. **[CHECK: delete if all reported results are real]**
17. **Research prototype.** KaliSure is a screening aid for research, not a diagnostic device. It has not been
    evaluated prospectively, in a clinical workflow, or for effects on patient outcomes, and it is not a substitute
    for laboratory testing.
18. **Subgroups.** Performance by age, sex, ethnicity, ECG machine and CKD stage was not analysed. Differences between
    groups may exist. **[CHECK]**
