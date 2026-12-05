# KaliSure

**An explainable, uncertainty-aware single-lead ECG triage framework for hyperkalemia screening in chronic kidney disease (CKD).**
Software-only research prototype for WCA 2026 (Heart of AI: Responsible AI, Trust, Clinician-in-the-Loop).

> KaliSure is a **screening aid, not a diagnosis**. It works on **single-lead signals derived from 12-lead ECGs**.
> It does not replace blood tests: uncertain cases are referred for a venous blood draw.

## Research questions
| RQ | Question | Stage |
|----|----------|-------|
| RQ1 | How much performance is lost going from 12-lead to Lead I / Lead II? | 8 |
| RQ2 | Does conformal abstention improve safety (severe cases referred vs missed)? | 6 |
| RQ3 | Does the model rely on the T-wave? (masking test, attribution share) | 7 |
| RQ4 | Does a deep model beat a simple T-wave feature baseline? | 4, 5 |

## Data policy (read this first)
| Source | ECGs | Potassium labels | Use for |
|--------|------|------------------|---------|
| `synthetic` | simulated | **simulated** | tests, public demo |
| `ptbxl` | real, open-access | **simulated, independent of the ECG** | testing file reading/preprocessing on real waveforms |
| `mimic` | real, restricted | real lab values | the actual study (stub until you have access) |

* Results from `synthetic`/`ptbxl` are **pipeline tests, never findings**. They are written to `results/SYNTHETIC/`; real-data results go to `results/real/` (git-ignored). Every script prints a provenance banner.
* PTB-XL potassium is random noise relative to the ECG, so **no model can learn it** - that is expected. Only the fully synthetic ECGs contain a (made-up) T-wave/potassium link, so only they let Stages 4-9 show something learning.
* **No real patient data in the repo, the app or the demo.** `data/raw/`, `data/processed/` and `results/real/` are git-ignored, and `utils.assert_demo_safe()` blocks the dashboard from loading a dataset flagged as real patient data.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # torch: use the build for your machine
pytest -q                                              # should pass
```

## Stage 1: run it
```bash
python scripts/stage1_check.py                  # synthetic (default)
python scripts/stage1_check.py --plot           # + interactive 12-lead HTML (needs plotly)
python scripts/stage1_check.py --source ptbxl   # after downloading PTB-XL
```
Expected output: provenance banner, linking yield, potassium summary, the four severity-class counts, shape of one example ECG `(5000, 12)`, and `results/SYNTHETIC/stage1_metadata_head.csv`.

## Stage 2: run it
```bash
pip install neurokit2 plotly                 # if not already installed
python -m pytest -q                          # expect: 51 passed (2 more skipped only if neurokit2 is missing)
python scripts/stage2_check.py               # screening + cleaning + neurokit2 T-wave check (about 25 s first time, cached after)
start results\SYNTHETIC\stage2_twave_example.html     # Windows; green = neurokit2 window, orange = fallback
```
What each part does:
* `preprocessing.py` - zero-phase 0.5-40 Hz band-pass, resample to 250 Hz, fixed 10 s length, lead selection (`12lead`, `I`, `II`).
* `quality.py` - screens each ECG ONCE on all 12 leads (flat, extreme, noisy, irregular beats, too few beats, heart rate), so 12-lead, Lead I and Lead II are compared on the same ECGs.
* `twave.py` - neurokit2 T-wave onset/peak/offset per beat, validated; beats that fail get a rough fallback window and are flagged (`from_fallback`). Always report the fallback share.
* `pipeline.py` - runs everything over a dataset and caches the result in `data/processed/` (git-ignored; the cache key changes whenever data or settings change).

Things to know:
* All thresholds in the `quality:` and `twave:` blocks of `config.yaml` are **placeholders tuned on synthetic ECGs**. Re-check them on real ECGs by looking at which ones get rejected, and report the final values.
* On synthetic data nothing is rejected (100% pass), so the rejection paths are only exercised by the unit tests.
* The 40 Hz low-pass cuts 50 Hz mains by ~87% and 60 Hz by ~93%, not completely.
* The R-peak finder uses a 10-25 Hz band, not the textbook 5-15 Hz: tall "tented" T-waves were counted as heartbeats with the textbook band.

## Stage 3: run it
```bash
python -m pytest -q                          # expect: 63 passed
python scripts/stage3_check.py               # makes splits, proves no leakage, prints the split table
```
Outputs: `results/SYNTHETIC/splits.csv` (ecg_id, patient_id, split; later stages read it) and `stage3_split_table.csv`.

How it works (`kalisure/splits.py`):
* Splits are by **patient** (default 60/20/20 of patients into train/calibration/test), seeded and deterministic.
* Patients are grouped by their **worst severity class** before splitting, so each split gets some severe patients.
* The split is made on all linked ECGs **before** quality screening, so screening can never influence who lands where.
* `check_no_patient_leakage()` recomputes from the table that every patient is in exactly one split, every ECG appears once, no split is empty, and the ECGs match the metadata. Tests prove it catches a deliberately leaky split and the naive ECG-level split.
* Calibration is patient-disjoint from training and test, because conformal coverage (Stage 6) needs the calibration data to be exchangeable with new patients.

Caveat: with the default synthetic size there are only ~30 severe ECGs per evaluation split. Fine for testing the pipeline, but sensitivity estimates (RQ2) will be noisy. For real data, plan how many severe cases you will have *before* trusting the numbers.

## Stage 4: run it
```bash
python -m pytest -q                              # expect: 78 passed
python scripts/stage4_check.py --n-jobs 4        # REAL neurokit2 T-wave detection (slow the first time, then cached)
```
Optional, for a quick look without neurokit2 (pipeline test modes, NOT the baseline you report):
```bash
python scripts/stage4_check.py --twave-source ground-truth   # synthetic only
python scripts/stage4_check.py --twave-source fallback       # rough windows only
```
Outputs: `results/SYNTHETIC/stage4_baseline_results_<source>.csv` and `stage4_feature_importance_<source>.csv`.

What it does:
* `features.py` - 12 features per lead (T amplitude/area/width/slopes/rise fraction, QT, QTc, R amplitude, T/R ratio, heart rate), median over beats. Lead I features use only Lead I, Lead II only Lead II; the other 10 leads are measured inside windows found on Lead II. So the **12-lead baseline keeps every lead's features separate (not averaged)** - averaging would throw away exactly what 12 leads add and exaggerate the Lead I/II comparison in RQ1.
* `baseline.py` - mean-predictor floor, ridge regression, gradient-boosting regression (potassium) and gradient-boosting classifier (severe >= 6.0). Trained on the train split only; gbm settings chosen by patient-grouped cross-validation inside train. Probabilities are not calibrated on purpose (AUROC/AUPRC/sensitivity-at-specificity only need the ranking).

Things to know:
* On synthetic data the baseline is very strong because we built the T-wave/potassium link ourselves. **Do not read anything about RQ4 from synthetic results.** The deep model cannot meaningfully "beat" a baseline that is already near the label noise.
* The `ground-truth` test mode uses fixed +/-100 ms windows. My first version used the generator's true window width, which encodes potassium by construction and leaked the label (t_width became a perfect predictor); that is fixed.
* A feature column that is empty in the training data (e.g. QT if no QRS onsets are found) is dropped automatically, with the same mask applied to test data.
* All thresholds and the PR-segment baseline window (-100..-60 ms before R) are first guesses; check them on real ECGs.

## Stage 5: run it
```bash
python -m pytest -q                               # expect about 98 passed (the 13 new PyTorch tests run on your machine)
python scripts/stage5_check.py --quick            # smoke test: 3 epochs per lead configuration
python scripts/stage5_check.py                    # full training: 12-lead, Lead I, Lead II
python scripts/stage5_check.py --attention pool   # optional attention pooling
python scripts/stage5_check.py --device cuda      # on a GPU (free Colab / Kaggle)
```
Outputs in `results/SYNTHETIC/`: `stage5_deep_results_*.csv`, `stage5_history_*.csv` (learning curves), `stage5_test_predictions_*.csv`, and `checkpoints/deep_*.pt` (Stages 6-7 load these).

How it works:
* `deep_data.py` (NumPy only) - lead selection, per-lead scaling, potassium scaling. Scaler statistics are fitted on the **fitting** patients only.
* `deep_model.py` - 1D residual network, ~0.4 M parameters, two outputs: potassium and a severe (>= 6.0) logit. `attention: pool` swaps average+max pooling for learned attention pooling.
* `deep_train.py` - AdamW, gradient clipping, light augmentation, Huber + weighted BCE loss, **early stopping on a validation set carved out of the TRAIN patients** (never the calibration or test split), best weights restored. One seed controls initialisation, batch order and augmentation.

Things to know:
* **Calibration data is not used for early stopping.** Conformal prediction (Stage 6) needs calibration ECGs the model never touched.
* On a CPU, two runs with the same seed give identical weights (tested). On a GPU, tiny differences can remain; say so in the paper.
* Attention weights show where the model looks, not what drives its prediction. Stage 7 uses Integrated Gradients.
* The deep model is trained once per lead configuration with its own early stopping. Give the baseline and the deep model the same tuning effort and report how each was tuned (RQ4).
* The PyTorch code and its tests were written without being able to run PyTorch in the authoring environment; your first runs are the real test.

## Project layout
```
config.yaml              all settings (data source, linking window, thresholds, seed)
kalisure/
  utils.py               config, seeding, severity classes, results-folder + demo guards
  preprocessing.py       filtering, resampling, lead selection
  quality.py             signal-quality screening + R-peak finder
  twave.py               T-wave windows (neurokit2) with validation + fallback
  pipeline.py            screen + clean a whole dataset, with cache
  splits.py              patient-level train/calibration/test split + leakage check
  features.py            per-lead T-wave features (amplitude, slopes, width, QT, ...)
  baseline.py            ridge / gradient-boosting baselines, patient-grouped tuning
  deep_data.py           array prep + scalers for the deep model (NumPy only)
  deep_model.py          1D residual network (PyTorch)
  deep_train.py          training loop, early stopping, checkpoints (PyTorch)
  data/
    base.py              ECGDataset interface (the swappable part)
    linking.py           link_ecg_to_potassium(): nearest lab within a time window
    synthetic.py         simulated potassium + cartoon 12-lead ECGs (with ground-truth T-wave windows)
    ptbxl.py             real PTB-XL ECGs + simulated potassium
    mimic.py             MIMIC-IV-ECG STUB with a checklist of what to implement
scripts/stage1_check.py  smoke test for the data layer
scripts/stage2_check.py  screening + T-wave detection report
scripts/stage3_check.py  patient-level splits + leakage proof
scripts/stage4_check.py  T-wave feature baseline, train/test report
scripts/stage5_check.py  deep model training + test report
tests/                   pytest unit tests
```

## Swapping in MIMIC-IV-ECG later
Implement `MIMICIVECGDataset._build_metadata` and `load_signal` (steps are in `kalisure/data/mimic.py`), set `data.source: mimic`. Every later stage reads only the `ECGDataset` interface, so nothing else changes.

## Assumptions and things YOU must verify
1. **Access and terms:** MIMIC-IV and MIMIC-IV-ECG need credentialed PhysioNet access, training and a data use agreement. Read the DUA on how data may be processed and shared (including use with online AI tools) before putting real records anywhere. I haven't checked current terms.
2. **Lab item IDs and units:** `potassium_itemids: [50971, 50822]` is from my memory of MIMIC-IV. Confirm in `d_labitems` that they are potassium in mEq/L, and decide whether serum and whole-blood (blood-gas) values may be mixed.
3. **Linking window (default ±2 h):** a scientific choice, not a standard. Potassium changes quickly (dialysis, medication), so report yield and run a sensitivity analysis (e.g. 1 h / 2 h / 6 h).
4. **CKD definition:** diagnosis codes (ICD-10 `N18*`, ICD-9 `585*`) don't give stage or timing. Define and justify your cohort.
5. **Hemolysis / spurious potassium:** hemolysed samples read falsely high. Decide how to handle and list it as a limitation.
6. **PTB-XL licence/version:** I believe it is open access under a CC BY licence; confirm on its PhysioNet page and cite it.
7. **Synthetic ECG physiology** (taller, narrower T-wave at high K; flatter T plus U-wave at low K) is a cartoon I made up for testing. It is not evidence about real ECGs.

## Status
- [x] Stage 1 - setup, data-loader interface, linking
- [x] Stage 2 - preprocessing (neurokit2 part verified only on your machine, see above)
- [x] Stage 3 - patient-level splits + leakage check
- [x] Stage 4 - T-wave feature baseline (neurokit2 run verified only on your machine)
- [x] Stage 5 - deep model (needs your first PyTorch run to confirm)
- [ ] Stages 6-10

## Stage 6 - conformal abstention

    python -m pytest -q                                    # expect 93 passed (96 with PyTorch)
    python scripts/stage6_check.py --leads II I 12lead     # T-wave gradient-boosting model + conformal intervals
    python scripts/stage6_check.py --model deep --leads II # after stage5_check, uses the deep checkpoint

Reports, on the TEST split: coverage (overall and severe-only), mean interval width, abstention rate, and for
severe ECGs how many were caught, referred ("Uncertain: order venous blood draw") or missed.
Coverage is marginal, not guaranteed for the severe class; synthetic numbers are not findings.

Correction to the Stage 1 notes: MIMIC-IV-ECG v1.0 is openly accessible; the MIMIC-IV laboratory (potassium)
tables still need PhysioNet credentialing. ECG timestamps may not be perfectly synchronized with lab times.

## Stage 7 - explainability

    pip install captum                                     # PyTorch is already installed
    python -m pytest -q                                    # expect ~113 passed (PyTorch + Captum tests included)
    python scripts/stage7_check.py --leads II --n-ecgs 40 --n-steps 16 --n-sanity 10   # quick smoke test
    python scripts/stage7_check.py --leads II I 12lead     # full run (needs stage5_check.py checkpoints)

Reports on a sample of TEST ECGs: share of Integrated-Gradients attribution inside the T-wave windows versus
chance (window fraction); change in the prediction when the T-wave is flattened versus a same-size control window
away from T and QRS; and a cascading weight-randomization check (attributions should degrade as layers are
re-initialised). Confidence intervals resample patients. Evidence of T-wave reliance is not proof of correctness.

## Stage 8 - evaluation

    python -m pytest -q                                    # expect ~132 passed
    python scripts/stage8_check.py --n-boot 200            # quick check
    python scripts/stage8_check.py                         # full: 1000 patient-level bootstrap resamples

Needs the Stage 5 checkpoints in results/<SYNTHETIC|real>/checkpoints (copy the whole results folder if you
unzipped into a new folder). The first run extracts T-wave features with neurokit2 (cached afterwards; copy
data/processed too to skip it). Writes tables (CSV + stage8_tables.md) and IEEE-width figures (PNG + PDF).
All models share the same patient resamples, so 12-lead vs Lead I/II (RQ1) and deep vs T-wave baseline (RQ4) are
PAIRED differences. Intervals cover test-patient sampling only. Synthetic results are not findings.

## Stage 9 - dashboard (simulated data only)

    python -m pytest -q                                    # expect ~137 passed
    python scripts/stage9_build_demo.py --lead II          # needs stage5 checkpoint + stage7 attributions for II
    streamlit run app/streamlit_app.py                     # opens in the browser

Left: single-lead ECG with T-wave windows and Integrated-Gradients highlight. Centre: potassium range, severity
badge, "screening aid, not a diagnosis". Right: accepted vs abstained. Presets: confident correct, abstained,
failure (chosen by explicit rules in kalisure/demo.py; they illustrate behaviour, they are not an evaluation).
The app reads a prebuilt bundle (demo/*.npz), runs no model, and refuses a bundle that is not marked as simulated
labels with no real patient data. Never build the demo from MIMIC data.

## Stage 10 - paper support

    python -m pytest -q                                    # expect ~152 passed
    python scripts/stage10_paper_assets.py                 # uses results/real if present, else results/SYNTHETIC

Reads the Stage 7/8 CSV files and writes results/<SYNTHETIC|real>/paper/: six IEEE-width figures (PDF + PNG), tables
(Markdown + LaTeX), a draft results text per research question, methods details (config + package versions + model
size) and key numbers. For SYNTHETIC results every data figure is tagged, and the draft text uses [XX] instead of
numbers (a separate DRY-RUN file shows the synthetic numbers; never paste them into the paper).
Static documents in paper/: limitations.md, ethics_and_data_statement.md, paper_outline.md.
