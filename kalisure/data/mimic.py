"""STUB for MIMIC-IV-ECG linked to MIMIC-IV lab potassium.

Nothing here is implemented on purpose: I cannot test it without the data, and untested code that
looks finished is how silent label errors get into papers. Fill it in once you have access,
then run the same `scripts/stage1_check.py --source mimic` to see the linking yield.

ACCESS (verify on PhysioNet - terms change):
  * Credentialed PhysioNet account + required training + signed data use agreement for BOTH
    MIMIC-IV and MIMIC-IV-ECG.
  * Read the DUA on how the data may be processed and shared. In particular check what it says about
    sending data to external services or online AI tools; do not paste real records into any chat tool.
  * Data (and anything derived from it at patient level) must stay out of git, the demo and
    public files. config.yaml + .gitignore already keep data/ and results/real/ out of the repo.

PLAN (each step is a TODO you must verify against YOUR MIMIC version's documentation):
  1. ECG index: <ecg_root>/record_list.csv has subject_id, study_id, file_name/path, ecg_time.
     -> ecgs = DataFrame(ecg_id=study_id, patient_id=subject_id, ecg_time=ecg_time)
  2. CKD cohort: <hosp_root>/diagnoses_icd.csv.gz, keep subject_id with ICD-10 codes starting with
     config.data.mimic.ckd_icd10_prefix ("N18") or ICD-9 prefix ("585").
     CAVEAT: a CKD diagnosis code does not tell you the stage or when it was coded; document how
     you define "CKD patient" and consider restricting by eGFR/creatinine.
  3. Potassium labs: <hosp_root>/labevents.csv.gz filtered to config.data.mimic.potassium_itemids.
     VERIFY itemids and units in d_labitems.csv.gz (mEq/L). Map to columns patient_id, lab_time
     (charttime), potassium (valuenum). Whole-blood (blood-gas) and serum/plasma potassium are
     different specimens - decide whether to mix them and say so in the paper.
  4. Hemolysis/spurious values: labevents has flags/comments; hemolysed samples falsely raise
     potassium. Decide how to handle and report it (limitation).
  5. Call link_ecg_to_potassium(ecgs, labs, **cfg["linking"]) - the SAME function the other loaders use.
  6. load_signal: wfdb.rdsamp(<ecg_root>/<file path>) -> reorder to LEAD_NAMES (check sig_name!).
     MIMIC-IV-ECG is 500 Hz, 10 s, 12 leads.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .base import ECGDataset

_MSG = ("MIMIC-IV-ECG loader is a stub. Implement the steps in kalisure/data/mimic.py once you "
        "have credentialed access. Until then use data.source: synthetic or ptbxl.")


class MIMICIVECGDataset(ECGDataset):
    name = "mimic-iv-ecg"
    fs = 500
    is_synthetic_signals = False
    is_synthetic_labels = False
    contains_real_patient_data = True   # blocks the demo via utils.assert_demo_safe

    def __init__(self, ecg_root: str | Path, hosp_root: str | Path, mimic_cfg: dict | None = None,
                 link_cfg: dict | None = None):
        super().__init__()
        self.ecg_root, self.hosp_root = Path(ecg_root), Path(hosp_root)
        self.mimic_cfg, self.link_cfg = mimic_cfg or {}, link_cfg or {}

    def signature(self) -> dict:
        return {"name": self.name, "ecg_root": str(self.ecg_root), "hosp_root": str(self.hosp_root),
                "mimic": self.mimic_cfg, "link": self.link_cfg}

    def _build_metadata(self) -> pd.DataFrame:
        raise NotImplementedError(_MSG)

    def load_signal(self, ecg_id: int) -> np.ndarray:
        raise NotImplementedError(_MSG)
