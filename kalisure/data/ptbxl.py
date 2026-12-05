"""PTB-XL loader: REAL (open-access, de-identified) ECGs + SIMULATED potassium.

PTB-XL has NO potassium labels. The potassium values here come from `simulate_potassium`
and are independent of the ECG, so a model trained on them cannot learn anything real.
Use this loader only to check that file reading, linking, splitting and preprocessing work
on real waveforms. Never report its metrics as findings.

Get the data (open access, ~1.7 GB; check the PhysioNet page for the current version + licence):
    wget -r -N -c -np https://physionet.org/files/ptb-xl/1.0.3/
then point `data.paths.ptbxl_root` in config.yaml at the folder holding ptbxl_database.csv.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .base import LEAD_NAMES, ECGDataset
from .linking import link_ecg_to_potassium
from .synthetic import simulate_lab_table, simulate_potassium


class PTBXLDataset(ECGDataset):
    name = "ptbxl"
    is_synthetic_signals = False
    is_synthetic_labels = True            # potassium is simulated!
    contains_real_patient_data = False    # open-access + de-identified; VERIFY the licence on PhysioNet

    def __init__(self, root: str | Path, sampling_rate: int = 100, max_records: int | None = 2000,
                 seed: int = 42, sim_cfg: dict | None = None, link_cfg: dict | None = None):
        super().__init__()
        if sampling_rate not in (100, 500):
            raise ValueError("PTB-XL sampling_rate must be 100 or 500.")
        self.root, self.fs = Path(root), sampling_rate
        self.max_records, self.seed = max_records, seed
        self._sim_cfg = sim_cfg or {}
        self._link_cfg = link_cfg or {}
        self._filename: dict[int, str] = {}

    def signature(self) -> dict:
        return {"name": self.name, "root": str(self.root), "fs": self.fs, "max_records": self.max_records,
                "seed": self.seed, "sim": self._sim_cfg, "link": self._link_cfg}

    def _build_metadata(self) -> pd.DataFrame:
        csv = self.root / "ptbxl_database.csv"
        if not csv.exists():
            raise FileNotFoundError(
                f"{csv} not found. Download PTB-XL (see the docstring in kalisure/data/ptbxl.py) "
                "and set data.paths.ptbxl_root in config.yaml."
            )
        db = pd.read_csv(csv)
        db["patient_id"] = db["patient_id"].astype(int)
        db["ecg_time"] = pd.to_datetime(db["recording_date"], errors="coerce")
        db = db.dropna(subset=["ecg_time"])

        rng = np.random.default_rng(self.seed)
        if self.max_records is not None and len(db) > self.max_records:
            # subsample WHOLE patients so a patient's ECGs stay together (needed for Stage 3)
            pats = db["patient_id"].unique()
            rng.shuffle(pats)
            keep, total = [], 0
            sizes = db.groupby("patient_id").size()
            for pid in pats:
                if total >= self.max_records:
                    break
                keep.append(pid)
                total += int(sizes[pid])
            db = db[db["patient_id"].isin(keep)]

        col = "filename_lr" if self.fs == 100 else "filename_hr"
        self._filename = dict(zip(db["ecg_id"].astype(int), db[col]))
        ecgs = db[["ecg_id", "patient_id", "ecg_time"]].reset_index(drop=True)

        # SIMULATED potassium + lab table, then the same linking function MIMIC will use
        k_true = simulate_potassium(ecgs, rng)
        labs = simulate_lab_table(ecgs, k_true, rng, **self._sim_cfg)
        linked, self.linking_stats = link_ecg_to_potassium(ecgs, labs, **self._link_cfg)
        return linked

    def load_signal(self, ecg_id: int) -> np.ndarray:
        import wfdb  # lazy import so the synthetic path works without wfdb installed

        self.metadata()  # fills self._filename
        sig, fields = wfdb.rdsamp(str(self.root / self._filename[int(ecg_id)]))
        # re-order columns to KaliSure's standard lead order, whatever the file order is
        order = [fields["sig_name"].index(l) for l in LEAD_NAMES]
        return sig[:, order].astype(np.float32)  # PTB-XL is stored in mV
