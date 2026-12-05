"""The swappable data-loader interface.

Every data source (synthetic, PTB-XL, MIMIC-IV-ECG) implements ECGDataset, so Stages 2-10
never care where the ECGs came from. Swapping data = changing `data.source` in config.yaml.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

# Standard 12-lead order used everywhere in KaliSure.
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

# Columns every dataset's metadata table must have (after ECG-potassium linking).
REQUIRED_METADATA_COLUMNS = [
    "ecg_id",            # unique ECG identifier (int)
    "patient_id",        # patient identifier, used for patient-level splits in Stage 3
    "ecg_time",          # datetime of the ECG
    "potassium",         # linked lab potassium, mEq/L  (the label)
    "lab_time",          # datetime of that lab draw
    "lab_delta_hours",   # lab_time - ecg_time in hours (negative = lab before the ECG)
]


class ECGDataset(ABC):
    """Abstract data source.

    Subclasses must set `fs` (Hz) and implement `_build_metadata` and `load_signal`.
    The three flags below drive the safety rules (labels in the paper, results folders, demo guard).
    """

    name: str = "base"
    fs: float = 500.0
    lead_names: list[str] = LEAD_NAMES

    is_synthetic_signals: bool = False   # ECG waveforms are simulated
    is_synthetic_labels: bool = False    # potassium values are simulated -> NOT a real finding
    contains_real_patient_data: bool = False  # restricted data (e.g. MIMIC) -> never in repo/demo

    def __init__(self) -> None:
        self._metadata: pd.DataFrame | None = None
        self.linking_stats: dict = {}

    # ---- to implement in subclasses ------------------------------------------------------
    @abstractmethod
    def _build_metadata(self) -> pd.DataFrame:
        """Return one row per ECG that has a linked potassium value (REQUIRED_METADATA_COLUMNS)."""

    @abstractmethod
    def load_signal(self, ecg_id: int) -> np.ndarray:
        """Return the raw ECG as float32 array of shape (n_samples, 12), in mV, LEAD_NAMES order."""

    # ---- shared behaviour ----------------------------------------------------------------
    def metadata(self) -> pd.DataFrame:
        """Cached, validated metadata table."""
        if self._metadata is None:
            md = self._build_metadata()
            self._validate(md)
            self._metadata = md.reset_index(drop=True)
        return self._metadata.copy()

    def load_signals(self, ecg_ids) -> np.ndarray:
        """Stack many ECGs into (N, n_samples, 12). All ECGs must have the same length."""
        sigs = [self.load_signal(int(i)) for i in ecg_ids]
        shapes = {s.shape for s in sigs}
        if len(shapes) != 1:
            raise ValueError(f"ECGs have different shapes {shapes}; resample/crop first (Stage 2).")
        return np.stack(sigs).astype(np.float32)

    def signature(self) -> dict:
        """Everything that determines this dataset's content. Used as part of the cache key
        (Stage 2) so a cached file can never be reused after the data or its settings change."""
        return {"name": self.name, "fs": self.fs}

    def banner(self) -> str:
        """One-line provenance label. Print it at the top of every script/report."""
        if self.is_synthetic_labels:
            kind = "SYNTHETIC ECG" if self.is_synthetic_signals else "REAL ECG"
            return (f"[{kind} + SYNTHETIC POTASSIUM LABELS] pipeline test only - "
                    f"results are NOT findings about real patients.")
        return f"[{self.name}] real ECGs with real linked potassium labels."

    @staticmethod
    def _validate(md: pd.DataFrame) -> None:
        missing = [c for c in REQUIRED_METADATA_COLUMNS if c not in md.columns]
        if missing:
            raise ValueError(f"Metadata is missing required columns: {missing}")
        if md["ecg_id"].duplicated().any():
            raise ValueError("Metadata has duplicate ecg_id values.")
        if md["potassium"].isna().any():
            raise ValueError("Metadata contains ECGs without a potassium value; link/drop them first.")
        if not pd.api.types.is_datetime64_any_dtype(md["ecg_time"]):
            raise ValueError("'ecg_time' must be a datetime column.")
