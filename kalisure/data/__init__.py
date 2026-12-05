"""Data layer. Use `get_dataset(cfg)` - it returns an ECGDataset for whatever config.data.source says."""

from .base import LEAD_NAMES, REQUIRED_METADATA_COLUMNS, ECGDataset
from .linking import link_ecg_to_potassium
from .mimic import MIMICIVECGDataset
from .ptbxl import PTBXLDataset
from .synthetic import SyntheticECGDataset
from ..utils import resolve_path


def get_dataset(cfg: dict, source: str | None = None) -> ECGDataset:
    """Factory: build the dataset named by `source` (default: cfg['data']['source'])."""
    source = source or cfg["data"]["source"]
    seed, link, paths = cfg["project"]["seed"], cfg["linking"], cfg["data"]["paths"]
    link_cfg = {
        "window_hours_before": link["window_hours_before"],
        "window_hours_after": link["window_hours_after"],
        "valid_range": tuple(link["valid_range"]),
    }
    syn = cfg["data"]["synthetic"]

    if source == "synthetic":
        return SyntheticECGDataset(seed=seed, link_cfg=link_cfg, **syn)
    if source == "ptbxl":
        pcfg = cfg["data"]["ptbxl"]
        sim_cfg = {k: syn[k] for k in ("lab_offset_hours_max", "lab_noise_sd", "frac_no_lab")}
        return PTBXLDataset(resolve_path(paths["ptbxl_root"]), pcfg["sampling_rate"], pcfg["max_records"],
                            seed=seed, sim_cfg=sim_cfg, link_cfg=link_cfg)
    if source == "mimic":
        return MIMICIVECGDataset(resolve_path(paths["mimic_ecg_root"]), resolve_path(paths["mimic_hosp_root"]),
                                 mimic_cfg=cfg["data"]["mimic"], link_cfg=link_cfg)
    raise ValueError(f"Unknown data source '{source}'. Use synthetic | ptbxl | mimic.")
