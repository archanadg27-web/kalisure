"""Stage 2d: run quality screening + preprocessing over a whole dataset (with a safe cache).

    pre = build_preprocessed(ds, cfg)
    pre.X            (N, 2500, 12) float32, cleaned ECGs that PASSED screening, in mV
    pre.meta         the metadata rows of those ECGs (same order as pre.X): ecg_id, patient_id, potassium...
    pre.quality      one row per screened ECG (passed or not) with the reasons - report this in the paper
    pre.fs           250 (target sampling rate)

Pick leads later with kalisure.preprocessing.select_leads(pre.X, "12lead" | "I" | "II").

Caching: the cleaned array is saved in data/processed/ (git-ignored). The file name contains a hash of
the dataset signature + preprocessing + quality settings, so changing ANY of them builds a new
file instead of silently reusing a stale one.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data.base import LEAD_NAMES, ECGDataset
from .preprocessing import preprocess_record
from .quality import assess_record
from .utils import resolve_path

PIPELINE_VERSION = 1   # bump if the processing code changes in a way that alters outputs


@dataclass
class Preprocessed:
    X: np.ndarray
    meta: pd.DataFrame
    quality: pd.DataFrame
    fs: int
    lead_names: list[str]


def _cache_key(ds: ECGDataset, cfg: dict, ids: list[int]) -> str:
    blob = json.dumps(
        {"v": PIPELINE_VERSION, "ds": ds.signature(), "pre": cfg["preprocessing"], "q": cfg["quality"],
         "n_ids": len(ids), "ids_hash": hashlib.sha1(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()},
        sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def build_preprocessed(ds: ECGDataset, cfg: dict, ids: list[int] | None = None,
                       use_cache: bool = True, cache_dir: str | Path | None = None,
                       verbose: bool = True) -> Preprocessed:
    """Screen + clean every ECG in `ids` (default: all linked ECGs of the dataset)."""
    md = ds.metadata()
    ids = [int(i) for i in (md["ecg_id"] if ids is None else ids)]
    pcfg, qcfg = cfg["preprocessing"], cfg["quality"]

    cache_dir = Path(cache_dir) if cache_dir else resolve_path("data/processed")
    stem = cache_dir / f"{ds.name}_{_cache_key(ds, cfg, ids)}"
    npz, qcsv = stem.with_suffix(".npz"), Path(str(stem) + "_quality.csv")

    if use_cache and npz.exists() and qcsv.exists():
        with np.load(npz) as f:
            X, kept = f["X"], f["ecg_ids"].tolist()
        if verbose:
            print(f"[pipeline] loaded cache {npz.name}")
        quality = pd.read_csv(qcsv)
    else:
        rows, kept, chunks, t0 = [], [], [], time.time()
        for n, ecg_id in enumerate(ids, 1):
            raw = ds.load_signal(ecg_id)
            rep = assess_record(raw, ds.fs, qcfg, pcfg)
            rows.append(rep.to_row(ecg_id))
            if rep.passed:
                clean, _ = preprocess_record(raw, ds.fs, pcfg)
                chunks.append(clean)
                kept.append(ecg_id)
            if verbose and (n % 250 == 0 or n == len(ids)):
                print(f"[pipeline] {n}/{len(ids)} ECGs screened ({time.time() - t0:.0f}s)")
        quality = pd.DataFrame(rows)
        n_out = int(round(pcfg["target_fs"] * pcfg["duration_s"]))
        X = np.stack(chunks).astype(np.float32) if chunks else np.zeros((0, n_out, 12), np.float32)
        if use_cache:
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez(npz, X=X, ecg_ids=np.asarray(kept, dtype=np.int64))
            quality.to_csv(qcsv, index=False)

    meta = md.set_index("ecg_id").loc[kept].reset_index()
    return Preprocessed(X=X, meta=meta, quality=quality, fs=int(pcfg["target_fs"]), lead_names=list(LEAD_NAMES))
