"""Stage 3 check: make patient-level splits, PROVE there is no leakage, and print the split table.

Run from the project root:
    python scripts/stage3_check.py                  # synthetic (default)
    python scripts/stage3_check.py --source ptbxl   # real waveforms, fake labels

Outputs (in results/SYNTHETIC/ or results/real/):
    splits.csv            ecg_id, patient_id, split   (later stages read this file)
    stage3_split_table.csv
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kalisure.data import get_dataset
from kalisure.splits import check_no_patient_leakage, naive_ecg_level_split, split_patients, summarize_splits
from kalisure.utils import load_config, results_dir, set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "ptbxl", "mimic"], default=None)
    args = ap.parse_args()

    cfg = load_config()
    seed = cfg["project"]["seed"]
    set_seed(seed)
    ds = get_dataset(cfg, args.source)
    md = ds.metadata()
    out = results_dir(cfg, ds)
    edges = cfg["labels"]["severity_edges"]
    scfg = cfg["splits"]

    print("=" * 78, f"\n{ds.banner()}\n", "=" * 78, sep="")

    splits, warns = split_patients(md, scfg["fractions"], seed, edges)
    for w in warns:
        print(f"WARNING: {w}")

    # The proof: recomputed from the table itself. Raises LeakageError if anything is wrong.
    report = check_no_patient_leakage(splits, md)
    print(f"\nLEAKAGE CHECK: {report['status']}")
    print(f"  patients in more than one split : {report['patients_in_more_than_one_split']}")
    print(f"  pairwise patient overlap        : {report['pairwise_patient_overlap']}")

    table = summarize_splits(md, splits, edges, cfg["labels"]["severe_threshold"])
    print("\nSplit table:")
    print(table.to_string(index=False))

    for _, row in table.iterrows():
        if row["split"] in ("calibration", "test") and row["n_severe"] < scfg["min_severe_ecgs_warn"]:
            print(f"\nWARNING: only {row['n_severe']} severe ECGs in '{row['split']}' "
                  f"(< {scfg['min_severe_ecgs_warn']}). Sensitivity for severe cases (RQ2) will have a very wide "
                  "confidence interval. Report it, or get more data.")

    # For teaching and for the paper: what happens with the wrong (ECG-level) split?
    naive = naive_ecg_level_split(md, scfg["fractions"], seed)
    n_pat = naive.groupby("patient_id")["split"].nunique()
    multi = int((naive.groupby("patient_id").size() > 1).sum())
    print(f"\nFor comparison, a NAIVE random split of ECGs would put {int((n_pat > 1).sum())} of "
          f"{multi} multi-ECG patients into more than one set (leakage). Ours: 0.")

    splits.to_csv(out / "splits.csv", index=False)
    table.to_csv(out / "stage3_split_table.csv", index=False)
    print(f"\nSaved: {out / 'splits.csv'}\n       {out / 'stage3_split_table.csv'}")


if __name__ == "__main__":
    main()
