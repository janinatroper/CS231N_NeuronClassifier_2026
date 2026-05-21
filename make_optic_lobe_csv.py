"""
Generates a CSV mapping (type, body_id, filename) from a skeleton directory.

Run once after download completes:
    python make_optic_lobe_csv.py --dataset neuprint   # neuPrint_optic_lobe_data
    python make_optic_lobe_csv.py --dataset flywire    # flyWire_optic_lobe_data
    python make_optic_lobe_csv.py --skeleton-dir /custom/path --out-csv custom.csv
"""
import os
import argparse
import pandas as pd

_OAK_BASE = "/oak/stanford/groups/trc/data/Janina/MedullaClassifier"

DATASET_DIRS = {
    "neuprint": f"{_OAK_BASE}/neuPrint_optic_lobe_data/skeletons",  # 6-col, files in skeletons/
    "flywire":  f"{_OAK_BASE}/flyWire_optic_lobe_data",             # 7-col, files directly here
}
DATASET_CSVS = {
    "neuprint": "neuprint_optic_lobe_neurons.csv",
    "flywire":  "flywire_optic_lobe_neurons.csv",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",      choices=["neuprint", "flywire"], default="neuprint",
                   help="Which dataset to scan (sets default skeleton-dir and out-csv)")
    p.add_argument("--skeleton-dir", default=None,
                   help="Override skeleton directory path")
    p.add_argument("--out-csv",      default=None,
                   help="Override output CSV path")
    args = p.parse_args()

    skeleton_dir = args.skeleton_dir or DATASET_DIRS[args.dataset]
    out_csv      = args.out_csv      or DATASET_CSVS[args.dataset]

    print(f"Dataset  : {args.dataset.upper()}")
    print(f"Directory: {skeleton_dir}")
    print(f"Output   : {out_csv}")

    rows, skipped = [], []

    for fname in sorted(os.listdir(skeleton_dir)):
        if not fname.endswith('.swc'):
            continue

        # filename format: {safe_type}_{body_id}.swc
        stem  = fname.replace('.swc', '')
        parts = stem.rsplit('_', 1)
        if len(parts) != 2:
            skipped.append(fname)
            continue

        cell_type, body_id_str = parts
        try:
            body_id = int(body_id_str)
        except ValueError:
            skipped.append(fname)
            continue

        rows.append({'type': cell_type, 'body_id': body_id, 'filename': fname})

    df = pd.DataFrame(rows).sort_values(['type', 'body_id']).reset_index(drop=True)
    df.to_csv(out_csv, index=False)

    print(f"\nWrote {len(df)} rows to {out_csv}")
    if skipped:
        print(f"Skipped {len(skipped)} files: {skipped[:5]}")
    print(f"\nNeurons per type:\n{df['type'].value_counts().to_string()}")


if __name__ == "__main__":
    main()
