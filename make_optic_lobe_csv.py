"""
Generates optic_lobe_v1_1_neurons.csv from the downloaded skeleton directory.

Run once after download completes:
    python make_optic_lobe_csv.py

Or with a custom path:
    python make_optic_lobe_csv.py --skeleton-dir /path/to/skeletons --out-csv my.csv
"""
import os
import argparse
import pandas as pd

DEFAULT_SKELETON_DIR = (
    "/oak/stanford/groups/trc/data/Janina/MedullaClassifier"
    "/optic_lobe_v1_1/skeletons"
)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skeleton-dir", default=DEFAULT_SKELETON_DIR)
    p.add_argument("--out-csv",      default="optic_lobe_v1_1_neurons.csv")
    args = p.parse_args()

    rows = []
    skipped = []

    for fname in sorted(os.listdir(args.skeleton_dir)):
        if not fname.endswith('.swc'):
            continue

        stem = fname.replace('.swc', '')
        # filename format: {safe_type}_{body_id}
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

        rows.append({
            'type':     cell_type,
            'body_id':  body_id,
            'filename': fname,
        })

    df = pd.DataFrame(rows).sort_values(['type', 'body_id']).reset_index(drop=True)
    df.to_csv(args.out_csv, index=False)

    print(f"Wrote {len(df)} rows to {args.out_csv}")
    if skipped:
        print(f"Skipped {len(skipped)} files (bad format): {skipped[:5]}")
    print(f"\nNeurons per type:")
    print(df['type'].value_counts().to_string())

if __name__ == "__main__":
    main()
