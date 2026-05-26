"""
Generates a CSV mapping (type, body_id, filename) from a skeleton directory.

neuPrint format: filenames are {safe_type}_{body_id}.swc — type parsed from filename.
FlyWire format : filenames are {root_id}.swc — type looked up via visual_neuron_types.csv.

Run once after download completes:
    python make_optic_lobe_csv.py --dataset neuprint
    python make_optic_lobe_csv.py --dataset flywire
    python make_optic_lobe_csv.py --dataset flywire --min-per-class 300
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
# FlyWire type metadata — root_id → type mapping
FLYWIRE_TYPE_CSV = "visual_neuron_types.csv"


def build_neuprint_csv(skeleton_dir, min_per_class=1):
    """neuPrint: parse type and body_id from filename ({safe_type}_{body_id}.swc)."""
    rows, skipped = [], []
    for fname in sorted(os.listdir(skeleton_dir)):
        if not fname.endswith('.swc'):
            continue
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
    if skipped:
        print(f"  Skipped {len(skipped)} unparseable files: {skipped[:5]}")
    df = pd.DataFrame(rows)
    if min_per_class > 1:
        counts = df['type'].value_counts()
        kept   = counts[counts >= min_per_class].index
        before = len(df)
        df     = df[df['type'].isin(kept)].copy()
        print(f"  min_per_class={min_per_class}: kept {len(kept)} types "
              f"({before} → {len(df)} neurons)")
    return df


def build_flywire_csv(skeleton_dir, type_csv, min_per_class):
    """FlyWire: join SWC filenames (root_id.swc) with visual_neuron_types.csv."""
    if not os.path.exists(type_csv):
        raise FileNotFoundError(
            f"Type metadata not found: {type_csv}\n"
            f"Expected visual_neuron_types.csv with columns: root_id, type"
        )

    meta = pd.read_csv(type_csv, dtype={'root_id': str})
    meta['root_id'] = meta['root_id'].str.strip()
    print(f"  Loaded {len(meta)} neurons from {type_csv} | {meta['type'].nunique()} types")

    # Build lookup: root_id → type
    id_to_type = dict(zip(meta['root_id'], meta['type']))

    rows, skipped_no_type = [], 0
    for fname in sorted(os.listdir(skeleton_dir)):
        if not fname.endswith('.swc'):
            continue
        root_id = fname.replace('.swc', '').strip()
        cell_type = id_to_type.get(root_id)
        if cell_type is None:
            skipped_no_type += 1
            continue
        rows.append({'type': cell_type, 'body_id': int(root_id), 'filename': fname})

    if skipped_no_type:
        print(f"  {skipped_no_type} SWC files had no type match in {type_csv} — skipped")

    df = pd.DataFrame(rows)

    # Filter to types with enough samples
    counts = df['type'].value_counts()
    kept   = counts[counts >= min_per_class].index
    before = len(df)
    df     = df[df['type'].isin(kept)].copy()
    print(f"  min_per_class={min_per_class}: kept {len(kept)} types "
          f"({before} → {len(df)} neurons)")

    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",       choices=["neuprint", "flywire"], default="neuprint",
                   help="Which dataset to scan")
    p.add_argument("--skeleton-dir",  default=None,
                   help="Override skeleton directory path")
    p.add_argument("--out-csv",       default=None,
                   help="Override output CSV path")
    p.add_argument("--type-csv",      default=FLYWIRE_TYPE_CSV,
                   help=f"FlyWire only: path to visual_neuron_types.csv (default: {FLYWIRE_TYPE_CSV})")
    p.add_argument("--min-per-class", type=int, default=300,
                   help="Minimum neurons per type to include (default: 300). "
                        "Applied to both neuPrint and FlyWire.")
    args = p.parse_args()

    skeleton_dir = args.skeleton_dir or DATASET_DIRS[args.dataset]
    out_csv      = args.out_csv      or DATASET_CSVS[args.dataset]

    print(f"Dataset      : {args.dataset.upper()}")
    print(f"Directory    : {skeleton_dir}")
    print(f"Output       : {out_csv}")
    print(f"Min per class: {args.min_per_class}")

    if args.dataset == "neuprint":
        df = build_neuprint_csv(skeleton_dir, args.min_per_class)
    else:
        df = build_flywire_csv(skeleton_dir, args.type_csv, args.min_per_class)

    df = df.sort_values(['type', 'body_id']).reset_index(drop=True)
    df.to_csv(out_csv, index=False)

    print(f"\nWrote {len(df)} rows → {out_csv}")
    vc = df['type'].value_counts()
    print(f"Types: {len(vc)} | min: {vc.min()} | max: {vc.max()} | median: {vc.median():.0f}")
    print(f"\nNeurons per type:\n{vc.to_string()}")


if __name__ == "__main__":
    main()
