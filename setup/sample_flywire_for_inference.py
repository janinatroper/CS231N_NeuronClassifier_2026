"""
sample_flywire_for_inference.py

Selects a stratified subset of FlyWire neurons for cross-dataset inference:
  1. Loads the neuPrint checkpoint → gets the 64 known class names
  2. Filters FlyWire neurons to types that exist in the neuPrint model
  3. Takes a stratified sample (default 20%) with a minimum per class
  4. Saves flywire_inference_sample.csv (root_id, type, filename)

Run on login node (no GPU needed):
    python setup/sample_flywire_for_inference.py \\
        --checkpoint /oak/.../results_cv5_40ep_20260524/shape_only_final_model.pt \\
        --type-csv   visual_neuron_types.csv \\
        --neuron-csv flywire_optic_lobe_neurons.csv \\
        --frac       0.20 \\
        --min-per-class 20 \\
        --out        flywire_inference_sample.csv
"""
import os
import argparse
import numpy as np
import pandas as pd
import torch


def load_class_names(checkpoint_path):
    """Pull class_names list out of a saved checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    class_names = ckpt.get('class_names')
    if class_names is None:
        raise ValueError(f"'class_names' not found in checkpoint: {checkpoint_path}")
    return set(class_names)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint',     required=True,
                   help='neuPrint checkpoint (.pt) — used to get known class names')
    p.add_argument('--type-csv',       default='visual_neuron_types.csv',
                   help='FlyWire type metadata (root_id, type)')
    p.add_argument('--neuron-csv',     default='flywire_optic_lobe_neurons.csv',
                   help='FlyWire neuron CSV built by make_optic_lobe_csv.py '
                        '(type, body_id, filename)')
    p.add_argument('--frac',           type=float, default=0.20,
                   help='Fraction to sample per class (default: 0.20)')
    p.add_argument('--min-per-class',  type=int,   default=20,
                   help='Minimum neurons per class in sample (default: 20)')
    p.add_argument('--out',            default='flywire_inference_sample.csv',
                   help='Output CSV path')
    p.add_argument('--seed',           type=int,   default=42)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)

    # ── Load neuPrint class names ─────────────────────────────────────────────
    print(f"Loading class names from {args.checkpoint} ...")
    neuprint_classes = load_class_names(args.checkpoint)
    print(f"  neuPrint model knows {len(neuprint_classes)} classes")

    # ── Load FlyWire neuron list ──────────────────────────────────────────────
    fw = pd.read_csv(args.neuron_csv, dtype={'body_id': str})
    fw = fw.rename(columns={'body_id': 'root_id'})
    fw['root_id'] = fw['root_id'].str.strip()
    print(f"  FlyWire neuron CSV: {len(fw)} neurons, {fw['type'].nunique()} types")

    # ── Filter to types the neuPrint model can classify ───────────────────────
    shared_types = set(fw['type'].unique()) & neuprint_classes
    not_in_model = set(fw['type'].unique()) - neuprint_classes
    print(f"\nType overlap:")
    print(f"  FlyWire types          : {fw['type'].nunique()}")
    print(f"  neuPrint model classes : {len(neuprint_classes)}")
    print(f"  Shared (classifiable)  : {len(shared_types)}")
    print(f"  FlyWire-only (skipped) : {len(not_in_model)}")
    if not_in_model:
        print(f"  Skipped types          : {sorted(not_in_model)}")

    fw_shared = fw[fw['type'].isin(shared_types)].copy()
    print(f"\nNeurons in shared types: {len(fw_shared)}")

    # ── Stratified sample ─────────────────────────────────────────────────────
    sampled_rows = []
    skipped_types = []

    for cell_type, group in fw_shared.groupby('type'):
        n_total    = len(group)
        n_want     = max(args.min_per_class, int(np.ceil(n_total * args.frac)))
        n_sample   = min(n_want, n_total)   # can't sample more than we have

        if n_total < args.min_per_class:
            # Take all if below minimum — flag it
            skipped_types.append((cell_type, n_total))

        idx     = rng.choice(n_total, size=n_sample, replace=False)
        sampled_rows.append(group.iloc[idx])

    sample = pd.concat(sampled_rows).reset_index(drop=True)

    # ── Report ────────────────────────────────────────────────────────────────
    print(f"\nSample summary:")
    print(f"  Classes    : {sample['type'].nunique()}")
    print(f"  Total neurons: {len(sample)}")
    counts = sample['type'].value_counts()
    print(f"  Min per class: {counts.min()}  |  Max: {counts.max()}  |  Median: {counts.median():.0f}")

    if skipped_types:
        print(f"\n  Note: {len(skipped_types)} types had fewer than {args.min_per_class} neurons "
              f"(all included):")
        for t, n in sorted(skipped_types, key=lambda x: x[1]):
            print(f"    {t}: {n} total → all {n} included")

    print(f"\nPer-class sample counts:")
    print(counts.to_string())

    # ── Save ─────────────────────────────────────────────────────────────────
    sample.to_csv(args.out, index=False)
    print(f"\nSaved {len(sample)} neurons → {args.out}")


if __name__ == '__main__':
    main()
