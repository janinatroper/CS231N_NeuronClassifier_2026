"""
make_flywire_sample.py — Filter FlyWire neurons for cross-dataset inference.

Keeps only:
  1. Right-lobe neurons  (soma_side == 'right')
  2. Cell types present in the neuPrint training checkpoint

Usage:
    python scripts/make_flywire_sample.py \
        --flywire-csv flywire_optic_lobe_neurons.csv \
        --neuprint-model /path/to/shape_only_final_model.pt \
        --out flywire_right_shared.csv
"""

import argparse
import pandas as pd
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--flywire-csv',    required=True,
                   help='flywire_optic_lobe_neurons.csv')
    p.add_argument('--neuprint-model', required=True,
                   help='Trained neuPrint checkpoint (.pt) — used to read class names')
    p.add_argument('--out',            default='flywire_right_shared.csv',
                   help='Output filtered CSV path')
    args = p.parse_args()

    # ── load FlyWire CSV ──────────────────────────────────────────────────────
    fw = pd.read_csv(args.flywire_csv)
    print(f"Total FlyWire neurons : {len(fw)}")
    print(f"soma_side values      : {fw['soma_side'].value_counts().to_dict()}")

    # ── get 38 neuPrint class names from checkpoint ───────────────────────────
    ckpt       = torch.load(args.neuprint_model, map_location='cpu')
    np_classes = set(ckpt['class_names'])
    print(f"neuPrint classes ({len(np_classes)}): {sorted(np_classes)}")

    # ── filter 1: right lobe only ─────────────────────────────────────────────
    right = fw[fw['soma_side'].str.lower().str.strip() == 'right'].copy()
    print(f"\nAfter right-lobe filter : {len(right)} neurons")

    # ── filter 2: shared cell types only ─────────────────────────────────────
    shared = right[right['type'].isin(np_classes)].copy()
    print(f"After shared-type filter: {len(shared)} neurons "
          f"({shared['type'].nunique()} types)")

    # ── report missing types ──────────────────────────────────────────────────
    fw_types  = set(right['type'].unique())
    missing   = np_classes - fw_types
    if missing:
        print(f"\nneuPrint types not found in FlyWire right lobe ({len(missing)}): "
              f"{sorted(missing)}")

    print(f"\nPer-type counts:")
    print(shared['type'].value_counts().to_string())

    shared.to_csv(args.out, index=False)
    print(f"\nSaved → {args.out}  ({len(shared)} neurons)")


if __name__ == '__main__':
    main()
