"""
plot_voxel_examples.py — Generate figure showing voxelized neuron projections.

Picks one example neuron from each of several cell types, voxelizes it,
and shows max-intensity projections along all three axes.

Output: figures/voxel_examples.png

Run from ~/NeuronClassifier on Sherlock:
    python3 scripts/plot_voxel_examples.py
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── add repo root to path so we can import preprocessing ─────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing import preprocess_neuron, GLOBAL_SPAN_NEUPRINT

# ── settings ──────────────────────────────────────────────────────────────────
CSV_PATH   = 'neuprint_optic_lobe_neurons.csv'
SKEL_DIR   = '/oak/stanford/groups/trc/data/Janina/MedullaClassifier/neuPrint_optic_lobe_data/skeletons'
CACHE_DIR  = '/oak/stanford/groups/trc/data/Janina/MedullaClassifier/neuPrint_optic_lobe_data/voxel_cache'
OUT_PATH   = 'figures/voxel_examples.png'

# Cell types to show — pick visually distinct ones
TYPES = ['T4a', 'Mi1', 'C2', 'L1', 'Tm1', 'T1']

PROJ_LABELS = ['XY', 'XZ', 'YZ']   # axis labels for projections


def max_proj(voxels, axis):
    """Max-intensity projection along one axis → 2D image."""
    return voxels.max(axis=axis)


def load_one(df, cell_type, skel_dir):
    """Return (swc_path, body_id) for the first available neuron of a type."""
    rows = df[df['type'] == cell_type]
    if rows.empty:
        raise ValueError(f"No neurons found for type '{cell_type}'")
    for _, row in rows.iterrows():
        path = os.path.join(skel_dir, row['filename'])
        if os.path.exists(path):
            return path, row['body_id']
    raise FileNotFoundError(f"No SWC files found on disk for type '{cell_type}'")


def main():
    os.makedirs('figures', exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)

    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} neurons from {CSV_PATH}")

    n_types = len(TYPES)
    n_proj  = 3   # XY, XZ, YZ

    fig = plt.figure(figsize=(n_proj * 2.2, n_types * 2.2))
    gs  = gridspec.GridSpec(
        n_types, n_proj + 1,   # +1 for type label column
        figure=fig,
        wspace=0.05, hspace=0.1,
        width_ratios=[0.18] + [1] * n_proj,
    )

    for row_i, cell_type in enumerate(TYPES):
        print(f"  Processing {cell_type}...", end=' ', flush=True)

        try:
            swc_path, body_id = load_one(df, cell_type, SKEL_DIR)
            voxels = preprocess_neuron(
                swc_path,
                grid_size=64,
                cache_dir=CACHE_DIR,
                global_span=GLOBAL_SPAN_NEUPRINT,
            )
            print(f"occupied voxels: {voxels.sum()}")
        except Exception as e:
            print(f"SKIP ({e})")
            continue

        # Type label on the left
        ax_label = fig.add_subplot(gs[row_i, 0])
        ax_label.text(
            0.5, 0.5, cell_type,
            ha='center', va='center',
            fontsize=11, fontweight='bold',
            transform=ax_label.transAxes,
        )
        ax_label.axis('off')

        # Three projections
        for col_i, axis in enumerate([2, 1, 0]):   # XY=drop z, XZ=drop y, YZ=drop x
            proj = max_proj(voxels, axis=axis)

            ax = fig.add_subplot(gs[row_i, col_i + 1])
            ax.imshow(proj, cmap='gray_r', origin='lower', interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])

            # Column header on first row only
            if row_i == 0:
                ax.set_title(PROJ_LABELS[col_i], fontsize=10, pad=4)

            # Thin border
            for spine in ax.spines.values():
                spine.set_linewidth(0.5)
                spine.set_color('#aaaaaa')

    fig.suptitle(
        r'$64^3$ Voxelized Skeletons — Max-Intensity Projections',
        fontsize=12, y=1.01,
    )

    plt.savefig(OUT_PATH, dpi=200, bbox_inches='tight')
    print(f"\nSaved → {OUT_PATH}")


if __name__ == '__main__':
    main()
