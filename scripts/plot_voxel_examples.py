"""
plot_voxel_examples.py — Visualize raw skeletons and voxelized projections.

For each cell type, produces 4 panels:
  1. Raw SWC skeleton (XY projection)
  2. Voxel XY projection
  3. Voxel XZ projection
  4. Voxel YZ projection

Outputs:
  figures/voxel_examples.png     (T4a, Mi1, C2)
  figures/voxel_examples_C2.png  (C2 only)

Run from the repo root:
  python3 scripts/plot_voxel_examples.py
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.collections import LineCollection

# make sure we can import preprocessing from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing import preprocess_neuron, GLOBAL_SPAN_NEUPRINT, _read_swc

CSV_PATH    = 'neuprint_optic_lobe_neurons.csv'
SKEL_DIR    = '/oak/stanford/groups/trc/data/Janina/MedullaClassifier/neuPrint_optic_lobe_data/skeletons'
CACHE_DIR   = '/oak/stanford/groups/trc/data/Janina/MedullaClassifier/neuPrint_optic_lobe_data/voxel_cache'
OUT_PATH    = 'figures/voxel_examples.png'
OUT_PATH_C2 = 'figures/voxel_examples_C2.png'

# cell types to include in the multi-type figure
TYPES = ['T4a', 'Mi1', 'C2']

# column headers
PROJ_LABELS = ['Skeleton', 'Voxel XY', 'Voxel XZ', 'Voxel YZ']


# parse an SWC file and return node coordinates + parent indices
def load_swc(path):
    df = pd.read_csv(path, sep=r'\s+', comment='#', header=None, engine='c')
    n  = len(df.columns)

    if n >= 7:
        # standard 7-col SWC: id | type | x | y | z | radius | parent
        node_ids   = df.iloc[:, 0].values.astype(int)
        coords     = df.iloc[:, 2:5].values.astype(np.float32)
        parent_ids = df.iloc[:, 6].values.astype(int)
    else:
        # neuPrint 6-col SWC: id | x | y | z | radius | parent
        node_ids   = df.iloc[:, 0].values.astype(int)
        coords     = df.iloc[:, 1:4].values.astype(np.float32)
        parent_ids = df.iloc[:, 5].values.astype(int)

    # convert SWC node IDs to row indices
    id_to_row = {nid: i for i, nid in enumerate(node_ids)}
    parents   = np.array([id_to_row[pid] if pid != -1 else -1 for pid in parent_ids])

    return coords, parents


# build line segments connecting each node to its parent (for 2D plotting)
def skeleton_segments(coords, parents, xi=0, yi=1):
    segs = []
    for i, p in enumerate(parents):
        if p == -1:
            continue
        segs.append([
            [coords[i, xi], coords[i, yi]],
            [coords[p, xi], coords[p, yi]],
        ])
    return segs


# draw the skeleton as grey lines with a red soma dot
def plot_skeleton_ax(ax, coords, parents, xi=0, yi=1):
    root = np.where(parents == -1)[0][0]
    c    = coords - coords[root]   # center on soma

    segs = skeleton_segments(c, parents, xi=xi, yi=yi)
    lc   = LineCollection(segs, linewidths=0.4, colors='#444444', alpha=0.7)
    ax.add_collection(lc)

    ax.scatter([c[root, xi]], [c[root, yi]], s=18, color='crimson', zorder=5, linewidths=0)
    ax.autoscale_view()
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])


# collapse 3D voxel grid to 2D by taking the max along one axis
def max_proj(voxels, axis):
    return voxels.max(axis=axis)


# find the first available SWC file on disk for a given cell type
def load_one(df, cell_type, skel_dir):
    rows = df[df['type'] == cell_type]
    if rows.empty:
        raise ValueError(f"No neurons found for type '{cell_type}'")
    for _, row in rows.iterrows():
        path = os.path.join(skel_dir, row['filename'])
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"No SWC files on disk for type '{cell_type}'")


# build and save the figure for a given list of cell types
def draw_figure(df, types, out_path):
    n_types = len(types)
    n_cols  = 4

    fig = plt.figure(figsize=((n_cols + 0.5) * 2.0, n_types * 2.0))
    gs  = gridspec.GridSpec(
        n_types, n_cols + 1,
        figure=fig,
        wspace=0.06, hspace=0.08,
        width_ratios=[0.2] + [1] * n_cols,
    )

    for row_i, cell_type in enumerate(types):
        print(f"  Processing {cell_type}...", end=' ', flush=True)

        try:
            swc_path        = load_one(df, cell_type, SKEL_DIR)
            coords, parents = load_swc(swc_path)
            voxels          = preprocess_neuron(
                swc_path,
                grid_size=64,
                cache_dir=CACHE_DIR,
                global_span=GLOBAL_SPAN_NEUPRINT,
            )
            print(f"nodes={len(coords)}  occupied voxels={voxels.sum()}")
        except Exception as e:
            print(f"SKIP ({e})")
            continue

        # cell type label on the left
        ax_lbl = fig.add_subplot(gs[row_i, 0])
        ax_lbl.text(0.5, 0.5, cell_type, ha='center', va='center',
                    fontsize=11, fontweight='bold', transform=ax_lbl.transAxes)
        ax_lbl.axis('off')

        # raw skeleton projection
        ax_sk = fig.add_subplot(gs[row_i, 1])
        plot_skeleton_ax(ax_sk, coords, parents, xi=0, yi=1)
        ax_sk.set_facecolor('#f8f8f8')
        for spine in ax_sk.spines.values():
            spine.set_linewidth(0.5)
            spine.set_color('#aaaaaa')
        if row_i == 0:
            ax_sk.set_title(PROJ_LABELS[0], fontsize=9, pad=4)

        # three voxel projections (XY, XZ, YZ)
        for col_i, axis in enumerate([2, 1, 0]):
            proj = max_proj(voxels, axis=axis)
            ax   = fig.add_subplot(gs[row_i, col_i + 2])
            ax.imshow(proj, cmap='gray_r', origin='lower', interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.5)
                spine.set_color('#aaaaaa')
            if row_i == 0:
                ax.set_title(PROJ_LABELS[col_i + 1], fontsize=9, pad=4)

    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    print(f"\nSaved → {out_path}")


def main():
    os.makedirs('figures', exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)

    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} neurons from {CSV_PATH}")

    # multi-type figure (T4a, Mi1, C2)
    draw_figure(df, TYPES, OUT_PATH)

    # single-type figure (C2 only)
    draw_figure(df, ['C2'], OUT_PATH_C2)


if __name__ == '__main__':
    main()
