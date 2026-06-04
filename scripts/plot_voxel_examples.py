"""
plot_voxel_examples.py — Generate figure showing raw skeleton + voxelized projections.

For each cell type, shows:
  Col 0: type label
  Col 1: raw SWC skeleton (XY projection, lines connecting parent-child nodes)
  Col 2-4: voxelized 64^3 grid — XY, XZ, YZ max-intensity projections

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
from matplotlib.collections import LineCollection

# ── add repo root to path so we can import preprocessing ─────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing import preprocess_neuron, GLOBAL_SPAN_NEUPRINT, _read_swc

# ── settings ──────────────────────────────────────────────────────────────────
CSV_PATH  = 'neuprint_optic_lobe_neurons.csv'
SKEL_DIR  = '/oak/stanford/groups/trc/data/Janina/MedullaClassifier/neuPrint_optic_lobe_data/skeletons'
CACHE_DIR = '/oak/stanford/groups/trc/data/Janina/MedullaClassifier/neuPrint_optic_lobe_data/voxel_cache'
OUT_PATH  = 'figures/voxel_examples.png'
OUT_PATH_C2 = 'figures/voxel_examples_C2.png'

# Cell types to show — pick visually distinct ones
TYPES = ['T4a', 'Mi1', 'C2']
TYPES_C2 = ['C2']

PROJ_LABELS = ['Skeleton', 'Voxel XY', 'Voxel XZ', 'Voxel YZ']


# ── SWC helpers ───────────────────────────────────────────────────────────────

def load_swc(path):
    """
    Parse an SWC file into node coords and parent row-indices.
    Uses preprocessing._read_swc which handles both 6-col (neuPrint)
    and 7-col (standard) formats.

    Returns
    -------
    coords  : np.ndarray (N, 3)  — x, y, z in file units
    parents : np.ndarray (N,)    — parent row index into coords (-1 = root)
    """
    import pandas as pd

    # read raw file to get node IDs alongside coords + parent IDs
    df = pd.read_csv(path, sep=r'\s+', comment='#', header=None, engine='c')
    n  = len(df.columns)

    if n >= 7:
        # standard: id | type | x | y | z | radius | parent
        node_ids   = df.iloc[:, 0].values.astype(int)
        coords     = df.iloc[:, 2:5].values.astype(np.float32)
        parent_ids = df.iloc[:, 6].values.astype(int)
    else:
        # neuPrint 6-col: id | x | y | z | radius | parent
        node_ids   = df.iloc[:, 0].values.astype(int)
        coords     = df.iloc[:, 1:4].values.astype(np.float32)
        parent_ids = df.iloc[:, 5].values.astype(int)

    # map SWC node id → row index
    id_to_row = {nid: i for i, nid in enumerate(node_ids)}

    # convert parent SWC ids → row indices (-1 stays -1)
    parents = np.array([
        id_to_row[pid] if pid != -1 else -1
        for pid in parent_ids
    ])

    return coords, parents


def skeleton_segments(coords, parents, xi=0, yi=1):
    """
    Build line segments connecting each node to its parent
    for a 2D projection onto axes (xi, yi).

    Returns list of (start, end) pairs suitable for LineCollection.
    """
    segs = []
    for i, p in enumerate(parents):
        if p == -1:
            continue
        segs.append([
            [coords[i,  xi], coords[i,  yi]],
            [coords[p,  xi], coords[p,  yi]],
        ])
    return segs


def plot_skeleton_ax(ax, coords, parents, xi=0, yi=1):
    """Draw the skeleton on ax as thin grey lines + soma dot."""
    # center on soma (first node with parent=-1)
    root = np.where(parents == -1)[0][0]
    c    = coords - coords[root]

    segs = skeleton_segments(c, parents, xi=xi, yi=yi)
    lc   = LineCollection(segs, linewidths=0.4, colors='#444444', alpha=0.7)
    ax.add_collection(lc)

    # soma dot
    ax.scatter([c[root, xi]], [c[root, yi]],
               s=18, color='crimson', zorder=5, linewidths=0)

    ax.autoscale_view()
    ax.set_aspect('equal')
    ax.invert_yaxis()   # match image convention (y increases downward)
    ax.set_xticks([]); ax.set_yticks([])


# ── voxel helper ──────────────────────────────────────────────────────────────

def max_proj(voxels, axis):
    """Max-intensity projection along one axis → 2D image."""
    return voxels.max(axis=axis)


# ── data loader ───────────────────────────────────────────────────────────────

def load_one(df, cell_type, skel_dir):
    """Return swc_path for the first available neuron of a given type."""
    rows = df[df['type'] == cell_type]
    if rows.empty:
        raise ValueError(f"No neurons found for type '{cell_type}'")
    for _, row in rows.iterrows():
        path = os.path.join(skel_dir, row['filename'])
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"No SWC files on disk for type '{cell_type}'")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs('figures', exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)

    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} neurons from {CSV_PATH}")

    n_types = len(TYPES)
    n_cols  = 4   # skeleton + 3 voxel projections

    fig = plt.figure(figsize=((n_cols + 0.5) * 2.0, n_types * 2.0))
    gs  = gridspec.GridSpec(
        n_types, n_cols + 1,
        figure=fig,
        wspace=0.06, hspace=0.08,
        width_ratios=[0.2] + [1] * n_cols,
    )

    for row_i, cell_type in enumerate(TYPES):
        print(f"  Processing {cell_type}...", end=' ', flush=True)

        try:
            swc_path           = load_one(df, cell_type, SKEL_DIR)
            coords, parents    = load_swc(swc_path)
            voxels             = preprocess_neuron(
                swc_path,
                grid_size=64,
                cache_dir=CACHE_DIR,
                global_span=GLOBAL_SPAN_NEUPRINT,
            )
            print(f"nodes={len(coords)}  occupied voxels={voxels.sum()}")
        except Exception as e:
            print(f"SKIP ({e})")
            continue

        # ── type label ────────────────────────────────────────────────────────
        ax_lbl = fig.add_subplot(gs[row_i, 0])
        ax_lbl.text(0.5, 0.5, cell_type,
                    ha='center', va='center',
                    fontsize=11, fontweight='bold',
                    transform=ax_lbl.transAxes)
        ax_lbl.axis('off')

        # ── col 1: raw skeleton XY projection ────────────────────────────────
        ax_sk = fig.add_subplot(gs[row_i, 1])
        plot_skeleton_ax(ax_sk, coords, parents, xi=0, yi=1)
        ax_sk.set_facecolor('#f8f8f8')
        for spine in ax_sk.spines.values():
            spine.set_linewidth(0.5); spine.set_color('#aaaaaa')
        if row_i == 0:
            ax_sk.set_title(PROJ_LABELS[0], fontsize=9, pad=4)

        # ── cols 2-4: voxel projections ───────────────────────────────────────
        for col_i, axis in enumerate([2, 1, 0]):   # XY, XZ, YZ
            proj = max_proj(voxels, axis=axis)
            ax   = fig.add_subplot(gs[row_i, col_i + 2])
            ax.imshow(proj, cmap='gray_r', origin='lower', interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.5); spine.set_color('#aaaaaa')
            if row_i == 0:
                ax.set_title(PROJ_LABELS[col_i + 1], fontsize=9, pad=4)

    plt.savefig(OUT_PATH, dpi=200, bbox_inches='tight')
    print(f"\nSaved → {OUT_PATH}")

    # ── C2-only figure ────────────────────────────────────────────────────────
    fig2 = plt.figure(figsize=((n_cols + 0.5) * 2.0, 1 * 2.0))
    gs2  = gridspec.GridSpec(
        1, n_cols + 1,
        figure=fig2,
        wspace=0.06, hspace=0.08,
        width_ratios=[0.2] + [1] * n_cols,
    )

    print(f"  Processing C2 (single)...", end=' ', flush=True)
    try:
        swc_path        = load_one(df, 'C2', SKEL_DIR)
        coords, parents = load_swc(swc_path)
        voxels          = preprocess_neuron(
            swc_path,
            grid_size=64,
            cache_dir=CACHE_DIR,
            global_span=GLOBAL_SPAN_NEUPRINT,
        )
        print(f"nodes={len(coords)}  occupied voxels={voxels.sum()}")

        ax_lbl = fig2.add_subplot(gs2[0, 0])
        ax_lbl.text(0.5, 0.5, 'C2',
                    ha='center', va='center',
                    fontsize=11, fontweight='bold',
                    transform=ax_lbl.transAxes)
        ax_lbl.axis('off')

        ax_sk = fig2.add_subplot(gs2[0, 1])
        plot_skeleton_ax(ax_sk, coords, parents, xi=0, yi=1)
        ax_sk.set_facecolor('#f8f8f8')
        for spine in ax_sk.spines.values():
            spine.set_linewidth(0.5); spine.set_color('#aaaaaa')
        ax_sk.set_title(PROJ_LABELS[0], fontsize=9, pad=4)

        for col_i, axis in enumerate([2, 1, 0]):
            proj = max_proj(voxels, axis=axis)
            ax   = fig2.add_subplot(gs2[0, col_i + 2])
            ax.imshow(proj, cmap='gray_r', origin='lower', interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.5); spine.set_color('#aaaaaa')
            ax.set_title(PROJ_LABELS[col_i + 1], fontsize=9, pad=4)

    except Exception as e:
        print(f"SKIP ({e})")

    plt.savefig(OUT_PATH_C2, dpi=200, bbox_inches='tight')
    print(f"Saved → {OUT_PATH_C2}")


if __name__ == '__main__':
    main()
