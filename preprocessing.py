import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import os


# ── SWC parser ────────────────────────────────────────────────────────────────
# Handles the two SWC formats we encounter:
#   7-col (standard): id, type, x, y, z, radius, parent
#   6-col (neuPrint): id, x, y, z, radius, parent  (no type column)
def _read_swc(file_path):
    """
    Parse an SWC skeleton file.

    Returns
    -------
    xyz     : (N, 3) float32 — 3D coordinates of each node
    parents : (N,)   int    — parent node index per row (-1 = root/soma)
    types   : (N,)   int or None — node type labels (None for 6-col neuPrint format)
    """
    try:
        df = pd.read_csv(file_path, sep=r'\s+', comment='#',
                         header=None, engine='c')
        n = len(df.columns)
        if n >= 7:
            # Standard SWC: id | type | x | y | z | radius | parent
            xyz     = df.iloc[:, 2:5].values.astype(np.float32)
            parents = df.iloc[:, 6].values
            types   = df.iloc[:, 1].values
            return xyz, parents, types
        elif n == 6:
            # neuPrint 6-col: id | x | y | z | radius | parent
            xyz     = df.iloc[:, 1:4].values.astype(np.float32)
            parents = df.iloc[:, 5].values
            return xyz, parents, None
    except Exception:
        pass
    return np.array([]), np.array([]), None


# ── voxelization pipeline ─────────────────────────────────────────────────────

def parse_swc(file_path):
    """Returns (N, 3) xyz array of skeleton node coordinates."""
    xyz, _, _ = _read_swc(file_path)
    return xyz


def center_and_align(coords):
    """Centers on the centroid and PCA-aligns to a canonical orientation."""
    if len(coords) < 3:
        return coords
    centered = coords - np.mean(coords, axis=0)
    pca      = PCA(n_components=3)
    return pca.fit_transform(centered)


# Global bounding box half-width for neuPrint (95th-percentile neuron half-width).
# Maps skeleton coordinates into [-1, 1] before rasterizing → ~500 nm/voxel at 64³.
GLOBAL_SPAN_NEUPRINT = 16000.0


def voxelize(coords, grid_size=64, global_span=GLOBAL_SPAN_NEUPRINT,
             bbox_norm=False):
    """
    Convert (N, 3) skeleton coordinates into a binary (grid_size)^3 occupancy grid.

    bbox_norm=False : use fixed global_span — all neurons are at the same physical scale.
    bbox_norm=True  : scale each neuron to fill its own bounding box — makes
                      representations scale-invariant (used in the paper's final models).
    """
    voxel_grid = np.zeros((grid_size, grid_size, grid_size), dtype=np.float32)
    if len(coords) == 0:
        return voxel_grid

    coords = coords - np.mean(coords, axis=0)

    if bbox_norm:
        # scale so largest coordinate fills ±1
        span = np.max(np.abs(coords))
        if span < 1e-6:   # degenerate single-point neuron
            return voxel_grid
    else:
        span = global_span

    coords = np.clip(coords / span, -1.0, 1.0)

    norm_coords = (coords + 1.0) / 2.0 * (grid_size - 1.001)
    indices     = np.floor(norm_coords).astype(int)

    voxel_grid[indices[:, 0], indices[:, 1], indices[:, 2]] = 1.0
    return voxel_grid


def preprocess_neuron(swc_path, grid_size=64, cache_dir="voxel_cache",
                      global_span=GLOBAL_SPAN_NEUPRINT, bbox_norm=False):
    """
    Full pipeline: SWC file → centered + PCA-aligned → binary voxel grid.
    Result is cached to disk so voxelization only runs once per neuron.
    """
    os.makedirs(cache_dir, exist_ok=True)

    # use different cache filenames for bbox vs fixed-span so they don't collide
    if bbox_norm:
        suffix = f'_voxels_{grid_size}_bbox.npy'
    else:
        span_tag = int(global_span)
        suffix   = f'_voxels_{grid_size}_span{span_tag}.npy'

    cache_path = os.path.join(
        cache_dir,
        os.path.basename(swc_path).replace('.swc', suffix)
    )

    if os.path.exists(cache_path):
        try:
            return np.load(cache_path)
        except Exception:
            pass

    coords  = parse_swc(swc_path)
    aligned = center_and_align(coords)
    voxels  = voxelize(aligned, grid_size=grid_size,
                       global_span=global_span, bbox_norm=bbox_norm)

    try:
        np.save(cache_path, voxels)
    except Exception:
        pass

    return voxels


# ── synapse-based position feature ────────────────────────────────────────────
# The 6-dim position vector encodes where in the brain a neuron sends and
# receives signals — a strong cue for cell type in the laminar optic lobe.
# Values are z-score normalized using empirical stats from all 29,379 neurons.

_NEUPRINT_POST_SYN_MEAN  = np.array([17922.0, 33887.1, 33564.4], dtype=np.float32)
_NEUPRINT_POST_SYN_SCALE = np.array([ 5144.7,  8826.7,  3919.1], dtype=np.float32)
_NEUPRINT_PRE_SYN_MEAN   = np.array([19403.6, 33397.9, 34772.9], dtype=np.float32)
_NEUPRINT_PRE_SYN_SCALE  = np.array([ 5180.9,  8326.1,  4005.2], dtype=np.float32)


def extract_synapse_position(neuron_id, synapse_lookup):
    """
    Returns a normalized 6-dim position vector [post_x, post_y, post_z, pre_x, pre_y, pre_z].

    post = postsynaptic centroid (where the neuron receives input)
    pre  = presynaptic centroid  (where the neuron sends output)

    neuron_id      : int body_id from neuPrint
    synapse_lookup : dict built from neuprint_synapse_positions.csv
                     {body_id → {post_x, post_y, post_z, pre_x, pre_y, pre_z}}
    """
    r = synapse_lookup.get(int(neuron_id))
    if r is None:
        return np.zeros(6, dtype=np.float32)  # neuron not in synapse table

    post = np.array([r['post_x'], r['post_y'], r['post_z']], dtype=np.float32)
    pre  = np.array([r['pre_x'],  r['pre_y'],  r['pre_z']],  dtype=np.float32)

    post_norm = (post - _NEUPRINT_POST_SYN_MEAN)  / (_NEUPRINT_POST_SYN_SCALE + 1e-8)
    pre_norm  = (pre  - _NEUPRINT_PRE_SYN_MEAN)   / (_NEUPRINT_PRE_SYN_SCALE  + 1e-8)

    return np.concatenate([post_norm, pre_norm]).astype(np.float32)


if __name__ == "__main__":
    # Quick test: python preprocessing.py path/to/neuron.swc
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else None
    if path:
        voxels = preprocess_neuron(path)
        print(f"Voxel shape: {voxels.shape}, occupied voxels: {int(np.sum(voxels))}")
        xyz, parents, types = _read_swc(path)
        print(f"Nodes: {len(xyz)}, format: {'7-col' if types is not None else '6-col neuPrint'}")
