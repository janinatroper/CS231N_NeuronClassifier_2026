import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import os


# =============================================================================
# SWC FORMAT HELPER
# =============================================================================

def _read_swc(file_path):
    """
    Reads an SWC file and returns (xyz, parents, types_or_None).

    Handles two formats:
      7-col standard : id, type, x, y, z, radius, parent
      6-col neuprint  : id, x, y, z, radius, parent   (no type column)

    Returns
    -------
    xyz    : (N, 3) float32 array of coordinates, or empty array on failure
    parents: (N,)   array of parent IDs  (-1 = root)
    types  : (N,)   array of node types, or None if column absent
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
            # neuprint-python 0.6.x: id | x | y | z | radius | parent
            xyz     = df.iloc[:, 1:4].values.astype(np.float32)
            parents = df.iloc[:, 5].values
            return xyz, parents, None
    except Exception:
        pass
    return np.array([]), np.array([]), None


def _leaf_xyz(xyz, parents, types):
    """
    Returns xyz of terminal/endpoint nodes.
    Uses type-6 nodes if type column exists, otherwise finds leaf nodes
    (nodes whose ID does not appear as any other node's parent).
    """
    if types is not None:
        mask = (types == 6)
        if mask.any():
            return xyz[mask]

    # Fallback: leaf nodes = IDs that never appear as a parent
    n = len(parents)
    node_ids    = np.arange(1, n + 1)          # SWC IDs are 1-indexed
    parent_set  = set(parents[parents != -1].astype(int))
    leaf_mask   = np.array([i not in parent_set for i in node_ids])
    if leaf_mask.any():
        return xyz[leaf_mask]

    return xyz  # fallback: use all nodes


# =============================================================================
# PARSE / VOXELIZE
# =============================================================================

def parse_swc(file_path):
    """Returns (N, 3) xyz array from SWC file."""
    xyz, _, _ = _read_swc(file_path)
    return xyz


def center_and_align(coords):
    """Centers coords to origin and PCA-aligns to canonical orientation."""
    if len(coords) < 3:
        return coords
    centered = coords - np.mean(coords, axis=0)
    pca = PCA(n_components=3)
    return pca.fit_transform(centered)


# Per-dataset spatial extents (95th-pct individual neuron half-width).
# Pass the matching value to preprocess_neuron() / voxelize().
GLOBAL_SPAN_NEUPRINT = 16000.0   # neuprint optic-lobe:v1.1 coords
GLOBAL_SPAN_FLYWIRE  = 320000.0  # FlyWire 4 nm-voxel coords


def voxelize(coords, grid_size=64, global_span=GLOBAL_SPAN_NEUPRINT,
             bbox_norm=False):
    """Converts (N,3) coordinates into a binary (grid_size)^3 occupancy grid.

    bbox_norm=False (default): use fixed global_span — scale is preserved,
        so the CNN sees neurons at the same physical scale they were trained on.
    bbox_norm=True: scale each neuron to its own bounding box — every neuron
        fills the full grid regardless of physical size.  Loses absolute scale
        but makes representations comparable across datasets (useful for
        cross-dataset transfer experiments).
    """
    voxel_grid = np.zeros((grid_size, grid_size, grid_size), dtype=np.float32)
    if len(coords) == 0:
        return voxel_grid

    coords = coords - np.mean(coords, axis=0)

    if bbox_norm:
        # scale to the neuron's own extent — largest abs coord fills ±1
        span = np.max(np.abs(coords))
        if span < 1e-6:   # degenerate neuron (single point)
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
    """Full pipeline: SWC → PCA-aligned voxel grid. Result is cached.

    global_span : use GLOBAL_SPAN_NEUPRINT or GLOBAL_SPAN_FLYWIRE depending
                  on the coordinate system of the dataset.
    bbox_norm   : if True, scale each neuron to its own bounding box instead
                  of using global_span.  Cache files are named separately so
                  both modes can coexist in the same cache directory.
    """
    os.makedirs(cache_dir, exist_ok=True)

    # separate cache filenames for each mode so they don't collide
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


# =============================================================================
# POSITION STATS
# =============================================================================

# ── FlyWire optic-lobe (empirical, full dataset) ──────────────────────────────
_FLYWIRE_TERM_MEAN  = np.array([522735.0, 274228.9, 181898.0], dtype=np.float32)
_FLYWIRE_TERM_SCALE = np.array([247153.3,  55761.6,  34815.0], dtype=np.float32)
_FLYWIRE_SOMA_MEAN  = np.array([522725.5, 279187.7, 185037.9], dtype=np.float32)
_FLYWIRE_SOMA_SCALE = np.array([264156.9,  63467.5,  57130.4], dtype=np.float32)

# ── neuPrint optic-lobe:v1.1 (empirical, 29379 neurons) ──────────────────────
_OPTIC_TERM_MEAN  = np.array([17708.0, 33919.7, 33328.3], dtype=np.float32)
_OPTIC_TERM_SCALE = np.array([ 5167.8,  8868.7,  4025.4], dtype=np.float32)
_OPTIC_SOMA_MEAN  = np.array([16662.4, 34058.7, 34525.3], dtype=np.float32)
_OPTIC_SOMA_SCALE = np.array([ 6609.6,  9622.0,  6972.8], dtype=np.float32)

# ── neuPrint synapse centroids (empirical, 29379 neurons) ────────────────────
_NEUPRINT_POST_SYN_MEAN  = np.array([17922.0, 33887.1, 33564.4], dtype=np.float32)
_NEUPRINT_POST_SYN_SCALE = np.array([ 5144.7,  8826.7,  3919.1], dtype=np.float32)
_NEUPRINT_PRE_SYN_MEAN   = np.array([19403.6, 33397.9, 34772.9], dtype=np.float32)
_NEUPRINT_PRE_SYN_SCALE  = np.array([ 5180.9,  8326.1,  4005.2], dtype=np.float32)

# ── FlyWire synapse centroids (empirical, 66690 neurons, materialization v783) ─
_FLYWIRE_POST_SYN_MEAN  = np.array([523187.6, 274213.4, 182816.0], dtype=np.float32)
_FLYWIRE_POST_SYN_SCALE = np.array([246446.3,  56003.4,  35212.9], dtype=np.float32)
_FLYWIRE_PRE_SYN_MEAN   = np.array([523246.5, 271822.6, 188334.8], dtype=np.float32)
_FLYWIRE_PRE_SYN_SCALE  = np.array([235586.6,  53328.2,  34010.0], dtype=np.float32)


# =============================================================================
# POSITION EXTRACTION
# =============================================================================

def extract_soma_position(file_path, cache_dir="voxel_cache",
                           flip_midline=True, dataset="flywire"):
    """
    Returns normalized xyz of the root node (parent == -1).

    flip_midline : False for single-hemisphere data (e.g. optic-lobe:v1.1)
    dataset      : "flywire" or "optic_lobe"
    """
    os.makedirs(cache_dir, exist_ok=True)
    suffix     = f"_soma_{dataset}{'_noflip' if not flip_midline else ''}.npy"
    cache_path = os.path.join(cache_dir,
                              os.path.basename(file_path).replace('.swc', suffix))

    if os.path.exists(cache_path):
        try:
            return np.load(cache_path)
        except Exception:
            pass

    pos_mean  = _OPTIC_SOMA_MEAN  if dataset == "optic_lobe" else _FLYWIRE_SOMA_MEAN
    pos_scale = _OPTIC_SOMA_SCALE if dataset == "optic_lobe" else _FLYWIRE_SOMA_SCALE

    result = np.zeros(3, dtype=np.float32)
    try:
        xyz, parents, _ = _read_swc(file_path)
        if len(xyz) > 0:
            root_mask = (parents == -1)
            if root_mask.any():
                soma = xyz[root_mask][0]
                if flip_midline and soma[0] > pos_mean[0]:
                    soma[0] = 2 * pos_mean[0] - soma[0]
                result = (soma - pos_mean) / pos_scale
    except Exception:
        pass

    try:
        np.save(cache_path, result)
    except Exception:
        pass

    return result


def extract_terminal_position(file_path, cache_dir="voxel_cache",
                               flip_midline=True, dataset="flywire"):
    """
    Returns normalized xyz centroid of terminal/endpoint nodes.

    Uses type-6 nodes if available; falls back to leaf nodes for 6-col format.
    flip_midline : False for single-hemisphere data (e.g. optic-lobe:v1.1)
    dataset      : "flywire" or "optic_lobe"
    """
    os.makedirs(cache_dir, exist_ok=True)
    suffix     = f"_termpos_{dataset}{'_noflip' if not flip_midline else ''}.npy"
    cache_path = os.path.join(cache_dir,
                              os.path.basename(file_path).replace('.swc', suffix))

    if os.path.exists(cache_path):
        try:
            return np.load(cache_path)
        except Exception:
            pass

    term_mean  = _OPTIC_TERM_MEAN  if dataset == "optic_lobe" else _FLYWIRE_TERM_MEAN
    term_scale = _OPTIC_TERM_SCALE if dataset == "optic_lobe" else _FLYWIRE_TERM_SCALE

    result = np.zeros(3, dtype=np.float32)
    try:
        xyz, parents, types = _read_swc(file_path)
        if len(xyz) > 0:
            endpoints = _leaf_xyz(xyz, parents, types)
            centroid  = np.mean(endpoints, axis=0)

            if flip_midline and centroid[0] > term_mean[0]:
                centroid[0] = 2 * term_mean[0] - centroid[0]

            result = (centroid - term_mean) / term_scale
    except Exception:
        pass

    try:
        np.save(cache_path, result)
    except Exception:
        pass

    return result


# =============================================================================
# SYNAPSE-BASED POSITION (neuPrint and FlyWire)
# =============================================================================

# Per-dataset normalization stats used by extract_synapse_position
_SYN_STATS = {
    'neuprint': {
        'post_mean':  _NEUPRINT_POST_SYN_MEAN,
        'post_scale': _NEUPRINT_POST_SYN_SCALE,
        'pre_mean':   _NEUPRINT_PRE_SYN_MEAN,
        'pre_scale':  _NEUPRINT_PRE_SYN_SCALE,
        'id_col':     'body_id',
    },
    'flywire': {
        'post_mean':  _FLYWIRE_POST_SYN_MEAN,
        'post_scale': _FLYWIRE_POST_SYN_SCALE,
        'pre_mean':   _FLYWIRE_PRE_SYN_MEAN,
        'pre_scale':  _FLYWIRE_PRE_SYN_SCALE,
        'id_col':     'root_id',
    },
}


def extract_synapse_position(neuron_id, synapse_lookup, dataset='neuprint'):
    """
    Returns a normalized 6-dim position vector from synapse centroids:
        [post_x, post_y, post_z,  pre_x, pre_y, pre_z]
    where post = input (postsynaptic) centroid, pre = output (presynaptic) centroid.

    neuron_id      : body_id (neuPrint) or root_id (FlyWire)
    synapse_lookup : dict keyed by neuron_id → {post_x, post_y, post_z, pre_x, pre_y, pre_z}
                     Built from the synapse CSV via .set_index(id_col).to_dict('index')
    dataset        : 'neuprint' or 'flywire' — selects normalization stats
    """
    stats = _SYN_STATS[dataset]
    r = synapse_lookup.get(int(neuron_id) if dataset == 'neuprint' else str(neuron_id))
    if r is None:
        return np.zeros(6, dtype=np.float32)

    post = np.array([r['post_x'], r['post_y'], r['post_z']], dtype=np.float32)
    pre  = np.array([r['pre_x'],  r['pre_y'],  r['pre_z']],  dtype=np.float32)

    post_norm = (post - stats['post_mean'])  / (stats['post_scale'] + 1e-8)
    pre_norm  = (pre  - stats['pre_mean'])   / (stats['pre_scale']  + 1e-8)

    return np.concatenate([post_norm, pre_norm]).astype(np.float32)


# =============================================================================
# LEGACY ALIAS (kept for backward compat with old FlyWire code)
# =============================================================================

def extract_cell_body_position(file_path):
    return extract_soma_position(file_path, flip_midline=True, dataset="flywire")


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else None
    if path:
        voxels = preprocess_neuron(path)
        print(f"Voxel shape: {voxels.shape}, non-zero: {int(np.sum(voxels))}")
        xyz, parents, types = _read_swc(path)
        print(f"Nodes: {len(xyz)}, format: {'7-col' if types is not None else '6-col'}")
        soma = extract_soma_position(path, flip_midline=False, dataset="optic_lobe")
        term = extract_terminal_position(path, flip_midline=False, dataset="optic_lobe")
        print(f"Soma (raw):     {soma}")
        print(f"Terminal (raw): {term}")
