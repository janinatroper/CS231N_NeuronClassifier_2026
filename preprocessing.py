import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import os

def parse_swc(file_path):
    """
    Parses an SWC file safely and incredibly fast using the Pandas C-engine.
    """
    try:
        # Standard SWC column format: id, type, x, y, z, radius, parent
        df = pd.read_csv(file_path, sep=r'\s+', comment='#', header=None, engine='c')
        if len(df.columns) >= 7:
            # Extract just X (2), Y (3), Z (4) columns
            return df.iloc[:, 2:5].values.astype(np.float32)
    except Exception:
        pass
    return np.array([])

def center_and_align(coords):
    """
    Centers coords to origin and PCA aligns them.
    """
    if len(coords) < 3:
        return coords

    centroid = np.mean(coords, axis=0)
    centered = coords - centroid

    pca = PCA(n_components=3)
    aligned = pca.fit_transform(centered)

    return aligned

GLOBAL_SPAN = 12000.0  # Approximate global anatomical span (FlyWire units)

# ── FlyWire medulla stats (empirical, 500-neuron sample) ──────────────────────
_FLYWIRE_POS_MEAN   = np.array([509976.0, 281960.0, 183671.0], dtype=np.float32)
_FLYWIRE_POS_SCALE  = np.array([776297.0, 263620.0, 216947.0], dtype=np.float32)
_FLYWIRE_TERM_MEAN  = np.array([522735.0, 274228.9, 181898.0], dtype=np.float32)
_FLYWIRE_TERM_SCALE = np.array([247153.3,  55761.6,  34815.0], dtype=np.float32)

# ── optic-lobe:v1.1 stats ─────────────────────────────────────────────────────
# TODO: run compute_pos_stats.py on optic_lobe_v1_1/skeletons and paste output here
_OPTIC_TERM_MEAN  = np.array([0.0, 0.0, 0.0], dtype=np.float32)  # placeholder
_OPTIC_TERM_SCALE = np.array([1.0, 1.0, 1.0], dtype=np.float32)  # placeholder
_OPTIC_SOMA_MEAN  = np.array([0.0, 0.0, 0.0], dtype=np.float32)  # placeholder
_OPTIC_SOMA_SCALE = np.array([1.0, 1.0, 1.0], dtype=np.float32)  # placeholder


def extract_soma_position(file_path, cache_dir="voxel_cache",
                          flip_midline=True, dataset="flywire"):
    """
    Returns normalized xyz of the root node (parent == -1) in anatomical space.

    flip_midline: set False for single-hemisphere datasets (e.g. optic-lobe:v1.1)
    dataset:      "flywire" or "optic_lobe"
    """
    os.makedirs(cache_dir, exist_ok=True)
    basename = os.path.basename(file_path)
    suffix = f"_soma_{dataset}{'_noflip' if not flip_midline else ''}.npy"
    cache_path = os.path.join(cache_dir, basename.replace('.swc', suffix))

    if os.path.exists(cache_path):
        try:
            return np.load(cache_path)
        except Exception:
            pass

    pos_mean  = _OPTIC_SOMA_MEAN  if dataset == "optic_lobe" else _FLYWIRE_POS_MEAN
    pos_scale = _OPTIC_SOMA_SCALE if dataset == "optic_lobe" else _FLYWIRE_POS_SCALE

    result = np.zeros(3, dtype=np.float32)
    try:
        df = pd.read_csv(file_path, sep=r'\s+', comment='#', header=None, engine='c')
        if len(df.columns) >= 7:
            root = df[df.iloc[:, 6] == -1]
            if len(root) > 0:
                xyz = root.iloc[0, 2:5].values.astype(np.float32)
                if flip_midline and xyz[0] > pos_mean[0]:
                    xyz[0] = 2 * pos_mean[0] - xyz[0]
                result = (xyz - pos_mean) / pos_scale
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
    Returns normalized xyz centroid of type-6 (endpoint) nodes in anatomical space.
    Falls back to soma if no type-6 nodes exist.

    flip_midline: set False when all neurons are from one hemisphere
                  (e.g. optic-lobe:v1.1 is right optic lobe only)
    dataset:      "flywire" or "optic_lobe" — selects which stats to normalize with
    """
    os.makedirs(cache_dir, exist_ok=True)
    basename = os.path.basename(file_path)
    suffix = f"_termpos_{dataset}{'_noflip' if not flip_midline else ''}.npy"
    cache_path = os.path.join(cache_dir, basename.replace('.swc', suffix))

    if os.path.exists(cache_path):
        try:
            return np.load(cache_path)
        except Exception:
            pass

    term_mean  = _OPTIC_TERM_MEAN  if dataset == "optic_lobe" else _FLYWIRE_TERM_MEAN
    term_scale = _OPTIC_TERM_SCALE if dataset == "optic_lobe" else _FLYWIRE_TERM_SCALE

    result = np.zeros(3, dtype=np.float32)
    try:
        df = pd.read_csv(file_path, sep=r'\s+', comment='#', header=None, engine='c')
        if len(df.columns) >= 7:
            endpoints = df[df.iloc[:, 1] == 6]
            if len(endpoints) > 0:
                xyz = endpoints.iloc[:, 2:5].values.astype(np.float32)
                centroid = np.mean(xyz, axis=0)
            else:
                root = df[df.iloc[:, 6] == -1]
                if len(root) > 0:
                    centroid = root.iloc[0, 2:5].values.astype(np.float32)
                else:
                    centroid = np.zeros(3, dtype=np.float32)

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

def voxelize(coords, grid_size=64):
    """
    Converts 3D coordinates into a binary grid of shape (grid_size, grid_size, grid_size).
    """
    voxel_grid = np.zeros((grid_size, grid_size, grid_size), dtype=np.float32)

    if len(coords) == 0:
        return voxel_grid

    coords = coords - np.mean(coords, axis=0)
    coords = coords / GLOBAL_SPAN
    coords = np.clip(coords, -1.0, 1.0)

    norm_coords = (coords + 1.0) / 2.0 * (grid_size - 1.001)
    indices = np.floor(norm_coords).astype(int)

    voxel_grid[indices[:, 0], indices[:, 1], indices[:, 2]] = 1.0

    return voxel_grid

def preprocess_neuron(swc_path, grid_size=64, cache_dir="voxel_cache"):
    os.makedirs(cache_dir, exist_ok=True)
    basename = os.path.basename(swc_path)
    cache_filename = basename.replace('.swc', f'_voxels_{grid_size}.npy')
    cache_path = os.path.join(cache_dir, cache_filename)
    
    # 1. Huge speedup: Return pre-cached voxels if already computed
    if os.path.exists(cache_path):
        try:
            return np.load(cache_path)
        except Exception:
            pass # Rerun cleanly if file corrupted
            
    coords = parse_swc(swc_path)
    aligned_coords = center_and_align(coords)
    voxels = voxelize(aligned_coords, grid_size=grid_size)
    
    # 2. Save computed grid purely locally to drastically speed up future epochs
    try:
        np.save(cache_path, voxels)
    except Exception:
        pass
        
    return voxels

if __name__ == "__main__":
    import glob
    test_files = glob.glob('swc_data/*.swc')
    if test_files:
        print(f"Testing on {test_files[0]}")
        voxels = preprocess_neuron(test_files[0])
        print(f"Voxel shape: {voxels.shape}")
        print(f"Non-zero voxels: {np.sum(voxels)}")
