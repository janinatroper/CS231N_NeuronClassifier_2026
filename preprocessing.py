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

GLOBAL_SPAN = 12000.0 # Approximate global anatomical span limit

# Empirical coordinate stats from 500-neuron sample of FlyWire medulla dataset
# Used by extract_cell_body_position (soma-based, legacy)
_POS_MEAN = np.array([509976.0, 281960.0, 183671.0], dtype=np.float32)
_POS_SCALE = np.array([776297.0, 263620.0, 216947.0], dtype=np.float32)

# Empirical stats computed from full dataset terminal centroids (type-6 endpoints)
_TERM_MEAN  = np.array([522735.0, 274228.9, 181898.0], dtype=np.float32)
_TERM_SCALE = np.array([247153.3,  55761.6,  34815.0], dtype=np.float32)

def extract_cell_body_position(file_path):
    """
    Returns normalized x,y,z of the root node (parent == -1) in anatomical space.
    Reflects neurons from the right hemisphere to the left so both sides are comparable.
    Centered by empirical mean and scaled by empirical range → values in [-1, 1].
    """
    try:
        df = pd.read_csv(file_path, sep=r'\s+', comment='#', header=None, engine='c')
        if len(df.columns) >= 7:
            root = df[df.iloc[:, 6] == -1]
            if len(root) > 0:
                xyz = root.iloc[0, 2:5].values.astype(np.float32)
                # Reflect right hemisphere neurons to left hemisphere
                if xyz[0] > _POS_MEAN[0]:
                    xyz[0] = 2 * _POS_MEAN[0] - xyz[0]
                return (xyz - _POS_MEAN) / _POS_SCALE
    except Exception:
        pass
    return np.zeros(3, dtype=np.float32)

def extract_terminal_position(file_path, cache_dir="voxel_cache"):
    """
    Returns normalized xyz centroid of type-6 (endpoint) nodes in anatomical space.
    Falls back to soma if no type-6 nodes exist.
    Reflects right hemisphere to left via midline before normalizing.
    Result is cached to disk so SWC is only read once across all epochs.
    """
    os.makedirs(cache_dir, exist_ok=True)
    basename = os.path.basename(file_path)
    cache_path = os.path.join(cache_dir, basename.replace('.swc', '_termpos.npy'))

    if os.path.exists(cache_path):
        try:
            return np.load(cache_path)
        except Exception:
            pass

    result = np.zeros(3, dtype=np.float32)
    try:
        df = pd.read_csv(file_path, sep=r'\s+', comment='#', header=None, engine='c')
        if len(df.columns) >= 7:
            endpoints = df[df.iloc[:, 1] == 6]
            if len(endpoints) > 0:
                xyz = endpoints.iloc[:, 2:5].values.astype(np.float32)
                centroid = np.mean(xyz, axis=0)
            else:
                # Fall back to soma (root node)
                root = df[df.iloc[:, 6] == -1]
                if len(root) > 0:
                    centroid = root.iloc[0, 2:5].values.astype(np.float32)
                else:
                    centroid = np.zeros(3, dtype=np.float32)

            # Reflect right hemisphere to left
            if centroid[0] > _TERM_MEAN[0]:
                centroid[0] = 2 * _TERM_MEAN[0] - centroid[0]

            result = (centroid - _TERM_MEAN) / _TERM_SCALE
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
