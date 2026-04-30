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
            # Extract X (2), Y (3), Z (4), radius (5) columns
            return df.iloc[:, 2:6].values.astype(np.float32)
    except Exception:
        pass
    return np.array([])

def center_and_align(coords):
    """
    Centers coords to origin and PCA aligns them.
    coords: Nx4 array (x, y, z, radius)
    """
    if len(coords) < 3:
        return coords

    xyz = coords[:, :3]
    radii = coords[:, 3:4]

    centroid = np.mean(xyz, axis=0)
    centered = xyz - centroid

    pca = PCA(n_components=3)
    aligned = pca.fit_transform(centered)

    return np.concatenate([aligned, radii], axis=1)

GLOBAL_SPAN = 12000.0 # Approximate global anatomical span limit

def voxelize(coords, grid_size=64):
    """
    Converts 3D coordinates into a radius-weighted grid of shape (grid_size, grid_size, grid_size).
    coords: Nx4 array (x, y, z, radius)
    """
    voxel_grid = np.zeros((grid_size, grid_size, grid_size), dtype=np.float32)

    if len(coords) == 0:
        return voxel_grid

    xyz = coords[:, :3]
    radii = coords[:, 3]

    xyz = xyz - np.mean(xyz, axis=0)
    xyz = xyz / GLOBAL_SPAN
    xyz = np.clip(xyz, -1.0, 1.0)

    norm_coords = (xyz + 1.0) / 2.0 * (grid_size - 1.001)
    indices = np.floor(norm_coords).astype(int)

    # Store normalized radius instead of binary 1.0
    norm_radii = np.log1p(radii) / np.log1p(radii.max() + 1e-6)
    np.maximum.at(voxel_grid, (indices[:, 0], indices[:, 1], indices[:, 2]), norm_radii)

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
