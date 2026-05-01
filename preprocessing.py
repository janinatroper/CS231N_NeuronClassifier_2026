import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import os

def parse_swc(file_path):
    try:
        df = pd.read_csv(file_path, sep=r'\s+', comment='#', header=None, engine='c')
        if len(df.columns) >= 7:
            return df.iloc[:, 2:5].values.astype(np.float32)
    except Exception:
        pass
    return np.array([])

def center_and_align(coords):
    if len(coords) < 3:
        return coords
    centroid = np.mean(coords, axis=0)
    centered = coords - centroid
    pca = PCA(n_components=3)
    aligned = pca.fit_transform(centered)
    return aligned

GLOBAL_SPAN = 12000.0

def voxelize(coords, grid_size=64):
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
    if os.path.exists(cache_path):
        try:
            return np.load(cache_path)
        except Exception:
            pass
    coords = parse_swc(swc_path)
    aligned_coords = center_and_align(coords)
    voxels = voxelize(aligned_coords, grid_size=grid_size)
    try:
        np.save(cache_path, voxels)
    except Exception:
        pass
    return voxels
