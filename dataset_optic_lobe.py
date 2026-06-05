"""
dataset_optic_lobe.py — PyTorch Dataset for neuPrint optic lobe neuron skeletons.

Each sample returns:
    voxels   : (1, 64, 64, 64) binary occupancy tensor
    position : (6,) normalized synapse centroid vector [post(3), pre(3)]
    label    : int class index

Usage:
    ds = OpticLobeDataset(df, skeleton_dir="...", cache_dir="...", synapse_df=syn_df)
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from sklearn.model_selection import train_test_split

from preprocessing import (preprocess_neuron, extract_synapse_position,
                            GLOBAL_SPAN_NEUPRINT)

# ── Dataset config ────────────────────────────────────────────────────────────
# Skeleton and cache dirs default to env vars so they're easy to override
# without editing code (e.g. on a cluster or cloud).
# Pass --skeleton-dir / --cache-dir to train_optic_lobe_cv.py to override.
DATASET_CONFIGS = {
    "neuprint": {
        "skeleton_dir": os.environ.get("NEUPRINT_SKEL_DIR", "skeletons/"),
        "cache_dir":    os.environ.get("NEUPRINT_CACHE_DIR", "voxel_cache/"),
        "flip_midline": False,   # right hemisphere only — no flip needed
        "syn_id_col":   "body_id",
        "csv":          "neuprint_optic_lobe_neurons.csv",
        "global_span":  GLOBAL_SPAN_NEUPRINT,
    },
}


class OpticLobeDataset(Dataset):
    """
    Loads neuPrint neuron skeletons and returns voxel grids + position vectors.

    Parameters
    ----------
    df           : DataFrame with columns [filename, type, body_id]
    skeleton_dir : directory containing .swc files
    cache_dir    : directory to store/load cached voxel grids
    augment      : if True, randomly flip voxel axes during training
    bbox_norm    : if True, scale each neuron to its own bounding box
    synapse_df   : DataFrame from neuprint_synapse_positions.csv
    """
    def __init__(self, df, skeleton_dir, cache_dir,
                 flip_midline=False,
                 syn_id_col="body_id",
                 grid_size=64,
                 augment=False,
                 global_span=GLOBAL_SPAN_NEUPRINT,
                 bbox_norm=False,
                 synapse_df=None,
                 # unused kwargs kept for backward compat
                 pos_dataset=None, syn_dataset=None):

        self.df           = df.reset_index(drop=True)
        self.skeleton_dir = skeleton_dir
        self.cache_dir    = cache_dir
        self.grid_size    = grid_size
        self.augment      = augment
        self.global_span  = global_span
        self.bbox_norm    = bbox_norm

        # Build O(1) lookup: body_id (int) → synapse row dict
        if synapse_df is not None:
            tmp = synapse_df.copy()
            tmp[syn_id_col] = tmp[syn_id_col].astype(int)
            self.synapse_lookup = tmp.set_index(syn_id_col).to_dict('index')
        else:
            self.synapse_lookup = None

        unique_labels     = sorted(self.df['type'].unique())
        self.label_to_idx = {label: i for i, label in enumerate(unique_labels)}
        self.idx_to_label = {i: label for label, i in self.label_to_idx.items()}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        try:
            row      = self.df.iloc[idx]
            swc_path = os.path.join(self.skeleton_dir, row['filename'])

            # voxelize the skeleton (uses cache if available)
            voxels = preprocess_neuron(swc_path,
                                       grid_size=self.grid_size,
                                       cache_dir=self.cache_dir,
                                       global_span=self.global_span,
                                       bbox_norm=self.bbox_norm)

            # 6-dim position vector from synapse centroids
            if self.synapse_lookup is not None:
                position = extract_synapse_position(row['body_id'], self.synapse_lookup)
            else:
                position = np.zeros(6, dtype=np.float32)  # zero if no synapse CSV

            # random axis flips during training (augmentation)
            if self.augment:
                for axis in range(3):
                    if np.random.rand() > 0.5:
                        voxels = np.flip(voxels, axis=axis).copy()

            return (
                torch.tensor(voxels).unsqueeze(0),             # (1, 64, 64, 64)
                torch.tensor(position, dtype=torch.float32),    # (6,)
                torch.tensor(self.label_to_idx[row['type']], dtype=torch.long),
            )

        except Exception as e:
            print(f"[WARN] Skipping sample {idx}: {e}")
            return self.__getitem__((idx + 1) % len(self))
