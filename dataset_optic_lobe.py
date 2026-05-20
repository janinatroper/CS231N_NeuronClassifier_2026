"""
Dataset for optic-lobe:v1.1 skeletons.

Differences from dataset_pos.py (FlyWire):
  - CSV has columns: type, body_id, filename
  - SWC path = skeleton_dir / filename
  - No midline flip (all neurons are right optic lobe)
  - Uses optic_lobe normalization stats
  - Returns (voxels, pos_6dim, label)
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from sklearn.model_selection import train_test_split

from preprocessing import preprocess_neuron, extract_soma_position, extract_terminal_position

DEFAULT_SKELETON_DIR = (
    "/oak/stanford/groups/trc/data/Janina/MedullaClassifier"
    "/optic_lobe_v1_1/skeletons"
)
DEFAULT_CACHE_DIR = (
    "/oak/stanford/groups/trc/data/Janina/MedullaClassifier"
    "/optic_lobe_v1_1/voxel_cache"
)


class OpticLobeDataset(Dataset):
    def __init__(self, df, skeleton_dir=DEFAULT_SKELETON_DIR,
                 cache_dir=DEFAULT_CACHE_DIR, grid_size=64, augment=False):
        self.df           = df.reset_index(drop=True)
        self.skeleton_dir = skeleton_dir
        self.cache_dir    = cache_dir
        self.grid_size    = grid_size
        self.augment      = augment

        unique_labels      = sorted(self.df['type'].unique())
        self.label_to_idx  = {label: i for i, label in enumerate(unique_labels)}
        self.idx_to_label  = {i: label for label, i in self.label_to_idx.items()}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        try:
            row       = self.df.iloc[idx]
            swc_path  = os.path.join(self.skeleton_dir, row['filename'])
            label_str = row['type']

            voxels   = preprocess_neuron(swc_path, grid_size=self.grid_size,
                                         cache_dir=self.cache_dir)
            soma     = extract_soma_position(swc_path,     cache_dir=self.cache_dir,
                                             flip_midline=False, dataset="optic_lobe")
            terminal = extract_terminal_position(swc_path, cache_dir=self.cache_dir,
                                                 flip_midline=False, dataset="optic_lobe")
            position = np.concatenate([soma, terminal])   # (6,)

            if self.augment:
                for axis in range(3):
                    if np.random.rand() > 0.5:
                        voxels = np.flip(voxels, axis=axis).copy()

            tensor_data  = torch.tensor(voxels).unsqueeze(0)           # (1, 64, 64, 64)
            tensor_pos   = torch.tensor(position, dtype=torch.float32)  # (6,)
            tensor_label = torch.tensor(self.label_to_idx[label_str], dtype=torch.long)

            return tensor_data, tensor_pos, tensor_label

        except Exception as e:
            print(f"[WARN] Skipping sample {idx}: {e}")
            return self.__getitem__((idx + 1) % len(self))


def prepare_optic_lobe_data(csv_path="optic_lobe_v1_1_neurons.csv",
                             skeleton_dir=DEFAULT_SKELETON_DIR,
                             cache_dir=DEFAULT_CACHE_DIR,
                             batch_size=16,
                             limit=None):
    """
    Loads the optic_lobe_v1_1 CSV, splits 80/10/10, returns DataLoaders.

    limit: if set, subsample this many neurons total (for quick test runs)
    """
    df = pd.read_csv(csv_path)
    df['type'] = df['type'].astype(str).str.strip()

    # Verify SWC files exist
    df['exists'] = df['filename'].apply(
        lambda f: os.path.exists(os.path.join(skeleton_dir, f))
    )
    missing = (~df['exists']).sum()
    if missing > 0:
        print(f"[warn] {missing} SWC files not found on disk — skipping")
    df = df[df['exists']].drop(columns='exists').copy()

    # Drop types with < 3 samples (can't stratify)
    counts = df['type'].value_counts()
    df = df[df['type'].isin(counts[counts >= 3].index)].copy()

    # Optional subsample for quick tests
    if limit is not None:
        df, _ = train_test_split(df, train_size=min(limit, len(df)),
                                 stratify=df['type'], random_state=42)
        df = df.reset_index(drop=True)

    # 80/10/10 stratified split
    train_val, test_df = train_test_split(df, test_size=0.1,
                                          stratify=df['type'], random_state=42)
    train_df, val_df   = train_test_split(train_val, test_size=0.1111,
                                          stratify=train_val['type'], random_state=42)

    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print(f"Classes: {df['type'].nunique()}")

    # Shared label mapping
    unique_labels = sorted(df['type'].unique())
    label_to_idx  = {label: i for i, label in enumerate(unique_labels)}

    # Class weights (inverse frequency, clamped at 5x)
    total  = len(train_df)
    counts = train_df['type'].value_counts().to_dict()
    weights = [total / (len(unique_labels) * counts.get(l, 1)) for l in unique_labels]
    class_weights = torch.clamp(torch.tensor(weights, dtype=torch.float32), max=5.0)

    def make_dataset(split_df, augment):
        ds = OpticLobeDataset(split_df, skeleton_dir=skeleton_dir,
                              cache_dir=cache_dir, augment=augment)
        ds.label_to_idx = label_to_idx
        ds.idx_to_label = {i: l for l, i in label_to_idx.items()}
        return ds

    train_ds = make_dataset(train_df, augment=True)
    val_ds   = make_dataset(val_df,   augment=False)
    test_ds  = make_dataset(test_df,  augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=4)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=4)

    return train_loader, val_loader, test_loader, class_weights, len(unique_labels), label_to_idx
