"""
Dataset for optic lobe skeletons — supports both FlyWire and neuPrint formats.

FlyWire  (7-col SWC, standard format): flyWire_optic_lobe_data/
neuPrint (6-col SWC, no type column):  neuPrint_optic_lobe_data/

Format is auto-detected from the SWC file; no manual toggle needed.
Returns (voxels, pos_6dim, label) for all variants.

Usage:
    prepare_optic_lobe_data(dataset="flywire")   # flyWire_optic_lobe_data
    prepare_optic_lobe_data(dataset="neuprint")  # neuPrint_optic_lobe_data
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from sklearn.model_selection import train_test_split

from preprocessing import (preprocess_neuron, extract_soma_position, extract_terminal_position,
                           extract_synapse_position,
                           GLOBAL_SPAN_NEUPRINT, GLOBAL_SPAN_FLYWIRE)

# ── Oak paths ─────────────────────────────────────────────────────────────────
_OAK_BASE = "/oak/stanford/groups/trc/data/Janina/MedullaClassifier"

DATASET_CONFIGS = {
    "flywire": {
        "skeleton_dir": f"{_OAK_BASE}/flyWire_optic_lobe_data",           # files directly here
        "cache_dir":    f"{_OAK_BASE}/flyWire_optic_lobe_data/voxel_cache",
        "flip_midline": True,   # dataset has both left+right lobes — fold onto one side
        "pos_dataset":  "flywire",
        "csv":          "flywire_optic_lobe_neurons.csv",
        "global_span":  GLOBAL_SPAN_FLYWIRE,   # 4 nm-voxel coords
    },
    "neuprint": {
        "skeleton_dir": f"{_OAK_BASE}/neuPrint_optic_lobe_data/skeletons", # files in skeletons/
        "cache_dir":    f"{_OAK_BASE}/neuPrint_optic_lobe_data/voxel_cache",
        "flip_midline": False,
        "pos_dataset":  "optic_lobe",
        "csv":          "neuprint_optic_lobe_neurons.csv",
        "global_span":  GLOBAL_SPAN_NEUPRINT,  # neuprint coords
    },
}


class OpticLobeDataset(Dataset):
    def __init__(self, df, skeleton_dir, cache_dir,
                 flip_midline=False, pos_dataset="flywire",
                 grid_size=64, augment=False,
                 global_span=GLOBAL_SPAN_NEUPRINT,
                 synapse_df=None):
        self.df           = df.reset_index(drop=True)
        self.skeleton_dir = skeleton_dir
        self.cache_dir    = cache_dir
        self.flip_midline = flip_midline
        self.pos_dataset  = pos_dataset
        self.grid_size    = grid_size
        self.augment      = augment
        self.global_span  = global_span
        # Build O(1) lookup dict from synapse DataFrame if provided
        if synapse_df is not None:
            self.synapse_lookup = synapse_df.set_index('body_id').to_dict('index')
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

            voxels = preprocess_neuron(swc_path, grid_size=self.grid_size,
                                       cache_dir=self.cache_dir,
                                       global_span=self.global_span)

            if self.synapse_lookup is not None:
                # Synapse-based position: [post_centroid(3), pre_centroid(3)]
                position = extract_synapse_position(row['body_id'], self.synapse_lookup)
            else:
                # Skeleton-based position: [soma(3), terminal_centroid(3)]
                soma     = extract_soma_position(swc_path,     cache_dir=self.cache_dir,
                                                 flip_midline=self.flip_midline,
                                                 dataset=self.pos_dataset)
                terminal = extract_terminal_position(swc_path, cache_dir=self.cache_dir,
                                                     flip_midline=self.flip_midline,
                                                     dataset=self.pos_dataset)
                position = np.concatenate([soma, terminal])   # (6,)

            if self.augment:
                for axis in range(3):
                    if np.random.rand() > 0.5:
                        voxels = np.flip(voxels, axis=axis).copy()

            return (
                torch.tensor(voxels).unsqueeze(0),            # (1, 64, 64, 64)
                torch.tensor(position, dtype=torch.float32),   # (6,)
                torch.tensor(self.label_to_idx[row['type']], dtype=torch.long),
            )
        except Exception as e:
            print(f"[WARN] Skipping sample {idx}: {e}")
            return self.__getitem__((idx + 1) % len(self))


def load_optic_lobe_df(dataset="neuprint", csv_path=None):
    """
    Returns (df, cfg, label_to_idx) without any train/val/test split.
    Use this with StratifiedKFold for cross-validation.
    """
    cfg  = DATASET_CONFIGS[dataset]
    csv  = csv_path or cfg["csv"]
    skel = cfg["skeleton_dir"]

    df = pd.read_csv(csv)
    df['type'] = df['type'].astype(str).str.strip()

    df['exists'] = df['filename'].apply(lambda f: os.path.exists(os.path.join(skel, f)))
    missing = (~df['exists']).sum()
    if missing:
        print(f"[warn] {missing} SWC files missing — skipping")
    df = df[df['exists']].drop(columns='exists').copy()

    counts = df['type'].value_counts()
    df = df[df['type'].isin(counts[counts >= 3].index)].reset_index(drop=True)

    unique_labels = sorted(df['type'].unique())
    label_to_idx  = {label: i for i, label in enumerate(unique_labels)}

    print(f"[dataset] {dataset.upper()} | {len(df)} neurons | {len(unique_labels)} classes")
    return df, cfg, label_to_idx


def prepare_optic_lobe_data(dataset="neuprint",
                             csv_path=None,
                             batch_size=16,
                             limit=None,
                             synapse_csv=None):
    """
    Loads skeleton CSV for the chosen dataset, splits 80/10/10, returns DataLoaders.

    dataset     : "flywire" or "neuprint"
    csv_path    : override the default CSV path
    limit       : subsample N neurons total (for quick test runs)
    synapse_csv : path to neuprint_synapse_positions.csv; if provided, uses
                  synapse centroids [post(3), pre(3)] instead of soma+terminal
    """
    cfg = DATASET_CONFIGS[dataset]

    csv   = csv_path or cfg["csv"]
    skel  = cfg["skeleton_dir"]
    cache = cfg["cache_dir"]

    print(f"[dataset] {dataset.upper()} | skeletons: {skel}")

    df = pd.read_csv(csv)
    df['type'] = df['type'].astype(str).str.strip()

    # Verify files exist
    df['exists'] = df['filename'].apply(lambda f: os.path.exists(os.path.join(skel, f)))
    missing = (~df['exists']).sum()
    if missing:
        print(f"[warn] {missing} SWC files missing — skipping")
    df = df[df['exists']].drop(columns='exists').copy()

    # Drop classes with < 3 samples
    counts = df['type'].value_counts()
    df = df[df['type'].isin(counts[counts >= 3].index)].copy()

    # Subsample
    if limit is not None:
        df, _ = train_test_split(df, train_size=min(limit, len(df)),
                                 stratify=df['type'], random_state=42)
        df = df.reset_index(drop=True)

    # 80/10/10 split
    train_val, test_df = train_test_split(df, test_size=0.1,
                                          stratify=df['type'], random_state=42)
    train_df, val_df   = train_test_split(train_val, test_size=0.1111,
                                          stratify=train_val['type'], random_state=42)

    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)} | Classes: {df['type'].nunique()}")

    unique_labels = sorted(df['type'].unique())
    label_to_idx  = {label: i for i, label in enumerate(unique_labels)}

    # Inverse-frequency class weights, clamped at 5x
    total   = len(train_df)
    counts  = train_df['type'].value_counts().to_dict()
    weights = [total / (len(unique_labels) * counts.get(l, 1)) for l in unique_labels]
    class_weights = torch.clamp(torch.tensor(weights, dtype=torch.float32), max=5.0)

    # Load synapse positions if provided
    synapse_df = None
    if synapse_csv and os.path.exists(synapse_csv):
        synapse_df = pd.read_csv(synapse_csv)
        print(f"[pos] Using synapse centroids from {synapse_csv} ({len(synapse_df)} neurons)")
    elif synapse_csv:
        print(f"[warn] synapse_csv not found: {synapse_csv} — falling back to soma+terminal")

    def make_ds(split_df, augment):
        ds = OpticLobeDataset(
            split_df,
            skeleton_dir=skel,
            cache_dir=cache,
            flip_midline=cfg["flip_midline"],
            pos_dataset=cfg["pos_dataset"],
            augment=augment,
            global_span=cfg["global_span"],
            synapse_df=synapse_df,   # dict conversion happens inside __init__
        )
        ds.label_to_idx = label_to_idx
        ds.idx_to_label = {i: l for l, i in label_to_idx.items()}
        return ds

    train_loader = DataLoader(make_ds(train_df, True),  batch_size=batch_size,
                              shuffle=True,  num_workers=4)
    val_loader   = DataLoader(make_ds(val_df,   False), batch_size=batch_size,
                              shuffle=False, num_workers=4)
    test_loader  = DataLoader(make_ds(test_df,  False), batch_size=batch_size,
                              shuffle=False, num_workers=4)

    return train_loader, val_loader, test_loader, class_weights, len(unique_labels), label_to_idx
