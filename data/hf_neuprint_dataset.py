"""
PyTorch Dataset that loads janinat/neuPrint_optic_lobe_dataset from Hugging Face.

The HF repo layout:
    skeletons/{type}/{type}_{bodyId}.swc

Files are downloaded once via huggingface_hub.snapshot_download() and cached
locally.  Subsequent instantiations reuse the cache.

Usage:
    from data.hf_neuprint_dataset import HFNeuPrintDataset, prepare_hf_neuprint_data

    train_loader, val_loader, test_loader, class_weights, n_classes, label_to_idx = \
        prepare_hf_neuprint_data(batch_size=16)
"""

import os
import sys
import glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# Allow imports from the project root regardless of where this file is called from
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from data.preprocessing import (
    preprocess_neuron,
    extract_soma_position,
    extract_terminal_position,
    GLOBAL_SPAN_NEUPRINT,
)

HF_REPO_ID = "janinat/neuPrint_optic_lobe_dataset"
_DEFAULT_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "hf_neuprint_optic_lobe")


def _load_token_from_dotenv() -> str | None:
    """Read HF_TOKEN from a .env file in the project root (if present)."""
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if not os.path.exists(env_path):
        return None
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("HF_TOKEN="):
                return line[len("HF_TOKEN="):].strip().strip('"').strip("'")
    return None


def _download_dataset(cache_dir: str = _DEFAULT_CACHE, token: str = None) -> str:
    """
    Downloads (or reuses) the HF dataset and returns the local root path.
    The skeletons live at <root>/skeletons/{type}/*.swc.

    token : HF access token — avoids 429 rate-limit errors on unauthenticated
            requests.  Pass explicitly or set the HF_TOKEN env var.
    """
    from huggingface_hub import snapshot_download

    skeletons = os.path.join(cache_dir, "skeletons")
    if os.path.isdir(skeletons) and any(
        f.endswith(".swc") for _, _, files in os.walk(skeletons) for f in files
    ):
        print(f"[HFNeuPrint] Using existing cache at {cache_dir}")
        return cache_dir

    hf_token = token or os.environ.get("HF_TOKEN") or _load_token_from_dotenv()
    print(f"[HFNeuPrint] Downloading / verifying cache at {cache_dir} ...")
    local_dir = snapshot_download(
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        local_dir=cache_dir,
        local_dir_use_symlinks=False,
        token=hf_token,
        max_workers=1,  # serialize HEAD checks to avoid 429 rate limits
    )
    return local_dir


def _build_dataframe(local_dir: str) -> pd.DataFrame:
    """
    Scans skeletons/{type}/*.swc and returns a DataFrame with columns:
        filepath  – absolute path to the .swc file
        filename  – basename of the .swc file
        type      – cell-type label (folder name)
    """
    skeletons_root = os.path.join(local_dir, "skeletons")
    records = []
    for type_dir in sorted(os.listdir(skeletons_root)):
        type_path = os.path.join(skeletons_root, type_dir)
        if not os.path.isdir(type_path):
            continue
        for fpath in sorted(glob.glob(os.path.join(type_path, "*.swc"))):
            records.append({
                "filepath": fpath,
                "filename": os.path.basename(fpath),
                "type": type_dir,
            })
    df = pd.DataFrame(records)
    print(f"[HFNeuPrint] Found {len(df)} skeletons across {df['type'].nunique()} types")
    return df


class HFNeuPrintDataset(Dataset):
    """
    Loads neuPrint optic-lobe skeletons from HuggingFace.

    Returns (voxels, position, label):
        voxels   : (1, grid_size, grid_size, grid_size) float32 tensor
        position : (6,) float32 tensor  [soma_xyz | terminal_xyz, normalized]
        label    : long scalar
    """

    def __init__(
        self,
        df: pd.DataFrame,
        voxel_cache_dir: str,
        grid_size: int = 64,
        augment: bool = False,
        label_to_idx: dict = None,
    ):
        self.df             = df.reset_index(drop=True)
        self.voxel_cache_dir = voxel_cache_dir
        self.grid_size      = grid_size
        self.augment        = augment

        if label_to_idx is None:
            unique_labels   = sorted(self.df["type"].unique())
            label_to_idx    = {lbl: i for i, lbl in enumerate(unique_labels)}
        self.label_to_idx   = label_to_idx
        self.idx_to_label   = {i: lbl for lbl, i in label_to_idx.items()}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        try:
            row      = self.df.iloc[idx]
            swc_path = row["filepath"]

            voxels   = preprocess_neuron(
                swc_path,
                grid_size=self.grid_size,
                cache_dir=self.voxel_cache_dir,
                global_span=GLOBAL_SPAN_NEUPRINT,
            )
            soma     = extract_soma_position(
                swc_path,
                cache_dir=self.voxel_cache_dir,
                flip_midline=False,
                dataset="optic_lobe",
            )
            terminal = extract_terminal_position(
                swc_path,
                cache_dir=self.voxel_cache_dir,
                flip_midline=False,
                dataset="optic_lobe",
            )
            position = np.concatenate([soma, terminal])   # (6,)

            if self.augment:
                for axis in range(3):
                    if np.random.rand() > 0.5:
                        voxels = np.flip(voxels, axis=axis).copy()

            return (
                torch.tensor(voxels).unsqueeze(0),                           # (1, G, G, G)
                torch.tensor(position, dtype=torch.float32),                  # (6,)
                torch.tensor(self.label_to_idx[row["type"]], dtype=torch.long),
            )
        except Exception as e:
            print(f"[WARN] Skipping sample {idx}: {e}")
            return self.__getitem__((idx + 1) % len(self))


def prepare_hf_neuprint_data(
    batch_size: int = 16,
    cache_dir: str = _DEFAULT_CACHE,
    limit: int = None,
    num_workers: int = 4,
    token: str = None,
) -> tuple:
    """
    Downloads the HF dataset, splits 80/10/10, returns DataLoaders.

    Returns
    -------
    train_loader, val_loader, test_loader, class_weights, n_classes, label_to_idx
    """
    local_dir      = _download_dataset(cache_dir)
    voxel_cache    = os.path.join(cache_dir, "voxel_cache")
    os.makedirs(voxel_cache, exist_ok=True)

    df = _build_dataframe(local_dir)
    df["type"] = df["type"].astype(str).str.strip()

    # Drop types with < 3 samples (can't stratify-split)
    counts = df["type"].value_counts()
    df = df[df["type"].isin(counts[counts >= 3].index)].copy()

    if limit is not None:
        df, _ = train_test_split(
            df, train_size=min(limit, len(df)),
            stratify=df["type"], random_state=42,
        )
        df = df.reset_index(drop=True)

    # 80 / 10 / 10 stratified split
    train_val, test_df = train_test_split(
        df, test_size=0.1, stratify=df["type"], random_state=42
    )
    train_df, val_df = train_test_split(
        train_val, test_size=0.1111, stratify=train_val["type"], random_state=42
    )

    print(
        f"[HFNeuPrint] Train: {len(train_df)} | Val: {len(val_df)} | "
        f"Test: {len(test_df)} | Classes: {df['type'].nunique()}"
    )

    unique_labels = sorted(df["type"].unique())
    label_to_idx  = {lbl: i for i, lbl in enumerate(unique_labels)}

    # Inverse-frequency class weights, clamped at 5×
    total   = len(train_df)
    cnts    = train_df["type"].value_counts().to_dict()
    weights = [total / (len(unique_labels) * cnts.get(l, 1)) for l in unique_labels]
    class_weights = torch.clamp(torch.tensor(weights, dtype=torch.float32), max=5.0)

    def _make_ds(split_df, augment):
        return HFNeuPrintDataset(
            split_df,
            voxel_cache_dir=voxel_cache,
            augment=augment,
            label_to_idx=label_to_idx,
        )

    train_loader = DataLoader(_make_ds(train_df, True),  batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers)
    val_loader   = DataLoader(_make_ds(val_df,   False), batch_size=batch_size,
                              shuffle=False, num_workers=num_workers)
    test_loader  = DataLoader(_make_ds(test_df,  False), batch_size=batch_size,
                              shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader, class_weights, len(unique_labels), label_to_idx


if __name__ == "__main__":
    train, val, test, w, n, lmap = prepare_hf_neuprint_data(batch_size=2, limit=100)
    print(f"Classes: {n}  |  weight tensor: {w.shape}")
    for vox, pos, lbl in train:
        print(f"voxels: {vox.shape}  pos: {pos.shape}  labels: {lbl.shape}")
        break
