"""
Train PointConvClassifier on the janinat/neuPrint_optic_lobe_dataset from HuggingFace.

Usage:
    python train_pointconv.py                     # defaults
    python train_pointconv.py --epochs 50 --batch-size 32
    HF_TOKEN=hf_... python train_pointconv.py     # authenticated download
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from data.hf_neuprint_dataset import _build_dataframe, _download_dataset
from models.pointconv import PointConvClassifier
from preprocessing import GLOBAL_SPAN_NEUPRINT, _read_swc


# ---------------------------------------------------------------------------
# Point cloud dataset
# ---------------------------------------------------------------------------

class NeuronPointDataset(Dataset):
    """
    Loads neuron skeletons as raw point clouds (no voxelisation).

    Returns (points, label):
        points : (n_points, 3) float32, coords normalised to [-1, 1]
        label  : long scalar
    """

    def __init__(
        self,
        df,
        n_points: int = 1024,
        augment: bool = False,
        label_to_idx: dict = None,
    ):
        self.df = df.reset_index(drop=True)
        self.n_points = n_points
        self.augment = augment

        if label_to_idx is None:
            unique = sorted(self.df["type"].unique())
            label_to_idx = {lbl: i for i, lbl in enumerate(unique)}
        self.label_to_idx = label_to_idx

    def __len__(self):
        return len(self.df)

    def _load_points(self, swc_path: str) -> np.ndarray:
        """Read SWC → (N, 3) float32, centred and normalised to [-1, 1]."""
        xyz, _, _ = _read_swc(swc_path)
        if len(xyz) == 0:
            return np.zeros((self.n_points, 3), dtype=np.float32)

        xyz = xyz - xyz.mean(axis=0)
        xyz = np.clip(xyz / GLOBAL_SPAN_NEUPRINT, -1.0, 1.0).astype(np.float32)
        return xyz

    def _sample(self, xyz: np.ndarray) -> np.ndarray:
        """Sample or pad to exactly n_points."""
        N = len(xyz)
        if N >= self.n_points:
            idx = np.random.choice(N, self.n_points, replace=False)
        else:
            pad = np.random.choice(N, self.n_points - N, replace=True)
            idx = np.concatenate([np.arange(N), pad])
        return xyz[idx]

    def __getitem__(self, idx):
        try:
            row = self.df.iloc[idx]
            pts = self._load_points(row["filepath"])
            pts = self._sample(pts)

            if self.augment:
                # Random jitter
                pts += np.random.randn(*pts.shape).astype(np.float32) * 0.005
                pts = np.clip(pts, -1.0, 1.0)
                # Random point dropout (replace dropped with remaining)
                if np.random.rand() < 0.5:
                    keep = np.random.rand(self.n_points) > 0.1
                    kept = pts[keep]
                    if len(kept) > 0:
                        pad = kept[np.random.choice(len(kept), self.n_points, replace=True)]
                        pts = pad

            label = self.label_to_idx[row["type"]]
            return (
                torch.from_numpy(pts),
                torch.tensor(label, dtype=torch.long),
            )
        except Exception as e:
            print(f"[WARN] Skipping sample {idx}: {e}")
            return self.__getitem__((idx + 1) % len(self))


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def prepare_pointconv_data(
    batch_size: int = 16,
    cache_dir: str = os.path.join(os.path.expanduser("~"), ".cache", "hf_neuprint_optic_lobe"),
    n_points: int = 1024,
    limit: int = None,
    num_workers: int = 4,
    token: str = None,
):
    """Download, split 80/10/10, return DataLoaders + metadata."""
    local_dir = _download_dataset(cache_dir, token=token)
    df = _build_dataframe(local_dir)
    df["type"] = df["type"].astype(str).str.strip()

    counts = df["type"].value_counts()
    df = df[df["type"].isin(counts[counts >= 3].index)].copy()

    if limit is not None:
        df, _ = train_test_split(
            df, train_size=min(limit, len(df)),
            stratify=df["type"], random_state=42,
        )
        df = df.reset_index(drop=True)

    train_val, test_df = train_test_split(
        df, test_size=0.1, stratify=df["type"], random_state=42
    )
    train_df, val_df = train_test_split(
        train_val, test_size=0.1111, stratify=train_val["type"], random_state=42
    )

    unique_labels = sorted(df["type"].unique())
    label_to_idx = {lbl: i for i, lbl in enumerate(unique_labels)}

    print(
        f"[PointConv] Train: {len(train_df)} | Val: {len(val_df)} | "
        f"Test: {len(test_df)} | Classes: {len(unique_labels)}"
    )

    # Inverse-frequency class weights, clamped at 5×
    total = len(train_df)
    cnts = train_df["type"].value_counts().to_dict()
    weights = [total / (len(unique_labels) * cnts.get(l, 1)) for l in unique_labels]
    class_weights = torch.clamp(torch.tensor(weights, dtype=torch.float32), max=5.0)

    def _make_loader(split_df, augment, shuffle):
        ds = NeuronPointDataset(split_df, n_points=n_points,
                                augment=augment, label_to_idx=label_to_idx)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          num_workers=num_workers, pin_memory=True)

    return (
        _make_loader(train_df, augment=True,  shuffle=True),
        _make_loader(val_df,   augment=False, shuffle=False),
        _make_loader(test_df,  augment=False, shuffle=False),
        class_weights,
        len(unique_labels),
        label_to_idx,
    )


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_pointconv(
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 1e-3,
    n_points: int = 1024,
    cache_dir: str = os.path.join(os.path.expanduser("~"), ".cache", "hf_neuprint_optic_lobe"),
    output_dir: str = ".",
    limit: int = None,
    num_workers: int = 4,
    token: str = None,
):
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"[PointConv] Device: {device}")

    train_loader, val_loader, test_loader, class_weights, n_classes, _ = \
        prepare_pointconv_data(
            batch_size=batch_size, cache_dir=cache_dir, n_points=n_points,
            limit=limit, num_workers=num_workers, token=token,
        )

    model = PointConvClassifier(num_classes=n_classes, n_points=n_points).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[PointConv] Classes: {n_classes} | Params: {n_params:,}")

    class_weights = class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ckpt_path = os.path.join(output_dir, "best_pointconv.pth")
    log_path = os.path.join(output_dir, "pointconv_log.json")
    best_f1 = 0.0
    history = []

    if os.path.exists(log_path):
        with open(log_path) as f:
            history = json.load(f)

    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if "model_state" in ckpt:
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            scheduler.load_state_dict(ckpt["scheduler_state"])
            best_f1 = ckpt.get("best_f1", 0.0)
            print(f"[PointConv] Resumed checkpoint (best F1 {best_f1:.4f})")

    for epoch in range(1, epochs + 1):
        # ── train ──────────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        for pts, labels in tqdm(train_loader, desc=f"Epoch {epoch:3d} train"):
            pts, labels = pts.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(pts)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        # ── validate ────────────────────────────────────────────────────────
        model.eval()
        val_loss, preds, targets = 0.0, [], []
        with torch.no_grad():
            for pts, labels in tqdm(val_loader, desc=f"Epoch {epoch:3d} val  "):
                pts, labels = pts.to(device), labels.to(device)
                logits = model(pts)
                val_loss += criterion(logits, labels).item()
                preds.extend(logits.argmax(1).cpu().numpy())
                targets.extend(labels.cpu().numpy())

        val_loss /= len(val_loader)
        val_f1 = f1_score(targets, preds, average="macro", zero_division=0)
        val_bal = balanced_accuracy_score(targets, preds)

        print(
            f"Epoch {epoch:3d} | train {train_loss:.4f} | "
            f"val {val_loss:.4f} | F1 {val_f1:.4f} | BalAcc {val_bal:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_f1": val_f1,
            "val_bal_acc": val_bal,
            "lr": scheduler.get_last_lr()[0],
        })
        with open(log_path, "w") as f:
            json.dump(history, f, indent=2)

        scheduler.step()

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_f1": best_f1,
                "n_classes": n_classes,
                "n_points": n_points,
            }, ckpt_path)
            print(f"  ✓ saved best checkpoint (F1 {best_f1:.4f})")

    # ── test ────────────────────────────────────────────────────────────────
    print("\n[PointConv] Loading best checkpoint for test evaluation ...")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for pts, labels in tqdm(test_loader, desc="Test"):
            pts, labels = pts.to(device), labels.to(device)
            preds.extend(model(pts).argmax(1).cpu().numpy())
            targets.extend(labels.cpu().numpy())

    test_f1 = f1_score(targets, preds, average="macro", zero_division=0)
    test_bal = balanced_accuracy_score(targets, preds)
    print(f"\nTest F1: {test_f1:.4f} | Test BalAcc: {test_bal:.4f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PointConv on neuPrint optic-lobe dataset")
    parser.add_argument("--epochs",      type=int,   default=30)
    parser.add_argument("--batch-size",  type=int,   default=16)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--n-points",    type=int,   default=1024)
    parser.add_argument("--limit",       type=int,   default=None,
                        help="Use only this many samples (for quick tests)")
    parser.add_argument("--num-workers", type=int,   default=4)
    parser.add_argument("--output-dir",  type=str,   default=".",
                        help="Where to save checkpoints and logs")
    parser.add_argument("--cache-dir",   type=str,
                        default=os.path.join(os.path.expanduser("~"),
                                             ".cache", "hf_neuprint_optic_lobe"))
    parser.add_argument("--token",       type=str,   default=None,
                        help="HuggingFace token (overrides HF_TOKEN env var)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    train_pointconv(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        n_points=args.n_points,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        limit=args.limit,
        num_workers=args.num_workers,
        token=args.token,
    )
