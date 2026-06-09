"""
Train PointConvClassifier on the janinat/neuPrint_optic_lobe_dataset from HuggingFace.
Uses stratified k-fold cross-validation with a fixed holdout test set.

Usage:
    python train_pointconv.py
    python train_pointconv.py --epochs 50 --batch-size 32 --n-folds 5
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import wandb
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from data.hf_neuprint_dataset import _build_dataframe, _download_dataset
from models.pointconv import PointConvClassifier
from data.preprocessing import GLOBAL_SPAN_NEUPRINT, _read_swc


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class NeuronPointDataset(Dataset):
    def __init__(self, df, n_points=1024, augment=False, label_to_idx=None, position_encoder=None):
        self.df = df.reset_index(drop=True)
        self.n_points = n_points
        self.augment = augment
        self.position_encoder = position_encoder
        if label_to_idx is None:
            unique = sorted(self.df["type"].unique())
            label_to_idx = {lbl: i for i, lbl in enumerate(unique)}
        self.label_to_idx = label_to_idx

    def __len__(self):
        return len(self.df)

    def _load_points(self, swc_path):
        xyz, _, _ = _read_swc(swc_path)
        if len(xyz) == 0:
            return np.zeros((self.n_points, 3), dtype=np.float32)
        xyz = xyz - xyz.mean(axis=0)
        return np.clip(xyz / GLOBAL_SPAN_NEUPRINT, -1.0, 1.0).astype(np.float32)

    def _sample(self, xyz):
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
            pts = self._sample(self._load_points(row["filepath"]))
            if self.augment:
                pts += np.random.randn(*pts.shape).astype(np.float32) * 0.005
                pts = np.clip(pts, -1.0, 1.0)
                if np.random.rand() < 0.5:
                    keep = np.random.rand(self.n_points) > 0.1
                    kept = pts[keep]
                    if len(kept) > 0:
                        pts = kept[np.random.choice(len(kept), self.n_points, replace=True)]

            pos = np.zeros(6, dtype=np.float32)
            if self.position_encoder is not None:
                body_id = int(os.path.splitext(row["filename"])[0].split("_")[-1])
                pos = self.position_encoder.get(body_id)

            return (
                torch.from_numpy(pts),
                torch.from_numpy(pos),
                torch.tensor(self.label_to_idx[row["type"]], dtype=torch.long),
            )
        except Exception as e:
            print(f"[WARN] Skipping sample {idx}: {e}")
            return self.__getitem__((idx + 1) % len(self))


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_dataframe(
    cache_dir=os.path.join(os.path.expanduser("~"), ".cache", "hf_neuprint_optic_lobe"),
    token=None,
):
    local_dir = _download_dataset(cache_dir, token=token)
    df = _build_dataframe(local_dir)
    df["type"] = df["type"].astype(str).str.strip()
    counts = df["type"].value_counts()
    return df[df["type"].isin(counts[counts >= 3].index)].copy()


def class_weights_from_df(train_df, unique_labels):
    total = len(train_df)
    cnts = train_df["type"].value_counts().to_dict()
    weights = [total / (len(unique_labels) * cnts.get(l, 1)) for l in unique_labels]
    return torch.clamp(torch.tensor(weights, dtype=torch.float32), max=5.0)


def make_loader(df, label_to_idx, n_points, batch_size, num_workers, augment, shuffle, position_encoder=None):
    ds = NeuronPointDataset(df, n_points=n_points, augment=augment,
                            label_to_idx=label_to_idx, position_encoder=position_encoder)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=True)


# ---------------------------------------------------------------------------
# Single fold training
# ---------------------------------------------------------------------------

def _train_fold(
    fold, train_df, val_df, test_df, label_to_idx, unique_labels,
    epochs, batch_size, lr, n_points, num_workers, output_dir, device,
    wandb_project, wandb_group, position_encoder=None,
):
    n_classes = len(unique_labels)
    cw = class_weights_from_df(train_df, unique_labels).to(device)

    train_loader = make_loader(train_df, label_to_idx, n_points, batch_size, num_workers, True,  True,  position_encoder)
    val_loader   = make_loader(val_df,   label_to_idx, n_points, batch_size, num_workers, False, False, position_encoder)
    test_loader  = make_loader(test_df,  label_to_idx, n_points, batch_size, num_workers, False, False, position_encoder)

    model     = PointConvClassifier(num_classes=n_classes, n_points=n_points).to(device)
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    wandb.init(
        project=wandb_project,
        group=wandb_group,
        name=f"fold-{fold}",
        config={
            "fold": fold, "epochs": epochs, "batch_size": batch_size,
            "lr": lr, "n_points": n_points, "n_classes": n_classes,
            "weight_decay": 1e-4, "label_smoothing": 0.1,
            "optimizer": "AdamW", "scheduler": "CosineAnnealing",
        },
    )

    ckpt_path = os.path.join(output_dir, f"fold{fold}_best.pth")
    best_f1 = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for pts, pos, labels in tqdm(train_loader, desc=f"Fold {fold} Epoch {epoch:3d} train", leave=False):
            pts, pos, labels = pts.to(device), pos.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(pts, pos), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        model.eval()
        val_loss, preds, targets = 0.0, [], []
        with torch.no_grad():
            for pts, pos, labels in val_loader:
                pts, pos, labels = pts.to(device), pos.to(device), labels.to(device)
                logits = model(pts, pos)
                val_loss += criterion(logits, labels).item()
                preds.extend(logits.argmax(1).cpu().numpy())
                targets.extend(labels.cpu().numpy())
        val_loss /= len(val_loader)
        val_f1  = f1_score(targets, preds, average="macro", zero_division=0)
        val_bal = balanced_accuracy_score(targets, preds)

        print(f"Fold {fold} | Epoch {epoch:3d} | train {train_loss:.4f} | "
              f"val {val_loss:.4f} | F1 {val_f1:.4f} | BalAcc {val_bal:.4f}")

        wandb.log({"train_loss": train_loss, "val_loss": val_loss,
                   "val_f1": val_f1, "val_bal_acc": val_bal,
                   "lr": scheduler.get_last_lr()[0]}, step=epoch)

        scheduler.step()

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                "model_state": model.state_dict(),
                "best_f1": best_f1,
                "n_classes": n_classes,
                "n_points": n_points,
                "pos_dim": 6,
                "position_encoded": position_encoder is not None,
                "label_to_idx": label_to_idx,
            }, ckpt_path)

    # Test eval with best fold model
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state"])
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for pts, pos, labels in test_loader:
            pts, pos, labels = pts.to(device), pos.to(device), labels.to(device)
            preds.extend(model(pts, pos).argmax(1).cpu().numpy())
            targets.extend(labels.cpu().numpy())
    test_f1  = f1_score(targets, preds, average="macro", zero_division=0)
    test_bal = balanced_accuracy_score(targets, preds)
    print(f"Fold {fold} | Test F1: {test_f1:.4f} | Test BalAcc: {test_bal:.4f}")
    wandb.log({"test_f1": test_f1, "test_bal_acc": test_bal})
    wandb.finish()

    return best_f1, test_f1, test_bal, ckpt_path


# ---------------------------------------------------------------------------
# Shared setup
# ---------------------------------------------------------------------------

def _setup(cache_dir, token, synapse_csv, output_dir):
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"[PointConv] Device: {device}")
    os.makedirs(output_dir, exist_ok=True)

    df = load_dataframe(cache_dir, token=token)
    unique_labels = sorted(df["type"].unique())
    label_to_idx  = {lbl: i for i, lbl in enumerate(unique_labels)}

    position_encoder = None
    if synapse_csv and os.path.exists(synapse_csv):
        from utils.position_utils import PositionEncoder
        position_encoder = PositionEncoder(synapse_csv, dataset="neuprint")
        print(f"[PointConv] Position encoding: enabled ({synapse_csv})")
    else:
        print(f"[PointConv] Position encoding: disabled (no synapse CSV)")

    trainval_df, test_df = train_test_split(
        df, test_size=0.1, stratify=df["type"], random_state=42
    )
    return device, df, trainval_df.reset_index(drop=True), test_df, unique_labels, label_to_idx, position_encoder


def _summarize(fold_results, output_dir, filename):
    mean_test_f1  = np.mean([r["test_f1"]  for r in fold_results])
    std_test_f1   = np.std( [r["test_f1"]  for r in fold_results])
    mean_test_bal = np.mean([r["test_bal_acc"] for r in fold_results])
    best_ckpt     = max(fold_results, key=lambda r: r["val_f1"])["ckpt"]

    print(f"\n{'='*55}")
    for r in fold_results:
        print(f"  Fold {r['fold']} | Val F1: {r['val_f1']:.4f} | "
              f"Test F1: {r['test_f1']:.4f} | Test BalAcc: {r['test_bal_acc']:.4f}")
    print(f"\n  Mean Test F1:  {mean_test_f1:.4f} ± {std_test_f1:.4f}")
    print(f"  Mean Test BalAcc: {mean_test_bal:.4f}")
    print(f"  Best model:    {best_ckpt}")

    with open(os.path.join(output_dir, filename), "w") as f:
        json.dump({
            "folds": fold_results,
            "mean_test_f1": mean_test_f1,
            "std_test_f1": std_test_f1,
            "mean_test_bal_acc": mean_test_bal,
            "best_ckpt": best_ckpt,
        }, f, indent=2)


# ---------------------------------------------------------------------------
# Holdout mode  (80 / 10 / 10)
# ---------------------------------------------------------------------------

def train_holdout(
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 1e-3,
    n_points: int = 1024,
    cache_dir: str = os.path.join(os.path.expanduser("~"), ".cache", "hf_neuprint_optic_lobe"),
    output_dir: str = ".",
    num_workers: int = 4,
    token: str = None,
    wandb_project: str = "neuron-pointconv",
    synapse_csv: str = None,
):
    device, df, trainval_df, test_df, unique_labels, label_to_idx, position_encoder = \
        _setup(cache_dir, token, synapse_csv, output_dir)

    print(f"[PointConv] {len(df)} samples | {len(unique_labels)} classes | holdout mode")

    train_df, val_df = train_test_split(
        trainval_df, test_size=0.1, stratify=trainval_df["type"], random_state=42
    )
    train_df = train_df.reset_index(drop=True)
    val_df   = val_df.reset_index(drop=True)
    print(f"  Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    best_f1, test_f1, test_bal, ckpt_path = _train_fold(
        fold=1,
        train_df=train_df, val_df=val_df, test_df=test_df,
        label_to_idx=label_to_idx, unique_labels=unique_labels,
        epochs=epochs, batch_size=batch_size, lr=lr,
        n_points=n_points, num_workers=num_workers,
        output_dir=output_dir, device=device,
        wandb_project=wandb_project, wandb_group=f"holdout_{epochs}ep",
        position_encoder=position_encoder,
    )

    _summarize(
        [{"fold": 1, "val_f1": best_f1, "test_f1": test_f1, "test_bal_acc": test_bal, "ckpt": ckpt_path}],
        output_dir, "holdout_results.json",
    )


# ---------------------------------------------------------------------------
# Cross-validation mode
# ---------------------------------------------------------------------------

def train_cv(
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 1e-3,
    n_points: int = 1024,
    n_folds: int = 5,
    cache_dir: str = os.path.join(os.path.expanduser("~"), ".cache", "hf_neuprint_optic_lobe"),
    output_dir: str = ".",
    num_workers: int = 4,
    token: str = None,
    wandb_project: str = "neuron-pointconv",
    synapse_csv: str = None,
):
    device, df, trainval_df, test_df, unique_labels, label_to_idx, position_encoder = \
        _setup(cache_dir, token, synapse_csv, output_dir)

    print(f"[PointConv] {len(df)} samples | {len(unique_labels)} classes | {n_folds}-fold CV")

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    wandb_group = f"cv{n_folds}_{epochs}ep"
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(trainval_df, trainval_df["type"]), start=1):
        print(f"\n{'='*55}\nFold {fold}/{n_folds}\n{'='*55}")
        train_df = trainval_df.iloc[train_idx].reset_index(drop=True)
        val_df   = trainval_df.iloc[val_idx].reset_index(drop=True)
        print(f"  Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

        best_f1, test_f1, test_bal, ckpt_path = _train_fold(
            fold=fold,
            train_df=train_df, val_df=val_df, test_df=test_df,
            label_to_idx=label_to_idx, unique_labels=unique_labels,
            epochs=epochs, batch_size=batch_size, lr=lr,
            n_points=n_points, num_workers=num_workers,
            output_dir=output_dir, device=device,
            wandb_project=wandb_project, wandb_group=wandb_group,
            position_encoder=position_encoder,
        )
        fold_results.append({"fold": fold, "val_f1": best_f1,
                              "test_f1": test_f1, "test_bal_acc": test_bal, "ckpt": ckpt_path})

    print(f"  Cross-Validation Summary ({n_folds} folds)")
    _summarize(fold_results, output_dir, "cv_results.json")


# ---------------------------------------------------------------------------
# train_pointconv — kept for backward compatibility, delegates to cv mode
# ---------------------------------------------------------------------------

def train_pointconv(*args, **kwargs):
    return train_cv(*args, **kwargs)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",          type=str,   default="cv", choices=["cv", "holdout"])
    parser.add_argument("--epochs",        type=int,   default=30)
    parser.add_argument("--batch-size",    type=int,   default=16)
    parser.add_argument("--lr",            type=float, default=1e-3)
    parser.add_argument("--n-points",      type=int,   default=1024)
    parser.add_argument("--n-folds",       type=int,   default=5)
    parser.add_argument("--num-workers",   type=int,   default=4)
    parser.add_argument("--output-dir",    type=str,   default=".")
    parser.add_argument("--cache-dir",     type=str,
                        default=os.path.join(os.path.expanduser("~"),
                                             ".cache", "hf_neuprint_optic_lobe"))
    parser.add_argument("--token",         type=str,   default=None)
    parser.add_argument("--wandb-project", type=str,   default="neuron-pointconv")
    parser.add_argument("--synapse-csv",   type=str,
                        default=os.path.join(os.path.dirname(__file__), "neuprint_synapse_positions.csv"))
    args = parser.parse_args()

    common = dict(
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        n_points=args.n_points, cache_dir=args.cache_dir, output_dir=args.output_dir,
        num_workers=args.num_workers, token=args.token,
        wandb_project=args.wandb_project, synapse_csv=args.synapse_csv,
    )

    if args.mode == "holdout":
        train_holdout(**common)
    else:
        train_cv(**common, n_folds=args.n_folds)
