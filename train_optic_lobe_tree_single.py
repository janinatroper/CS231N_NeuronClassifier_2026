#!/usr/bin/env python3
"""
Single-split TreeRNN training for neuPrint optic lobe neuron classification.

Supports:
- Full dataset or --limit subset
- shape_only: SWC parent-child morphology only
- shape_pos: SWC parent-child morphology + 6D pre/post synapse centroid encoding
- Single stratified train/val/test split
- Optional split reuse via --split-dir
- Per-epoch validation metrics
- AUC-ROC macro/weighted OvR
- Top-k accuracy
- Per-class precision/recall/F1/support
- Confusion matrices
- Checkpoint/resume
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def detect_body_col(df: pd.DataFrame) -> str:
    candidates = [
        "bodyId", "bodyid", "body_id", "root_id", "rootId",
        "id", "neuron_id", "skeleton_id"
    ]
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(
        f"Could not detect body ID column. Available columns: {list(df.columns)}"
    )


def detect_label_col(df: pd.DataFrame) -> str:
    candidates = ["type", "cell_type", "label", "class", "neuron_type"]
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(
        f"Could not detect label/type column. Available columns: {list(df.columns)}"
    )


def _find_coord_col(cols: List[str], syn_kind: str, axis: str) -> Optional[str]:
    """
    Try to find columns like:
    post_x, post_y, post_z
    pre_x, pre_y, pre_z
    post_centroid_x, pre_centroid_x
    postSyn_x, preSyn_x, etc.
    """
    axis = axis.lower()
    syn_kind = syn_kind.lower()

    exact_candidates = [
        f"{syn_kind}_{axis}",
        f"{syn_kind}{axis}",
        f"{syn_kind}_mean_{axis}",
        f"{syn_kind}_centroid_{axis}",
        f"{syn_kind}_syn_{axis}",
        f"{syn_kind}_synapse_{axis}",
        f"{syn_kind}Syn_{axis}",
        f"{syn_kind}Syn{axis}",
    ]

    lower_map = {c.lower(): c for c in cols}

    for cand in exact_candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]

    for c in cols:
        lc = c.lower()
        if syn_kind in lc and axis in lc:
            return c

    return None


def load_position_table(
    synapse_csv: Optional[str],
    expected_body_ids: List[str],
) -> Dict[str, np.ndarray]:
    """
    Loads 6D position table:
    [post_x, post_y, post_z, pre_x, pre_y, pre_z]

    If missing synapse_csv or missing columns, returns zeros for all IDs.
    Normalizes detected columns by dataset-wide mean/std.
    """
    zero_table = {str(bid): np.zeros(6, dtype=np.float32) for bid in expected_body_ids}

    if synapse_csv is None:
        print("[pos] No synapse CSV provided; using zeros.")
        return zero_table

    syn_path = Path(synapse_csv)
    if not syn_path.exists():
        print(f"[pos] Synapse CSV not found: {synapse_csv}; using zeros.")
        return zero_table

    pos_df = pd.read_csv(syn_path)
    if len(pos_df) == 0:
        print("[pos] Synapse CSV empty; using zeros.")
        return zero_table

    try:
        body_col = detect_body_col(pos_df)
    except ValueError:
        print("[pos] Could not detect body ID column in synapse CSV; using zeros.")
        return zero_table

    cols = list(pos_df.columns)
    coord_cols = []
    for syn_kind in ["post", "pre"]:
        for axis in ["x", "y", "z"]:
            c = _find_coord_col(cols, syn_kind, axis)
            coord_cols.append(c)

    if any(c is None for c in coord_cols):
        print("[pos] Could not detect all 6 pre/post centroid columns.")
        print(f"[pos] Detected columns: {coord_cols}")
        print("[pos] Using zeros.")
        return zero_table

    coord_cols = [str(c) for c in coord_cols]

    pos_df[body_col] = pos_df[body_col].astype(str)
    pos_values = pos_df[coord_cols].astype(float).to_numpy(dtype=np.float32)

    mu = np.nanmean(pos_values, axis=0)
    sigma = np.nanstd(pos_values, axis=0)
    sigma[sigma < 1e-6] = 1.0
    pos_values = (pos_values - mu) / sigma
    pos_values = np.nan_to_num(pos_values, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    pos_table = zero_table.copy()
    for bid, vec in zip(pos_df[body_col].tolist(), pos_values):
        pos_table[str(bid)] = vec.astype(np.float32)

    print(f"[pos] Using 6D synapse centroids from {synapse_csv} ({len(pos_df)} rows)")
    print(f"[pos] Columns: {coord_cols}")

    return pos_table

def build_swc_index(skeleton_dir: str) -> Dict[str, Path]:
    """
    Builds map from body ID to SWC path.

    Expected filenames often look like:
    T4a_123456.swc
    C2_100043.swc

    Map the final underscore-separated token before .swc as body ID.
    """
    skeleton_path = Path(skeleton_dir)
    if not skeleton_path.exists():
        raise FileNotFoundError(f"Skeleton directory not found: {skeleton_dir}")

    swc_files = list(skeleton_path.glob("*.swc"))
    if len(swc_files) == 0:
        raise FileNotFoundError(f"No .swc files found in {skeleton_dir}")

    index: Dict[str, Path] = {}

    for p in swc_files:
        stem = p.stem
        parts = stem.split("_")
        possible_id = parts[-1]
        index[str(possible_id)] = p

    print(f"[swc] Indexed {len(index)} SWC files from {skeleton_dir}")
    return index


def parse_swc(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
    node_ids: shape [N]
    xyz: shape [N, 3]
    radius: shape [N]
    parent_ids: shape [N]

    Supports both:
    - Standard 7-column SWC:
      id type x y z radius parent
    - neuPrint/local 6-column SWC:
      id x y z radius parent
    """
    node_ids = []
    xyz = []
    radius = []
    parent_ids = []

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()

            try:
                if len(parts) >= 7:
                    nid = int(float(parts[0]))
                    x = float(parts[2])
                    y = float(parts[3])
                    z = float(parts[4])
                    r = float(parts[5])
                    pid = int(float(parts[6]))

                elif len(parts) == 6:
                    nid = int(float(parts[0]))
                    x = float(parts[1])
                    y = float(parts[2])
                    z = float(parts[3])
                    r = float(parts[4])
                    pid = int(float(parts[5]))

                else:
                    continue

            except ValueError:
                continue

            node_ids.append(nid)
            xyz.append([x, y, z])
            radius.append(r)
            parent_ids.append(pid)

    if len(node_ids) == 0:
        raise ValueError(f"No valid SWC nodes found in {path}")

    return (
        np.asarray(node_ids, dtype=np.int64),
        np.asarray(xyz, dtype=np.float32),
        np.asarray(radius, dtype=np.float32),
        np.asarray(parent_ids, dtype=np.int64),
    )


def normalize_xyz_per_neuron(xyz: np.ndarray) -> np.ndarray:
    """
    Shape-only morphology should not leak absolute location.
    Center each neuron and scale by its max radius/extent.
    """
    xyz = xyz.astype(np.float32)
    xyz = xyz - xyz.mean(axis=0, keepdims=True)

    scale = np.max(np.linalg.norm(xyz, axis=1))
    if scale < 1e-6:
        scale = 1.0

    xyz = xyz / scale
    xyz = np.clip(xyz, -1.0, 1.0)
    return xyz.astype(np.float32)


def deterministic_keep_indices(
    n_nodes: int,
    max_nodes: int,
    seed_value: int,
) -> np.ndarray:
    """
    Keeps root-ish first node plus deterministic random subset if needed.
    """
    if n_nodes <= max_nodes:
        return np.arange(n_nodes, dtype=np.int64)

    rng = np.random.default_rng(seed_value)

    remaining = np.arange(1, n_nodes, dtype=np.int64)
    chosen = rng.choice(remaining, size=max_nodes - 1, replace=False)
    keep = np.concatenate([np.array([0], dtype=np.int64), chosen])
    keep.sort()
    return keep


def build_tree_from_swc(
    path: Path,
    max_nodes: int,
    seed_value: int,
    include_radius: bool = False,
) -> Dict[str, Any]:
    """
    Builds a parent-child tree from SWC.

    If downsampling, reconnects a node to nearest kept ancestor.
    """
    node_ids, xyz, radius, parent_ids = parse_swc(path)

    norm_xyz = normalize_xyz_per_neuron(xyz)
    n_nodes = len(node_ids)

    keep_idx = deterministic_keep_indices(n_nodes, max_nodes, seed_value)
    kept_ids = node_ids[keep_idx]
    keep_set = set(int(x) for x in kept_ids.tolist())

    id_to_full_idx = {int(nid): i for i, nid in enumerate(node_ids.tolist())}
    id_to_new_idx = {int(nid): i for i, nid in enumerate(kept_ids.tolist())}
    parent_by_id = {
        int(nid): int(pid)
        for nid, pid in zip(node_ids.tolist(), parent_ids.tolist())
    }

    children: List[List[int]] = [[] for _ in range(len(kept_ids))]

    root_new_idx = 0

    root_candidates = [int(nid) for nid, pid in zip(node_ids.tolist(), parent_ids.tolist()) if int(pid) == -1]
    for rid in root_candidates:
        if rid in id_to_new_idx:
            root_new_idx = id_to_new_idx[rid]
            break

    for child_id in kept_ids.tolist():
        child_id = int(child_id)
        child_new_idx = id_to_new_idx[child_id]

        parent_id = parent_by_id.get(child_id, -1)

        while parent_id != -1 and parent_id not in keep_set:
            parent_id = parent_by_id.get(parent_id, -1)

        if parent_id == -1:
            continue

        parent_new_idx = id_to_new_idx.get(parent_id, None)
        if parent_new_idx is None:
            continue

        if parent_new_idx != child_new_idx:
            children[parent_new_idx].append(child_new_idx)

    if include_radius:
        kept_radius = radius[keep_idx].reshape(-1, 1).astype(np.float32)
        r_scale = np.std(kept_radius)
        if r_scale < 1e-6:
            r_scale = 1.0
        kept_radius = (kept_radius - np.mean(kept_radius)) / r_scale
        features = np.concatenate([norm_xyz[keep_idx], kept_radius], axis=1)
    else:
        features = norm_xyz[keep_idx]

    return {
        "features": torch.tensor(features, dtype=torch.float32),
        "children": children,
        "root_idx": int(root_new_idx),
        "path": str(path),
    }

class NeuronTreeDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        body_col: str,
        label_col: str,
        label_to_idx: Dict[str, int],
        swc_index: Dict[str, Path],
        pos_table: Dict[str, np.ndarray],
        max_nodes: int,
        include_radius: bool = False,
    ):
        self.df = df.reset_index(drop=True).copy()
        self.body_col = body_col
        self.label_col = label_col
        self.label_to_idx = label_to_idx
        self.swc_index = swc_index
        self.pos_table = pos_table
        self.max_nodes = max_nodes
        self.include_radius = include_radius

        keep_rows = []
        missing = 0
        for _, row in self.df.iterrows():
            bid = str(row[self.body_col])
            if bid in self.swc_index:
                keep_rows.append(row)
            else:
                missing += 1

        self.df = pd.DataFrame(keep_rows).reset_index(drop=True)

        if missing:
            print(f"[dataset] Warning: skipped {missing} rows with missing SWC files.")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        bid = str(row[self.body_col])
        label_name = str(row[self.label_col])
        y = self.label_to_idx[label_name]

        swc_path = self.swc_index[bid]
        seed_value = int(float(bid)) if bid.replace(".", "", 1).isdigit() else abs(hash(bid)) % (2**32)

        tree = build_tree_from_swc(
            swc_path,
            max_nodes=self.max_nodes,
            seed_value=seed_value,
            include_radius=self.include_radius,
        )

        pos = self.pos_table.get(bid, np.zeros(6, dtype=np.float32))

        return {
            "tree": tree,
            "pos": torch.tensor(pos, dtype=torch.float32),
            "label": torch.tensor(y, dtype=torch.long),
            "body_id": bid,
            "type": label_name,
        }


def collate_tree_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    trees = [b["tree"] for b in batch]
    pos = torch.stack([b["pos"] for b in batch], dim=0)
    labels = torch.stack([b["label"] for b in batch], dim=0)
    body_ids = [b["body_id"] for b in batch]
    types = [b["type"] for b in batch]

    return {
        "trees": trees,
        "pos": pos,
        "labels": labels,
        "body_ids": body_ids,
        "types": types,
    }


class ChildSumTreeLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.iou_x = nn.Linear(input_dim, 3 * hidden_dim)
        self.iou_h = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)

        self.f_x = nn.Linear(input_dim, hidden_dim)
        self.f_h = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(
        self,
        features: torch.Tensor,
        children: List[List[int]],
        root_idx: int,
    ) -> torch.Tensor:
        device = features.device
        n = features.shape[0]

        h = [torch.zeros(self.hidden_dim, device=device) for _ in range(n)]
        c = [torch.zeros(self.hidden_dim, device=device) for _ in range(n)]

        for node in self._postorder(children, root_idx):
            child_indices = children[node]
            x = features[node]

            if len(child_indices) == 0:
                h_sum = torch.zeros(self.hidden_dim, device=device)
                iou = self.iou_x(x) + self.iou_h(h_sum)
                i, o, u = torch.chunk(iou, 3, dim=-1)
                i = torch.sigmoid(i)
                o = torch.sigmoid(o)
                u = torch.tanh(u)
                c_node = i * u
                h_node = o * torch.tanh(c_node)
            else:
                child_h = torch.stack([h[j] for j in child_indices], dim=0)
                child_c = torch.stack([c[j] for j in child_indices], dim=0)
                h_sum = child_h.sum(dim=0)

                iou = self.iou_x(x) + self.iou_h(h_sum)
                i, o, u = torch.chunk(iou, 3, dim=-1)
                i = torch.sigmoid(i)
                o = torch.sigmoid(o)
                u = torch.tanh(u)

                f = torch.sigmoid(
                    self.f_x(x).unsqueeze(0) + self.f_h(child_h)
                )

                c_node = i * u + torch.sum(f * child_c, dim=0)
                h_node = o * torch.tanh(c_node)

            h[node] = h_node
            c[node] = c_node

        return h[root_idx]

    @staticmethod
    def _postorder(children: List[List[int]], root_idx: int) -> List[int]:
        order = []
        stack = [(root_idx, False)]
        visited = set()

        while stack:
            node, expanded = stack.pop()

            if node in visited and not expanded:
                continue

            if expanded:
                order.append(node)
                visited.add(node)
            else:
                stack.append((node, True))
                for ch in children[node]:
                    if ch not in visited:
                        stack.append((ch, False))

        n = len(children)
        for node in range(n):
            if node not in visited:
                stack = [(node, False)]
                while stack:
                    u, expanded = stack.pop()
                    if u in visited and not expanded:
                        continue
                    if expanded:
                        order.append(u)
                        visited.add(u)
                    else:
                        stack.append((u, True))
                        for ch in children[u]:
                            if ch not in visited:
                                stack.append((ch, False))

        return order


class TreeRNNClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        node_input_dim: int = 3,
        hidden_dim: int = 128,
        pos_dim: int = 6,
        pos_embed_dim: int = 32,
        use_pos: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.use_pos = use_pos
        self.hidden_dim = hidden_dim

        self.node_embed = nn.Sequential(
            nn.Linear(node_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.tree_lstm = ChildSumTreeLSTM(hidden_dim, hidden_dim)

        if self.use_pos:
            self.pos_embed = nn.Sequential(
                nn.Linear(pos_dim, pos_embed_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(pos_embed_dim, pos_embed_dim),
                nn.ReLU(),
            )
            classifier_dim = hidden_dim + pos_embed_dim
        else:
            self.pos_embed = None
            classifier_dim = hidden_dim

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(classifier_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def encode_tree(self, tree: Dict[str, Any], device: torch.device) -> torch.Tensor:
        features = tree["features"].to(device)
        children = tree["children"]
        root_idx = int(tree["root_idx"])

        x = self.node_embed(features)
        return self.tree_lstm(x, children, root_idx)

    def forward(
        self,
        trees: List[Dict[str, Any]],
        pos: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = next(self.parameters()).device

        tree_embeds = torch.stack(
            [self.encode_tree(tree, device) for tree in trees],
            dim=0,
        )

        if self.use_pos:
            if pos is None:
                raise ValueError("pos cannot be None when use_pos=True.")
            pos = pos.to(device)
            pos_embeds = self.pos_embed(pos)
            x = torch.cat([tree_embeds, pos_embeds], dim=1)
        else:
            x = tree_embeds

        return self.classifier(x)

def top_k_accuracy(y_true: np.ndarray, probs: np.ndarray, k: int) -> float:
    if probs.shape[1] < k:
        k = probs.shape[1]
    topk = np.argsort(probs, axis=1)[:, -k:]
    correct = [yt in topk_i for yt, topk_i in zip(y_true, topk)]
    return float(np.mean(correct))


def compute_metrics_bundle(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    class_names: List[str],
    loss: Optional[float] = None,
    body_ids: Optional[List[str]] = None,
    true_types: Optional[List[str]] = None,
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    labels = np.arange(len(class_names))

    metrics: Dict[str, Any] = {
        "loss": None if loss is None else float(loss),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "top3_accuracy": top_k_accuracy(y_true, probs, k=3),
        "top5_accuracy": top_k_accuracy(y_true, probs, k=5),
    }

    try:
        metrics["auc_roc_macro_ovr"] = float(
            roc_auc_score(
                y_true,
                probs,
                labels=labels,
                multi_class="ovr",
                average="macro",
            )
        )
        metrics["auc_roc_weighted_ovr"] = float(
            roc_auc_score(
                y_true,
                probs,
                labels=labels,
                multi_class="ovr",
                average="weighted",
            )
        )
    except ValueError as e:
        metrics["auc_roc_macro_ovr"] = None
        metrics["auc_roc_weighted_ovr"] = None
        metrics["auc_roc_error"] = str(e)

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    per_class_df = (
        pd.DataFrame(report)
        .T
        .reset_index()
        .rename(columns={"index": "class"})
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)

    cm_norm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    cm_norm_df = pd.DataFrame(cm_norm, index=class_names, columns=class_names)

    pred_df = pd.DataFrame({
        "body_id": body_ids if body_ids is not None else [""] * len(y_true),
        "true_idx": y_true,
        "pred_idx": y_pred,
        "true_type": true_types if true_types is not None else [class_names[i] for i in y_true],
        "pred_type": [class_names[i] for i in y_pred],
        "correct": y_true == y_pred,
    })

    prob_df = pd.DataFrame(probs, columns=[f"prob_{c}" for c in class_names])
    prob_df.insert(0, "body_id", body_ids if body_ids is not None else [""] * len(y_true))
    prob_df.insert(1, "true_type", true_types if true_types is not None else [class_names[i] for i in y_true])

    return metrics, per_class_df, cm_df, cm_norm_df, pred_df, prob_df


def save_json(path: Path, obj: Dict[str, Any]) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def save_eval_outputs(
    out_dir: Path,
    prefix: str,
    metrics: Dict[str, Any],
    per_class_df: pd.DataFrame,
    cm_df: pd.DataFrame,
    cm_norm_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    prob_df: pd.DataFrame,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    save_json(out_dir / f"{prefix}_metrics.json", metrics)
    per_class_df.to_csv(out_dir / f"{prefix}_per_class_metrics.csv", index=False)
    cm_df.to_csv(out_dir / f"{prefix}_confusion_matrix.csv")
    cm_norm_df.to_csv(out_dir / f"{prefix}_confusion_matrix_norm_true.csv")
    pred_df.to_csv(out_dir / f"{prefix}_predictions.csv", index=False)
    prob_df.to_csv(out_dir / f"{prefix}_probabilities.csv", index=False)

    with open(out_dir / f"{prefix}_metrics.txt", "w") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")


def save_checkpoint(
    out_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_metric: float,
    args: argparse.Namespace,
    label_to_idx: Dict[str, int],
    class_names: List[str],
    name: str,
) -> None:
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ckpt = {
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "args": vars(args),
        "label_to_idx": label_to_idx,
        "class_names": class_names,
    }

    torch.save(ckpt, ckpt_dir / name)

def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Tuple[List[Dict[str, Any]], torch.Tensor, torch.Tensor]:
    trees = batch["trees"]
    pos = batch["pos"].to(device)
    labels = batch["labels"].to(device)
    return trees, pos, labels


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, float]:
    model.train()

    total_loss = 0.0
    n_batches = 0
    all_y = []
    all_pred = []

    for batch in tqdm(loader, desc="train", leave=False):
        trees, pos, labels = move_batch_to_device(batch, device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(trees, pos)
        loss = criterion(logits, labels)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        optimizer.step()

        preds = torch.argmax(logits, dim=1)

        total_loss += loss.item()
        n_batches += 1
        all_y.extend(labels.detach().cpu().numpy())
        all_pred.extend(preds.detach().cpu().numpy())

    all_y_np = np.asarray(all_y)
    all_pred_np = np.asarray(all_pred)

    return {
        "loss": float(total_loss / max(n_batches, 1)),
        "accuracy": float(accuracy_score(all_y_np, all_pred_np)),
        "balanced_accuracy": float(balanced_accuracy_score(all_y_np, all_pred_np)),
        "macro_f1": float(f1_score(all_y_np, all_pred_np, average="macro", zero_division=0)),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: List[str],
    desc: str = "val",
):
    model.eval()

    total_loss = 0.0
    n_batches = 0

    all_y = []
    all_pred = []
    all_probs = []
    all_body_ids = []
    all_true_types = []

    for batch in tqdm(loader, desc=desc, leave=False):
        trees, pos, labels = move_batch_to_device(batch, device)

        logits = model(trees, pos)
        loss = criterion(logits, labels)

        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1)

        total_loss += loss.item()
        n_batches += 1

        all_y.extend(labels.detach().cpu().numpy())
        all_pred.extend(preds.detach().cpu().numpy())
        all_probs.append(probs.detach().cpu().numpy())
        all_body_ids.extend(batch["body_ids"])
        all_true_types.extend(batch["types"])

    y_true = np.asarray(all_y, dtype=np.int64)
    y_pred = np.asarray(all_pred, dtype=np.int64)
    probs = np.concatenate(all_probs, axis=0).astype(np.float32)

    avg_loss = float(total_loss / max(n_batches, 1))

    return compute_metrics_bundle(
        y_true=y_true,
        y_pred=y_pred,
        probs=probs,
        class_names=class_names,
        loss=avg_loss,
        body_ids=all_body_ids,
        true_types=all_true_types,
    )

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", type=str, default="neuprint")
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--skeleton-dir", type=str, required=True)
    parser.add_argument("--synapse-csv", type=str, default=None)
    parser.add_argument("--out-dir", type=str, required=True)

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--max-nodes", type=int, default=2048)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-limit", action="store_true")

    parser.add_argument(
        "--feature-mode",
        choices=["shape_only", "shape_pos"],
        default="shape_pos",
    )

    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--pos-embed-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-every-epoch", action="store_true")
    parser.add_argument("--split-dir", type=str, default=None)
    parser.add_argument("--include-radius", action="store_true")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device} | Dataset: {args.dataset.upper()} | TreeRNN")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Save config immediately
    save_json(out_dir / "config.json", vars(args))

    df = pd.read_csv(args.csv)
    body_col = detect_body_col(df)
    label_col = detect_label_col(df)

    df[body_col] = df[body_col].astype(str)
    df[label_col] = df[label_col].astype(str)

    class_names = sorted(df[label_col].unique().tolist())
    label_to_idx = {c: i for i, c in enumerate(class_names)}
    num_classes = len(class_names)

    if args.limit is not None and not args.no_limit:
        try:
            df, _ = train_test_split(
                df,
                train_size=args.limit,
                stratify=df[label_col],
                random_state=args.seed,
            )
            df = df.reset_index(drop=True)
        except Exception:
            df = df.sample(n=min(args.limit, len(df)), random_state=args.seed).reset_index(drop=True)

    print(f"Total: {len(df)} neurons | {num_classes} classes")
    print(f"Skeleton folder: {args.skeleton_dir}")
    print(f"Feature mode: {args.feature_mode}")

    swc_index = build_swc_index(args.skeleton_dir)
    pos_table = load_position_table(args.synapse_csv, df[body_col].astype(str).tolist())

    if args.split_dir is not None:
        split_dir = Path(args.split_dir)
        train_df = pd.read_csv(split_dir / "train_split.csv")
        val_df = pd.read_csv(split_dir / "val_split.csv")
        test_df = pd.read_csv(split_dir / "test_split.csv")

        train_df[body_col] = train_df[body_col].astype(str)
        val_df[body_col] = val_df[body_col].astype(str)
        test_df[body_col] = test_df[body_col].astype(str)

        print(f"[split] Reusing split from {split_dir}")
    else:
        dev_df, test_df = train_test_split(
            df,
            test_size=0.10,
            stratify=df[label_col],
            random_state=args.seed,
        )

        train_df, val_df = train_test_split(
            dev_df,
            test_size=0.10,
            stratify=dev_df[label_col],
            random_state=args.seed,
        )

        train_df = train_df.reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)

        train_df.to_csv(out_dir / "train_split.csv", index=False)
        val_df.to_csv(out_dir / "val_split.csv", index=False)
        test_df.to_csv(out_dir / "test_split.csv", index=False)

    print(f"Train set: {len(train_df)} neurons")
    print(f"Val set  : {len(val_df)} neurons")
    print(f"Test set : {len(test_df)} neurons")

    save_json(out_dir / "label_to_idx.json", label_to_idx)
    save_json(out_dir / "idx_to_label.json", {str(i): c for c, i in label_to_idx.items()})

    train_dataset = NeuronTreeDataset(
        train_df,
        body_col=body_col,
        label_col=label_col,
        label_to_idx=label_to_idx,
        swc_index=swc_index,
        pos_table=pos_table,
        max_nodes=args.max_nodes,
        include_radius=args.include_radius,
    )

    val_dataset = NeuronTreeDataset(
        val_df,
        body_col=body_col,
        label_col=label_col,
        label_to_idx=label_to_idx,
        swc_index=swc_index,
        pos_table=pos_table,
        max_nodes=args.max_nodes,
        include_radius=args.include_radius,
    )

    test_dataset = NeuronTreeDataset(
        test_df,
        body_col=body_col,
        label_col=label_col,
        label_to_idx=label_to_idx,
        swc_index=swc_index,
        pos_table=pos_table,
        max_nodes=args.max_nodes,
        include_radius=args.include_radius,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_tree_batch,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_tree_batch,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_tree_batch,
        pin_memory=torch.cuda.is_available(),
    )

    train_labels = train_df[label_col].astype(str).map(label_to_idx).to_numpy()
    counts = np.bincount(train_labels, minlength=num_classes).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    node_input_dim = 4 if args.include_radius else 3
    use_pos = args.feature_mode == "shape_pos"

    model = TreeRNNClassifier(
        num_classes=num_classes,
        node_input_dim=node_input_dim,
        hidden_dim=args.hidden_dim,
        pos_dim=6,
        pos_embed_dim=args.pos_embed_dim,
        use_pos=use_pos,
        dropout=args.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=args.label_smoothing,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    start_epoch = 1
    best_metric = -1.0
    history: List[Dict[str, Any]] = []

    latest_ckpt = out_dir / "checkpoints" / "latest_checkpoint.pt"

    if args.resume and latest_ckpt.exists():
        print(f"[resume] Loading checkpoint: {latest_ckpt}")
        ckpt = torch.load(latest_ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_metric = float(ckpt.get("best_metric", -1.0))

        hist_path = out_dir / "epoch_history.csv"
        if hist_path.exists():
            history = pd.read_csv(hist_path).to_dict("records")

        print(f"[resume] Starting epoch {start_epoch}; best macroF1={best_metric:.4f}")

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        (
            val_metrics,
            val_per_class_df,
            val_cm_df,
            val_cm_norm_df,
            val_pred_df,
            val_prob_df,
        ) = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            class_names=class_names,
            desc="val",
        )

        elapsed_min = (time.time() - epoch_start) / 60.0

        row = {
            "epoch": epoch,
            "elapsed_min": elapsed_min,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_balanced_accuracy": train_metrics["balanced_accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "val_macro_precision": val_metrics["macro_precision"],
            "val_macro_recall": val_metrics["macro_recall"],
            "val_auc_roc_macro_ovr": val_metrics.get("auc_roc_macro_ovr"),
            "val_auc_roc_weighted_ovr": val_metrics.get("auc_roc_weighted_ovr"),
            "val_top3_accuracy": val_metrics["top3_accuracy"],
            "val_top5_accuracy": val_metrics["top5_accuracy"],
        }

        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "epoch_history.csv", index=False)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"loss {train_metrics['loss']:.4f}/{val_metrics['loss']:.4f} | "
            f"acc {train_metrics['accuracy']:.4f}/{val_metrics['accuracy']:.4f} | "
            f"macroF1 {train_metrics['macro_f1']:.4f}/{val_metrics['macro_f1']:.4f} | "
            f"balAcc {train_metrics['balanced_accuracy']:.4f}/{val_metrics['balanced_accuracy']:.4f} | "
            f"AUC {val_metrics.get('auc_roc_macro_ovr')} | "
            f"{elapsed_min:.1f} min"
        )

        if args.save_every_epoch:
            save_eval_outputs(
                out_dir=out_dir,
                prefix=f"epoch_{epoch:03d}_val",
                metrics=val_metrics,
                per_class_df=val_per_class_df,
                cm_df=val_cm_df,
                cm_norm_df=val_cm_norm_df,
                pred_df=val_pred_df,
                prob_df=val_prob_df,
            )

        is_best = val_metrics["macro_f1"] > best_metric
        if is_best:
            best_metric = float(val_metrics["macro_f1"])
            save_checkpoint(
                out_dir=out_dir,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_metric=best_metric,
                args=args,
                label_to_idx=label_to_idx,
                class_names=class_names,
                name="best_checkpoint.pt",
            )

        save_checkpoint(
            out_dir=out_dir,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_metric=best_metric,
            args=args,
            label_to_idx=label_to_idx,
            class_names=class_names,
            name="latest_checkpoint.pt",
        )

    print(f"Best validation macro F1: {best_metric:.4f}")

    best_ckpt = out_dir / "checkpoints" / "best_checkpoint.pt"
    if best_ckpt.exists():
        ckpt = torch.load(best_ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"[test] Loaded best checkpoint from epoch {ckpt['epoch']}")

    (
        test_metrics,
        test_per_class_df,
        test_cm_df,
        test_cm_norm_df,
        test_pred_df,
        test_prob_df,
    ) = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        class_names=class_names,
        desc="test",
    )

    save_eval_outputs(
        out_dir=out_dir,
        prefix="test",
        metrics=test_metrics,
        per_class_df=test_per_class_df,
        cm_df=test_cm_df,
        cm_norm_df=test_cm_norm_df,
        pred_df=test_pred_df,
        prob_df=test_prob_df,
    )

    print("\n=== Held-out test metrics ===")
    print(json.dumps(test_metrics, indent=2))

    print(f"\nSaved outputs to: {out_dir}")


if __name__ == "__main__":
    main()