"""
train_sparse_cv.py — 5-fold CV training with a Sparse 3D CNN (SpConv).

Same evaluation protocol as train_optic_lobe_cv.py:
  1. Fixed 10% test split (held out, evaluated once)
  2. 5-fold stratified CV on 90% dev set → find mean best epoch
  3. Retrain on full 90% dev for mean best epoch
  4. Evaluate once on test set — Accuracy, Macro F1, AUC-ROC, bootstrap CI

Usage:
    python sparse_model/train_sparse_cv.py \\
        --dataset neuprint \\
        --epochs 40 \\
        --no-limit \\
        --csv neuprint_optic_lobe_neurons.csv \\
        --synapse-csv neuprint_synapse_positions.csv \\
        --skeleton-dir /data/skeletons \\
        --cache-dir /data/voxel_cache \\
        --out-dir /data/results_sparse
"""

import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# ── import parent-repo modules without installing as a package ────────────────
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (f1_score, balanced_accuracy_score, accuracy_score,
                              confusion_matrix, roc_auc_score,
                              classification_report)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader
from tqdm import tqdm
import spconv.pytorch as spconv

from dataset_optic_lobe import OpticLobeDataset, DATASET_CONFIGS
from model_sparse import SparseNeuronNet


# ── Sparse tensor helpers ─────────────────────────────────────────────────────

def dense_to_sparse(voxels: torch.Tensor, device: torch.device) -> spconv.SparseConvTensor:
    """
    Convert a dense batch (B, 1, D, H, W) to a SpConv SparseConvTensor on device.
    Done on the main process after DataLoader returns the batch — avoids
    pickling the SparseConvTensor across worker processes.
    """
    B, _, D, H, W = voxels.shape
    all_coords = []
    all_feats  = []

    for b in range(B):
        # find occupied voxel coordinates
        occupied = voxels[b, 0].nonzero(as_tuple=False)   # (N, 3)
        if occupied.shape[0] == 0:
            occupied = torch.zeros(1, 3, dtype=torch.long)
        # prepend batch index
        batch_col = torch.full((occupied.shape[0], 1), b, dtype=torch.int32)
        coords    = torch.cat([batch_col, occupied.int()], dim=1)  # (N, 4)
        feats     = torch.ones(occupied.shape[0], 1, dtype=torch.float32)
        all_coords.append(coords)
        all_feats.append(feats)

    coords = torch.cat(all_coords, dim=0).to(device)   # (total_N, 4)
    feats  = torch.cat(all_feats,  dim=0).to(device)   # (total_N, 1)

    return spconv.SparseConvTensor(
        features=feats,
        indices=coords,
        spatial_shape=[D, H, W],
        batch_size=B,
    )


# ── Dataset / loader ──────────────────────────────────────────────────────────

def make_loader(split_df, cfg, label_to_idx, synapse_df, batch_size, augment,
                bbox_norm=False):
    ds = OpticLobeDataset(
        split_df,
        skeleton_dir=cfg["skeleton_dir"],
        cache_dir=cfg["cache_dir"],
        flip_midline=cfg["flip_midline"],
        pos_dataset=cfg["pos_dataset"],
        syn_id_col=cfg["syn_id_col"],
        syn_dataset=cfg["syn_dataset"],
        augment=augment,
        global_span=cfg["global_span"],
        bbox_norm=bbox_norm,
        synapse_df=synapse_df,
    )
    ds.label_to_idx = label_to_idx
    ds.idx_to_label = {i: l for l, i in label_to_idx.items()}
    return DataLoader(ds, batch_size=batch_size,
                      shuffle=augment, num_workers=4, pin_memory=True)


def class_weights_from_df(train_df, unique_labels, device):
    total  = len(train_df)
    counts = train_df['type'].value_counts().to_dict()
    w = [total / (len(unique_labels) * counts.get(l, 1)) for l in unique_labels]
    return torch.clamp(torch.tensor(w, dtype=torch.float32), max=5.0).to(device)


# ── Epoch runner ──────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss = 0.0
    preds_all, targets_all, probs_all = [], [], []

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for voxels, pos, labels in tqdm(loader, leave=False,
                                        desc="train" if train else "val  "):
            # convert dense batch → sparse tensor on GPU
            sp     = dense_to_sparse(voxels, device)
            labels = labels.to(device)

            out  = model(sp)
            loss = criterion(out, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += loss.item()
            probs = torch.softmax(out, dim=1).detach().cpu().numpy()
            preds_all.extend(torch.argmax(out, 1).detach().cpu().numpy())
            targets_all.extend(labels.cpu().numpy())
            probs_all.extend(probs)

    f1  = f1_score(targets_all, preds_all, average='macro', zero_division=0)
    bal = balanced_accuracy_score(targets_all, preds_all)
    return (total_loss / len(loader), f1, bal,
            np.array(preds_all), np.array(targets_all), np.array(probs_all))


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(targets, preds, probs, class_names):
    n_classes   = len(class_names)
    targets_bin = label_binarize(targets, classes=list(range(n_classes)))
    try:
        auc_macro = roc_auc_score(targets_bin, probs, average='macro', multi_class='ovr')
    except ValueError:
        auc_macro = float('nan')
    try:
        auc_micro = roc_auc_score(targets_bin, probs, average='micro', multi_class='ovr')
    except ValueError:
        auc_micro = float('nan')
    return {
        'acc':           accuracy_score(targets, preds),
        'bal_acc':       balanced_accuracy_score(targets, preds),
        'macro_f1':      f1_score(targets, preds, average='macro',    zero_division=0),
        'weighted_f1':   f1_score(targets, preds, average='weighted', zero_division=0),
        'auc_roc':       auc_macro,
        'auc_roc_micro': auc_micro,
        'report':        classification_report(targets, preds,
                                               labels=list(range(n_classes)),
                                               target_names=class_names,
                                               zero_division=0, digits=4),
        'report_dict':   classification_report(targets, preds,
                                               labels=list(range(n_classes)),
                                               target_names=class_names,
                                               zero_division=0, output_dict=True),
        'confusion_matrix': confusion_matrix(targets, preds).tolist(),
    }


def bootstrap_ci(targets, preds, probs, class_names, n_boot=1000, ci=95, seed=42):
    rng     = np.random.default_rng(seed)
    n       = len(targets)
    alpha   = (100 - ci) / 2
    n_cls   = len(class_names)
    targets = np.array(targets)
    preds   = np.array(preds)
    probs   = np.array(probs)

    boot = {m: [] for m in ['macro_f1', 'acc', 'bal_acc', 'auc_roc']}

    for _ in range(n_boot):
        idx  = rng.integers(0, n, size=n)
        t_b  = targets[idx]
        p_b  = preds[idx]
        pr_b = probs[idx]
        boot['macro_f1'].append(f1_score(t_b, p_b, average='macro', zero_division=0))
        boot['acc'].append(accuracy_score(t_b, p_b))
        boot['bal_acc'].append(balanced_accuracy_score(t_b, p_b))
        try:
            t_bin = label_binarize(t_b, classes=list(range(n_cls)))
            boot['auc_roc'].append(
                roc_auc_score(t_bin, pr_b, average='macro', multi_class='ovr'))
        except ValueError:
            boot['auc_roc'].append(float('nan'))

    result = {}
    for metric, vals in boot.items():
        arr = np.array(vals)
        result[metric] = {
            'mean':    float(np.nanmean(arr)),
            'ci_low':  float(np.nanpercentile(arr, alpha)),
            'ci_high': float(np.nanpercentile(arr, 100 - alpha)),
        }
    return result


def save_confusion_matrix(targets, preds, class_names, save_path, title=""):
    cm      = confusion_matrix(targets, preds, labels=list(range(len(class_names))))
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
    n       = len(class_names)
    fig_sz  = max(12, n * 0.45)
    fig, ax = plt.subplots(figsize=(fig_sz, fig_sz * 0.85))
    im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues', vmin=0, vmax=100)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='% of true class')
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=90, fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel('Predicted', fontsize=11); ax.set_ylabel('True', fontsize=11)
    if title:
        ax.set_title(title, fontsize=11)
    for i in range(n):
        for j in range(n):
            if cm[i, j] > 0:
                ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=6,
                        color='white' if cm_norm[i, j] > 50 else 'black')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ── One fold ──────────────────────────────────────────────────────────────────

def train_fold(train_loader, val_loader, class_weights, num_classes, device, epochs):
    model     = SparseNeuronNet(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_f1  = 0.0
    best_epoch   = 1
    best_state   = None

    for epoch in range(1, epochs + 1):
        tr_loss, tr_f1, _, _, _, _ = run_epoch(
            model, train_loader, criterion, optimizer, device, train=True)
        vl_loss, vl_f1, vl_bal, vp, vt, vprob = run_epoch(
            model, val_loader, criterion, None, device, train=False)
        scheduler.step()
        print(f"    Ep {epoch:02d} | Tr Loss {tr_loss:.3f} F1 {tr_f1:.3f} | "
              f"Val Loss {vl_loss:.3f} F1 {vl_f1:.3f} Bal {vl_bal:.3f}")
        if vl_f1 > best_val_f1:
            best_val_f1 = vl_f1
            best_epoch  = epoch
            best_state  = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    _, _, _, vp, vt, vprob = run_epoch(model, val_loader, criterion,
                                        None, device, train=False)
    return best_val_f1, best_epoch, vp, vt, vprob


# ── Retrain on full dev set ───────────────────────────────────────────────────

def retrain_on_dev(dev_loader, class_weights, num_classes, device, epochs):
    model     = SparseNeuronNet(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        tr_loss, tr_f1, _, _, _, _ = run_epoch(
            model, dev_loader, criterion, optimizer, device, train=True)
        scheduler.step()
        print(f"    Ep {epoch:02d} | Train Loss {tr_loss:.3f} F1 {tr_f1:.3f}")

    return model


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",      default="neuprint", choices=["neuprint", "flywire"])
    p.add_argument("--csv",          default=None)
    p.add_argument("--synapse-csv",  default=None)
    p.add_argument("--epochs",       type=int, default=40)
    p.add_argument("--batch",        type=int, default=32)
    p.add_argument("--no-limit",     action="store_true")
    p.add_argument("--limit",        type=int, default=2000)
    p.add_argument("--out-dir",      default="logs_sparse_cv")
    p.add_argument("--bbox-norm",    action="store_true")
    p.add_argument("--skeleton-dir", default=None)
    p.add_argument("--cache-dir",    default=None)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Dataset: {args.dataset.upper()} | Epochs: {args.epochs}")

    # ── Dataset config ────────────────────────────────────────────────────────
    cfg = DATASET_CONFIGS[args.dataset].copy()
    if args.skeleton_dir:
        cfg["skeleton_dir"] = args.skeleton_dir
    if args.cache_dir:
        cfg["cache_dir"]    = args.cache_dir

    csv  = args.csv or cfg["csv"]
    skel = cfg["skeleton_dir"]

    # ── Load CSV, filter missing SWC files ───────────────────────────────────
    df = pd.read_csv(csv)
    df['type'] = df['type'].astype(str).str.strip()
    df['exists'] = df['filename'].apply(
        lambda f: os.path.exists(os.path.join(skel, f)))
    missing = (~df['exists']).sum()
    if missing:
        print(f"[warn] {missing} SWC files missing — skipping")
    df = df[df['exists']].drop(columns='exists').copy()
    counts = df['type'].value_counts()
    df = df[df['type'].isin(counts[counts >= 3].index)].reset_index(drop=True)

    if not args.no_limit:
        df, _ = train_test_split(df, train_size=min(args.limit, len(df)),
                                 stratify=df['type'], random_state=42)
        df = df.reset_index(drop=True)

    unique_labels = sorted(df['type'].unique())
    label_to_idx  = {label: i for i, label in enumerate(unique_labels)}
    num_classes   = len(unique_labels)
    class_names   = list(unique_labels)
    print(f"Total: {len(df)} neurons | {num_classes} classes")

    # ── Synapse CSV ───────────────────────────────────────────────────────────
    synapse_df = None
    if args.synapse_csv and os.path.exists(args.synapse_csv):
        synapse_df = pd.read_csv(args.synapse_csv)
        print(f"[pos] Synapse CSV loaded ({len(synapse_df)} neurons)")

    # ── Train/test split ──────────────────────────────────────────────────────
    dev_df, test_df = train_test_split(df, test_size=0.1,
                                       stratify=df['type'], random_state=42)
    dev_df  = dev_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    print(f"\nDev set : {len(dev_df)} neurons (90%)")
    print(f"Test set: {len(test_df)} neurons (10%) — held out")

    # ── 5-fold CV ─────────────────────────────────────────────────────────────
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_metrics = []
    best_epochs  = []

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(dev_df, dev_df['type'])):
        train_df = dev_df.iloc[train_idx].reset_index(drop=True)
        val_df   = dev_df.iloc[val_idx].reset_index(drop=True)
        print(f"\n  Fold {fold_idx+1}/5 | Train {len(train_df)} | Val {len(val_df)}")

        cw = class_weights_from_df(train_df, unique_labels, device)

        train_loader = make_loader(train_df, cfg, label_to_idx, synapse_df,
                                   args.batch, augment=True,  bbox_norm=args.bbox_norm)
        val_loader   = make_loader(val_df,   cfg, label_to_idx, synapse_df,
                                   args.batch, augment=False, bbox_norm=args.bbox_norm)

        best_val_f1, best_epoch, vp, vt, vprob = train_fold(
            train_loader, val_loader, cw, num_classes, device, args.epochs)

        metrics = compute_metrics(vt, vp, vprob, class_names)
        fold_metrics.append(metrics)
        best_epochs.append(best_epoch)
        print(f"  Fold {fold_idx+1} | Best epoch {best_epoch} | "
              f"MacroF1 {metrics['macro_f1']:.4f} | Acc {metrics['acc']:.4f} | "
              f"AUC-ROC {metrics['auc_roc']:.4f}")

    # ── CV summary ────────────────────────────────────────────────────────────
    mean_best_epoch = int(round(np.mean(best_epochs)))
    print(f"\n  Mean best epoch: {mean_best_epoch}  (folds: {best_epochs})")
    for metric in ['macro_f1', 'acc', 'bal_acc', 'auc_roc']:
        vals = [m[metric] for m in fold_metrics]
        print(f"  {metric:<20s}  {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

    # ── Retrain on full dev set ───────────────────────────────────────────────
    print(f"\n  Retraining on full dev set ({len(dev_df)} neurons) "
          f"for {mean_best_epoch} epochs...")
    dev_cw     = class_weights_from_df(dev_df, unique_labels, device)
    dev_loader = make_loader(dev_df, cfg, label_to_idx, synapse_df,
                             args.batch, augment=True, bbox_norm=args.bbox_norm)
    final_model = retrain_on_dev(dev_loader, dev_cw, num_classes, device, mean_best_epoch)

    # ── Evaluate on test set ──────────────────────────────────────────────────
    print(f"\n  Evaluating on held-out test set ({len(test_df)} neurons)...")
    test_loader = make_loader(test_df, cfg, label_to_idx, synapse_df,
                              args.batch, augment=False, bbox_norm=args.bbox_norm)

    final_model.eval()
    preds_all, targets_all, probs_all = [], [], []
    with torch.no_grad():
        for voxels, pos, labels in tqdm(test_loader, leave=False, desc="test "):
            sp  = dense_to_sparse(voxels, device)
            out = final_model(sp)
            probs_all.extend(torch.softmax(out, 1).cpu().numpy())
            preds_all.extend(torch.argmax(out, 1).cpu().numpy())
            targets_all.extend(labels.numpy())

    test_metrics = compute_metrics(np.array(targets_all), np.array(preds_all),
                                   np.array(probs_all), class_names)

    print(f"\n  Computing bootstrap CI (1000 resamples)...")
    boot = bootstrap_ci(np.array(targets_all), np.array(preds_all),
                        np.array(probs_all), class_names)

    print(f"\n  ── FINAL TEST RESULTS (sparse_cnn) ──────────────────────────")
    print(f"  Accuracy          : {test_metrics['acc']:.4f}  "
          f"[{boot['acc']['ci_low']:.4f}, {boot['acc']['ci_high']:.4f}]")
    print(f"  Macro F1          : {test_metrics['macro_f1']:.4f}  "
          f"[{boot['macro_f1']['ci_low']:.4f}, {boot['macro_f1']['ci_high']:.4f}]")
    print(f"  Balanced Accuracy : {test_metrics['bal_acc']:.4f}  "
          f"[{boot['bal_acc']['ci_low']:.4f}, {boot['bal_acc']['ci_high']:.4f}]")
    print(f"  AUC-ROC (macro)   : {test_metrics['auc_roc']:.4f}  "
          f"[{boot['auc_roc']['ci_low']:.4f}, {boot['auc_roc']['ci_high']:.4f}]")

    # ── Save outputs ──────────────────────────────────────────────────────────
    test_path = os.path.join(args.out_dir, "sparse_cnn_test_metrics.txt")
    with open(test_path, 'w') as f:
        f.write("Model: sparse_cnn (SpConv)\n")
        f.write(f"Final model: 90% dev, {mean_best_epoch} epochs\n")
        f.write(f"Test set: 10% held-out ({len(test_df)} neurons)\n")
        f.write("=" * 60 + "\n")
        f.write(f"  Accuracy          : {test_metrics['acc']:.4f}"
                f"  [{boot['acc']['ci_low']:.4f}, {boot['acc']['ci_high']:.4f}]\n")
        f.write(f"  Balanced Accuracy : {test_metrics['bal_acc']:.4f}"
                f"  [{boot['bal_acc']['ci_low']:.4f}, {boot['bal_acc']['ci_high']:.4f}]\n")
        f.write(f"  Macro F1          : {test_metrics['macro_f1']:.4f}"
                f"  [{boot['macro_f1']['ci_low']:.4f}, {boot['macro_f1']['ci_high']:.4f}]\n")
        f.write(f"  AUC-ROC (macro)   : {test_metrics['auc_roc']:.4f}"
                f"  [{boot['auc_roc']['ci_low']:.4f}, {boot['auc_roc']['ci_high']:.4f}]\n")
        f.write("\nPER-CLASS METRICS\n" + "=" * 60 + "\n")
        f.write(test_metrics['report'])
    print(f"  Test metrics saved: {test_path}")

    # Confusion matrix
    cm_path = os.path.join(args.out_dir, "sparse_cnn_confusion_matrix.png")
    save_confusion_matrix(np.array(targets_all), np.array(preds_all),
                          class_names, cm_path,
                          title="Sparse CNN — Test Set Confusion Matrix")
    print(f"  Confusion matrix  : {cm_path}")

    # Model weights
    weights_path = os.path.join(args.out_dir, "sparse_cnn_final_model.pt")
    torch.save({
        'model_state':  final_model.state_dict(),
        'label_to_idx': label_to_idx,
        'class_names':  class_names,
        'num_classes':  num_classes,
        'dataset':      args.dataset,
        'epochs':       mean_best_epoch,
        'model_type':   'sparse_cnn',
    }, weights_path)
    print(f"  Model weights     : {weights_path}")

    # Bootstrap CI JSON
    import json
    boot_path = os.path.join(args.out_dir, 'sparse_cnn_bootstrap_ci.json')
    with open(boot_path, 'w') as f:
        json.dump({'sparse_cnn': boot}, f, indent=2)
    print(f"  Bootstrap CI      : {boot_path}")


if __name__ == "__main__":
    main()
