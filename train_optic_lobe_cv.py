# -*- coding: utf-8 -*-
"""
Evaluation pipeline for optic lobe neuron classification.

Protocol:
  1. Split once upfront: 10% test (held out permanently, stratified by type)
  2. 5-fold stratified CV on the 90% dev set
       - Each fold: ~72% train / ~18% val / 10% test (fixed)
       - Track mean +/- std across folds
       - Record best epoch per fold
  3. Retrain on full 90% dev set using mean best epoch from CV
  4. Evaluate ONCE on held-out 10% test set
       - Accuracy, Macro F1, Confusion matrix, Per-class report

Usage:
    python train_optic_lobe_cv.py --dataset neuprint --model all --no-limit --epochs 30
    python train_optic_lobe_cv.py --dataset neuprint --synapse-csv neuprint_synapse_positions.csv
"""
import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (f1_score, balanced_accuracy_score, accuracy_score,
                              precision_score, recall_score, classification_report,
                              confusion_matrix, roc_auc_score)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset_optic_lobe import OpticLobeDataset, DATASET_CONFIGS
from model import Neuron3DCNN as ShapeOnlyModel
from model_pos import Neuron3DCNN as ShapePosModel
from preprocessing import GLOBAL_SPAN_NEUPRINT, GLOBAL_SPAN_FLYWIRE


# ── Position-only MLP ─────────────────────────────────────────────────────────

class PosOnlyModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )
    def forward(self, pos):
        return self.net(pos)


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_model(model_type, num_classes, device):
    if model_type == "shape_only":
        return ShapeOnlyModel(num_classes=num_classes).to(device)
    elif model_type == "pos_only":
        return PosOnlyModel(num_classes=num_classes).to(device)
    else:
        return ShapePosModel(num_classes=num_classes).to(device)


def make_loader(split_df, cfg, label_to_idx, synapse_df, batch_size, augment,
                bbox_norm=False):
    ds = OpticLobeDataset(
        split_df,
        skeleton_dir=cfg["skeleton_dir"],
        cache_dir=cfg["cache_dir"],
        flip_midline=cfg["flip_midline"],
        pos_dataset=cfg["pos_dataset"],
        syn_id_col=cfg["syn_id_col"],    # driven by --dataset flag via DATASET_CONFIGS
        syn_dataset=cfg["syn_dataset"],  # driven by --dataset flag via DATASET_CONFIGS
        augment=augment,
        global_span=cfg["global_span"],
        bbox_norm=bbox_norm,
        synapse_df=synapse_df,
    )
    ds.label_to_idx = label_to_idx
    ds.idx_to_label = {i: l for l, i in label_to_idx.items()}
    return DataLoader(ds, batch_size=batch_size,
                      shuffle=augment, num_workers=4)


def class_weights_from_df(train_df, unique_labels, device):
    total  = len(train_df)
    counts = train_df['type'].value_counts().to_dict()
    w = [total / (len(unique_labels) * counts.get(l, 1)) for l in unique_labels]
    return torch.clamp(torch.tensor(w, dtype=torch.float32), max=5.0).to(device)


def run_epoch(model, loader, criterion, optimizer, device, model_type, train=True):
    model.train() if train else model.eval()
    total_loss, preds_all, targets_all, probs_all = 0.0, [], [], []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for voxels, pos, labels in tqdm(loader, leave=False,
                                        desc="train" if train else "val  "):
            voxels  = voxels.to(device)
            pos     = pos.to(device)
            labels  = labels.to(device)
            if model_type == "shape_only":
                out = model(voxels)
            elif model_type == "pos_only":
                out = model(pos)
            else:
                out = model(voxels, pos)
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
    return total_loss / len(loader), f1, bal, np.array(preds_all), np.array(targets_all), np.array(probs_all)


def compute_metrics(targets, preds, probs, class_names):
    """Full metric suite including AUC-ROC."""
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
        'macro_p':       precision_score(targets, preds, average='macro', zero_division=0),
        'macro_r':       recall_score(targets,    preds, average='macro', zero_division=0),
        'auc_roc':       auc_macro,
        'auc_roc_micro': auc_micro,
        'report':       classification_report(targets, preds,
                                              labels=list(range(n_classes)),
                                              target_names=class_names,
                                              zero_division=0, digits=4),
        'report_dict':  classification_report(targets, preds,
                                              labels=list(range(n_classes)),
                                              target_names=class_names,
                                              zero_division=0, output_dict=True),
        'confusion_matrix': confusion_matrix(targets, preds).tolist(),
    }


# ── Bootstrap CI on test-set metrics ─────────────────────────────────────────

def bootstrap_ci(targets, preds, probs, class_names, n_boot=1000, ci=95, seed=42):
    """
    Resample (targets, preds, probs) with replacement n_boot times.
    Returns {metric: {mean, ci_low, ci_high}} at the given CI level.
    """
    rng      = np.random.default_rng(seed)
    n        = len(targets)
    alpha    = (100 - ci) / 2          # e.g. 2.5 for 95% CI
    n_cls    = len(class_names)
    targets  = np.array(targets)
    preds    = np.array(preds)
    probs    = np.array(probs)

    boot_metrics = {m: [] for m in
                    ['macro_f1', 'weighted_f1', 'acc', 'bal_acc', 'auc_roc']}

    for _ in range(n_boot):
        idx      = rng.integers(0, n, size=n)
        t_b, p_b, pr_b = targets[idx], preds[idx], probs[idx]

        boot_metrics['macro_f1'].append(
            f1_score(t_b, p_b, average='macro', zero_division=0))
        boot_metrics['weighted_f1'].append(
            f1_score(t_b, p_b, average='weighted', zero_division=0))
        boot_metrics['acc'].append(accuracy_score(t_b, p_b))
        boot_metrics['bal_acc'].append(balanced_accuracy_score(t_b, p_b))
        try:
            t_bin = label_binarize(t_b, classes=list(range(n_cls)))
            boot_metrics['auc_roc'].append(
                roc_auc_score(t_bin, pr_b, average='macro', multi_class='ovr'))
        except ValueError:
            boot_metrics['auc_roc'].append(float('nan'))

    result = {}
    for metric, vals in boot_metrics.items():
        arr = np.array(vals)
        result[metric] = {
            'mean':    float(np.nanmean(arr)),
            'ci_low':  float(np.nanpercentile(arr, alpha)),
            'ci_high': float(np.nanpercentile(arr, 100 - alpha)),
            'ci':      ci,
            'n_boot':  n_boot,
        }
    return result


# ── Confusion matrix plot ─────────────────────────────────────────────────────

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


# ── Per-class F1 plots ───────────────────────────────────────────────────────

def save_per_class_f1(report_dict, class_names, train_counts, out_dir, model_type):
    skips = {'accuracy', 'macro avg', 'weighted avg'}
    classes  = [c for c in class_names if c not in skips and c in report_dict]
    f1s      = np.array([report_dict[c]['f1-score'] for c in classes])
    counts   = np.array([train_counts.get(c, 0)     for c in classes])

    order    = np.argsort(f1s)
    classes  = [classes[i] for i in order]
    f1s      = f1s[order]
    counts   = counts[order]

    # ── Plot 1: sorted bar chart of per-class F1 ──────────────────────────────
    fig, ax = plt.subplots(figsize=(14, max(6, len(classes) * 0.28)))
    y = np.arange(len(classes))
    ax.barh(y, f1s, color='steelblue', alpha=0.8)
    ax.axvline(np.mean(f1s), color='tomato', linestyle='--', linewidth=1.2,
               label=f'Mean F1 = {np.mean(f1s):.3f}')
    ax.set_yticks(y); ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel('F1 Score'); ax.set_xlim(0, 1.05)
    ax.set_title(f'{model_type} — Per-Class F1 (Test Set, sorted)', fontsize=11)
    ax.legend(); ax.grid(True, alpha=0.2, axis='x')
    plt.tight_layout()
    path1 = os.path.join(out_dir, f'{model_type}_per_class_f1.png')
    plt.savefig(path1, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Per-class F1      : {path1}")

    # ── Plot 2: same bars colored by training sample count ────────────────────
    norm    = plt.Normalize(vmin=counts.min(), vmax=counts.max())
    cmap    = plt.cm.YlOrRd
    colors  = cmap(norm(counts))

    fig, ax = plt.subplots(figsize=(14, max(6, len(classes) * 0.28)))
    bars = ax.barh(y, f1s, color=colors, alpha=0.9)
    ax.axvline(np.mean(f1s), color='black', linestyle='--', linewidth=1.2,
               label=f'Mean F1 = {np.mean(f1s):.3f}')
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label='Training samples per class')
    ax.set_yticks(y); ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel('F1 Score'); ax.set_xlim(0, 1.05)
    ax.set_title(f'{model_type} — Per-Class F1 Colored by Training Count', fontsize=11)
    ax.legend(); ax.grid(True, alpha=0.2, axis='x')
    plt.tight_layout()
    path2 = os.path.join(out_dir, f'{model_type}_per_class_f1_by_count.png')
    plt.savefig(path2, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  F1 by train count : {path2}")


# ── Delta F1 plot: shape+pos vs shape_only ───────────────────────────────────

def save_delta_f1_plot(report_dict_shape, report_dict_pos, out_dir):
    """
    Horizontal bar chart of F1(shape+pos) - F1(shape_only) per class.
    Positive = position helps, negative = position hurts.
    Saved to {out_dir}/delta_f1.png.
    """
    skip = {'accuracy', 'macro avg', 'weighted avg', 'micro avg', 'samples avg'}
    f1_shape = {k: v['f1-score'] for k, v in report_dict_shape.items()
                if k not in skip and isinstance(v, dict)}
    f1_pos   = {k: v['f1-score'] for k, v in report_dict_pos.items()
                if k not in skip and isinstance(v, dict)}

    common = sorted(set(f1_shape) & set(f1_pos))
    if not common:
        print("  [delta F1] No common classes found — skipping plot.")
        return

    deltas     = {c: f1_pos[c] - f1_shape[c] for c in common}
    sorted_cls = sorted(deltas, key=lambda c: deltas[c])
    delta_vals = [deltas[c] for c in sorted_cls]

    n     = len(sorted_cls)
    fig_h = max(8, n * 0.32)
    fig, ax = plt.subplots(figsize=(10, fig_h))

    colors = ['#d73027' if d < 0 else '#4393c3' if d < 0.05
              else '#2166ac' for d in delta_vals]
    bars = ax.barh(range(n), delta_vals, color=colors, edgecolor='white',
                   linewidth=0.4, height=0.75)

    for i, (bar, val) in enumerate(zip(bars, delta_vals)):
        x_pos = val + (0.002 if val >= 0 else -0.002)
        ha    = 'left' if val >= 0 else 'right'
        ax.text(x_pos, i, f'{val:+.3f}', va='center', ha=ha,
                fontsize=7.5, color='#222222')

    ax.set_yticks(range(n))
    ax.set_yticklabels(sorted_cls, fontsize=9)
    ax.axvline(0, color='black', linewidth=0.8, linestyle='-')
    ax.set_xlabel('Delta F1  (shape+position - shape only)', fontsize=12)
    ax.set_title('Per-class F1 improvement from adding synapse position\n'
                 'shape+pos vs shape only  |  neuPrint optic lobe',
                 fontsize=12, fontweight='bold', pad=12)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.set_xlim(min(delta_vals) - 0.08, max(delta_vals) + 0.08)

    pos_patch = mpatches.Patch(color='#2166ac', label='position helps (large)')
    sml_patch = mpatches.Patch(color='#4393c3', label='position helps (small)')
    neg_patch = mpatches.Patch(color='#d73027', label='position hurts')
    ax.legend(handles=[pos_patch, sml_patch, neg_patch],
              loc='lower right', fontsize=9, framealpha=0.8)

    n_pos  = sum(1 for d in delta_vals if d > 0)
    n_neg  = sum(1 for d in delta_vals if d < 0)
    mean_d = np.mean(delta_vals)
    ax.text(0.01, 0.99,
            f'{n_pos}/{n} types improved  |  {n_neg}/{n} hurt  |  mean delta {mean_d:+.3f}',
            transform=ax.transAxes, va='top', ha='left', fontsize=9, color='#444444',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    plt.tight_layout()
    out_path = os.path.join(out_dir, 'delta_f1.png')
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  Delta F1 plot     : {out_path}")

    print(f"\n  Top 10 types where position helps most:")
    for c in reversed(sorted_cls[-10:]):
        print(f"    {c:<20s}  {f1_shape[c]:.3f} -> {f1_pos[c]:.3f}  (delta {deltas[c]:+.3f})")
    losers = [c for c in sorted_cls[:5] if deltas[c] < 0]
    if losers:
        print(f"  Types where position hurts:")
        for c in losers:
            print(f"    {c:<20s}  {f1_shape[c]:.3f} -> {f1_pos[c]:.3f}  (delta {deltas[c]:+.3f})")


# ── CV summary plot ───────────────────────────────────────────────────────────

def save_cv_plot(all_fold_metrics, model_type, out_dir):
    metrics_to_plot = ['macro_f1', 'acc', 'bal_acc', 'auc_roc']
    n_folds = len(all_fold_metrics)
    folds   = range(1, n_folds + 1)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle(f'5-Fold CV Results — {model_type}', fontsize=13, fontweight='bold')
    colors = ['steelblue', 'mediumseagreen', 'mediumpurple', 'tomato']

    for ax, metric, color in zip(axes.flat, metrics_to_plot, colors):
        vals = [all_fold_metrics[k][metric] for k in range(n_folds)]
        mean, std = np.mean(vals), np.std(vals)
        ax.plot(folds, vals, marker='o', color=color, linewidth=2)
        ax.axhline(mean, color=color, linestyle='--', alpha=0.6,
                   label=f'mean {mean:.4f} +/- {std:.4f}')
        ax.fill_between(folds, mean - std, mean + std, color=color, alpha=0.1)
        ax.set_title(metric.replace('_', ' ').title())
        ax.set_xlabel('Fold'); ax.set_xticks(list(folds))
        ax.set_ylim(0, 1); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(out_dir, f'{model_type}_cv_plot.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  CV plot: {path}")


# ── Train one fold ────────────────────────────────────────────────────────────

def train_fold(model_type, train_loader, val_loader, class_weights,
               num_classes, device, epochs):
    model     = make_model(model_type, num_classes, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_f1, best_epoch, best_state = 0.0, 1, None

    for epoch in range(1, epochs + 1):
        tr_loss, tr_f1, _, _, _, _       = run_epoch(model, train_loader, criterion,
                                                      optimizer, device, model_type, True)
        vl_loss, vl_f1, vl_bal, vp, vt, vprob = run_epoch(model, val_loader, criterion,
                                                            None, device, model_type, False)
        scheduler.step()
        print(f"    Ep {epoch:02d} | Tr Loss {tr_loss:.3f} F1 {tr_f1:.3f} | "
              f"Val Loss {vl_loss:.3f} F1 {vl_f1:.3f} Bal {vl_bal:.3f}")
        if vl_f1 > best_val_f1:
            best_val_f1  = vl_f1
            best_epoch   = epoch
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    # Re-evaluate best model on val set for final fold metrics
    _, _, _, vp, vt, vprob = run_epoch(model, val_loader, criterion,
                                        None, device, model_type, False)
    return best_val_f1, best_epoch, vp, vt, vprob


# ── Retrain on full dev set ───────────────────────────────────────────────────

def retrain_on_dev(model_type, dev_loader, class_weights, num_classes, device, epochs):
    """Train on full 90% dev set for a fixed number of epochs (no val needed)."""
    model     = make_model(model_type, num_classes, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        tr_loss, tr_f1, _, _, _, _ = run_epoch(model, dev_loader, criterion,
                                               optimizer, device, model_type, True)
        scheduler.step()
        print(f"    Ep {epoch:02d} | Train Loss {tr_loss:.3f} F1 {tr_f1:.3f}")

    return model


# ── Shuffle-label control ────────────────────────────────────────────────────

def run_shuffle_control(model_type, dev_df, test_df, cfg, label_to_idx,
                        synapse_df, unique_labels, num_classes, device,
                        epochs, batch_size, out_dir):
    """
    Permute labels randomly, train one fold for `epochs` epochs, evaluate on
    shuffled test set.  Should achieve ~chance performance (1/N ≈ 2.6% for 38
    classes).  Any result meaningfully above chance indicates a data-leak.
    """
    rng = np.random.default_rng(seed=0)

    # Shuffle labels within dev and test independently (preserves marginal dist)
    shuf_dev  = dev_df.copy()
    shuf_test = test_df.copy()
    shuf_dev['type']  = rng.permutation(shuf_dev['type'].values)
    shuf_test['type'] = rng.permutation(shuf_test['type'].values)

    # One fold: 80/20 split of shuffled dev (no CV needed for a sanity check)
    from sklearn.model_selection import train_test_split as tts
    shuf_train, shuf_val = tts(shuf_dev, test_size=0.2, random_state=0)

    cw           = class_weights_from_df(shuf_train, unique_labels, device)
    train_loader = make_loader(shuf_train, cfg, label_to_idx, synapse_df, batch_size, augment=True)
    val_loader   = make_loader(shuf_val,   cfg, label_to_idx, synapse_df, batch_size, augment=False)
    test_loader  = make_loader(shuf_test,  cfg, label_to_idx, synapse_df, batch_size, augment=False)

    model     = make_model(model_type, num_classes, device)
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"\n  [shuffle control] Training {model_type} on permuted labels "
          f"({epochs} epochs)...")
    for epoch in range(1, epochs + 1):
        tr_loss, tr_f1, _, _, _, _ = run_epoch(model, train_loader, criterion,
                                               optimizer, device, model_type, True)
        vl_loss, vl_f1, _, _, _, _ = run_epoch(model, val_loader, criterion,
                                               None, device, model_type, False)
        scheduler.step()
        print(f"    Ep {epoch:02d} | Tr Loss {tr_loss:.3f} F1 {tr_f1:.3f} | "
              f"Val Loss {vl_loss:.3f} F1 {vl_f1:.3f}")

    model.eval()
    preds_all, targets_all, probs_all = [], [], []
    with torch.no_grad():
        for voxels, pos, labels in tqdm(test_loader, leave=False, desc="shuf "):
            voxels = voxels.to(device); pos = pos.to(device)
            if model_type == "shape_only":
                out = model(voxels)
            elif model_type == "pos_only":
                out = model(pos)
            else:
                out = model(voxels, pos)
            probs_all.extend(torch.softmax(out, 1).cpu().numpy())
            preds_all.extend(torch.argmax(out, 1).cpu().numpy())
            targets_all.extend(labels.numpy())

    class_names = [l for l in unique_labels]
    shuf_metrics = compute_metrics(np.array(targets_all), np.array(preds_all),
                                   np.array(probs_all), class_names)

    print(f"\n  [shuffle control] RESULTS ({model_type}) — should be near chance "
          f"(1/{num_classes} = {1/num_classes:.3f})")
    print(f"  Accuracy          : {shuf_metrics['acc']:.4f}")
    print(f"  Macro F1          : {shuf_metrics['macro_f1']:.4f}")
    print(f"  Balanced Accuracy : {shuf_metrics['bal_acc']:.4f}")
    print(f"  AUC-ROC (macro)   : {shuf_metrics['auc_roc']:.4f}")

    path = os.path.join(out_dir, f"{model_type}_shuffle_control_metrics.txt")
    with open(path, 'w') as f:
        f.write(f"SHUFFLE-LABEL CONTROL — {model_type}\n")
        f.write(f"Labels randomly permuted; inputs unchanged.\n")
        f.write(f"Chance level: 1/{num_classes} = {1/num_classes:.4f}\n")
        f.write("=" * 60 + "\n")
        f.write(f"  Accuracy          : {shuf_metrics['acc']:.4f}\n")
        f.write(f"  Balanced Accuracy : {shuf_metrics['bal_acc']:.4f}\n")
        f.write(f"  Macro F1          : {shuf_metrics['macro_f1']:.4f}\n")
        f.write(f"  AUC-ROC (macro)   : {shuf_metrics['auc_roc']:.4f}\n")
        f.write(f"  AUC-ROC (micro)   : {shuf_metrics['auc_roc_micro']:.4f}\n")
    print(f"  Shuffle metrics   : {path}")

    return shuf_metrics


def save_shuffle_comparison_plot(real_metrics, shuf_metrics, model_type,
                                 num_classes, out_dir):
    metrics  = ['acc', 'macro_f1', 'bal_acc', 'auc_roc']
    labels   = ['Accuracy', 'Macro F1', 'Balanced Acc', 'AUC-ROC\n(macro)']
    real_vals = [real_metrics[m] for m in metrics]
    shuf_vals = [shuf_metrics[m] for m in metrics]
    chance    = 1.0 / num_classes

    x   = np.arange(len(metrics))
    w   = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w/2, real_vals, w, label='Real labels',    color='steelblue', alpha=0.85)
    ax.bar(x + w/2, shuf_vals, w, label='Shuffled labels', color='tomato',   alpha=0.85)
    ax.axhline(chance, color='black', linestyle='--', linewidth=1,
               label=f'Chance (1/{num_classes} = {chance:.3f})')

    for i, (rv, sv) in enumerate(zip(real_vals, shuf_vals)):
        ax.text(i - w/2, rv + 0.01, f'{rv:.3f}', ha='center', va='bottom', fontsize=8)
        ax.text(i + w/2, sv + 0.01, f'{sv:.3f}', ha='center', va='bottom', fontsize=8)

    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Score')
    ax.set_title(f'{model_type} — Real vs Shuffle-Label Control', fontsize=11)
    ax.legend(); ax.grid(True, alpha=0.2, axis='y')
    plt.tight_layout()
    path = os.path.join(out_dir, f'{model_type}_shuffle_comparison.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Shuffle plot      : {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",      default="neuprint", choices=["neuprint", "flywire"])
    p.add_argument("--csv",          default=None)
    p.add_argument("--synapse-csv",  default=None)
    p.add_argument("--model",        default="all",
                   choices=["all", "shape_only", "pos_only", "shape_pos"])
    p.add_argument("--epochs",       type=int, default=30)
    p.add_argument("--batch",        type=int, default=32)
    p.add_argument("--no-limit",     action="store_true")
    p.add_argument("--limit",        type=int, default=2000)
    p.add_argument("--out-dir",      default="logs_cv")
    p.add_argument("--shuffle-control", action="store_true",
                   help="Run shuffle-label sanity check after each model")
    p.add_argument("--bbox-norm",       action="store_true",
                   help="Normalize each neuron to its own bounding box instead of "
                        "a fixed global span. Makes voxel representations scale-invariant "
                        "and comparable across datasets (for cross-dataset transfer).")
    p.add_argument("--skeleton-dir",   default=None,
                   help="Override skeleton directory from DATASET_CONFIGS.")
    p.add_argument("--cache-dir",      default=None,
                   help="Override voxel cache directory from DATASET_CONFIGS.")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Dataset: {args.dataset.upper()} | Epochs: {args.epochs}")

    # ── Load full dataset ─────────────────────────────────────────────────────
    cfg  = DATASET_CONFIGS[args.dataset].copy()   # copy so we don't mutate global
    if args.skeleton_dir:
        cfg["skeleton_dir"] = args.skeleton_dir
    if args.cache_dir:
        cfg["cache_dir"] = args.cache_dir
    csv  = args.csv or cfg["csv"]
    skel = cfg["skeleton_dir"]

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
    class_names   = [label for label in unique_labels]
    print(f"Total: {len(df)} neurons | {num_classes} classes")

    # ── Synapse positions ─────────────────────────────────────────────────────
    synapse_df = None
    if args.synapse_csv and os.path.exists(args.synapse_csv):
        synapse_df = pd.read_csv(args.synapse_csv)
        print(f"[pos] Using synapse centroids ({len(synapse_df)} neurons)")

    # ── STEP 1: Fixed 10% test set, held out permanently ─────────────────────
    dev_df, test_df = train_test_split(df, test_size=0.1,
                                       stratify=df['type'], random_state=42)
    dev_df  = dev_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    print(f"\nDev set : {len(dev_df)} neurons (90%) — used for CV + final training")
    print(f"Test set: {len(test_df)} neurons (10%) — held out, evaluated once at the end")

    # ── Per-class N audit ─────────────────────────────────────────────────────
    kf_audit = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx_f1, val_idx_f1 = next(iter(kf_audit.split(dev_df, dev_df['type'])))
    train_f1 = dev_df.iloc[train_idx_f1]['type'].value_counts()
    val_f1   = dev_df.iloc[val_idx_f1 ]['type'].value_counts()
    test_vc  = test_df['type'].value_counts()

    header = f"{'Class':<20} {'N_train(fold1)':>14} {'N_val(fold1)':>13} {'N_test':>8} {'N_total':>9}"
    sep    = "-" * 68
    rows   = []
    for cls in unique_labels:
        n_tr  = train_f1.get(cls, 0)
        n_val = val_f1.get(cls, 0)
        n_te  = test_vc.get(cls, 0)
        rows.append(f"  {cls:<18} {n_tr:>14} {n_val:>13} {n_te:>8} {n_tr+n_val+n_te:>9}")
    total_row = f"  {'TOTAL':<18} {train_f1.sum():>14} {val_f1.sum():>13} {test_vc.sum():>8} {len(df):>9}"

    print(f"\n{header}\n{sep}")
    for r in rows:
        print(r)
    print(total_row)

    audit_path = os.path.join(args.out_dir, "per_class_n_audit.txt")
    with open(audit_path, 'w') as f:
        f.write(f"Dataset : {args.dataset.upper()}\n")
        f.write(f"N_train/N_val = fold 1 of 5-fold CV (representative; all folds stratified)\n\n")
        f.write(f"{header}\n{sep}\n")
        for r in rows:
            f.write(r + "\n")
        f.write(total_row + "\n")
    print(f"\n  Per-class N audit : {audit_path}")

    models_to_run = (["shape_only", "pos_only", "shape_pos"]
                     if args.model == "all" else [args.model])

    # Summary lines collected for final output file
    summary_lines  = []
    all_report_dicts = {}   # {model_type: report_dict} — used for delta F1 plot

    for model_type in models_to_run:
        print(f"\n{'='*65}")
        print(f"  MODEL: {model_type.upper()}")
        print(f"{'='*65}")

        # ── STEP 2: 5-fold stratified CV on dev set ───────────────────────────
        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        fold_metrics = []
        best_epochs  = []

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(dev_df, dev_df['type'])):
            train_df = dev_df.iloc[train_idx].reset_index(drop=True)
            val_df   = dev_df.iloc[val_idx].reset_index(drop=True)

            print(f"\n  Fold {fold_idx+1}/5 | "
                  f"Train {len(train_df)} | Val {len(val_df)}")

            cw = class_weights_from_df(train_df, unique_labels, device)

            train_loader = make_loader(train_df, cfg, label_to_idx, synapse_df,
                                       args.batch, augment=True,  bbox_norm=args.bbox_norm)
            val_loader   = make_loader(val_df,   cfg, label_to_idx, synapse_df,
                                       args.batch, augment=False, bbox_norm=args.bbox_norm)

            best_val_f1, best_epoch, vp, vt, vprob = train_fold(
                model_type, train_loader, val_loader, cw,
                num_classes, device, args.epochs)

            metrics = compute_metrics(vt, vp, vprob, class_names)
            fold_metrics.append(metrics)
            best_epochs.append(best_epoch)

            print(f"  Fold {fold_idx+1} | Best epoch {best_epoch} | "
                  f"MacroF1 {metrics['macro_f1']:.4f} | "
                  f"Acc {metrics['acc']:.4f} | "
                  f"AUC-ROC {metrics['auc_roc']:.4f}")

            # Save per-fold val metrics
            fold_path = os.path.join(args.out_dir, f"{model_type}_fold{fold_idx+1}_val_metrics.txt")
            with open(fold_path, 'w') as f:
                f.write(f"Model: {model_type} | Fold {fold_idx+1}/5 | Best epoch: {best_epoch}\n")
                f.write("=" * 60 + "\n")
                for k, v in metrics.items():
                    if k not in ('report', 'report_dict', 'confusion_matrix'):
                        f.write(f"  {k:<20s}: {v:.4f}\n")
                f.write("\nPER-CLASS METRICS\n" + "=" * 60 + "\n")
                f.write(metrics['report'])

        # ── CV Summary ────────────────────────────────────────────────────────
        mean_best_epoch = int(round(np.mean(best_epochs)))
        print(f"\n  CV Summary — {model_type}")
        print(f"  Mean best epoch: {mean_best_epoch}  (across folds: {best_epochs})")
        cv_header = f"\n  {'Metric':<20s}  {'Mean':>8s} +/- {'Std':<8s}  [min - max]"
        print(cv_header)
        summary_lines.append(f"\n{model_type.upper()} — 5-Fold CV (on val sets)")
        for metric in ['macro_f1', 'acc', 'bal_acc', 'weighted_f1', 'auc_roc']:
            vals = [m[metric] for m in fold_metrics]
            mean, std = np.mean(vals), np.std(vals)
            line = (f"  {metric:<20s}  {mean:.4f} +/- {std:.4f}  "
                    f"[{min(vals):.4f} - {max(vals):.4f}]")
            print(line)
            summary_lines.append(line)

        save_cv_plot(fold_metrics, model_type, args.out_dir)

        # ── STEP 3: Retrain on full dev set (90%) ─────────────────────────────
        print(f"\n  Retraining {model_type} on full dev set ({len(dev_df)} neurons) "
              f"for {mean_best_epoch} epochs...")
        dev_cw     = class_weights_from_df(dev_df, unique_labels, device)
        dev_loader = make_loader(dev_df, cfg, label_to_idx, synapse_df,
                                 args.batch, augment=True,  bbox_norm=args.bbox_norm)
        final_model = retrain_on_dev(model_type, dev_loader, dev_cw,
                                     num_classes, device, mean_best_epoch)

        # ── STEP 4: Evaluate ONCE on held-out test set ─────────────────────────
        print(f"\n  Evaluating on held-out test set ({len(test_df)} neurons)...")
        test_loader = make_loader(test_df, cfg, label_to_idx, synapse_df,
                                  args.batch, augment=False, bbox_norm=args.bbox_norm)

        final_model.eval()
        preds_all, targets_all, probs_all = [], [], []
        with torch.no_grad():
            for voxels, pos, labels in tqdm(test_loader, leave=False, desc="test "):
                voxels = voxels.to(device); pos = pos.to(device)
                if model_type == "shape_only":
                    out = final_model(voxels)
                elif model_type == "pos_only":
                    out = final_model(pos)
                else:
                    out = final_model(voxels, pos)
                probs_all.extend(torch.softmax(out, 1).cpu().numpy())
                preds_all.extend(torch.argmax(out, 1).cpu().numpy())
                targets_all.extend(labels.numpy())

        test_metrics = compute_metrics(np.array(targets_all), np.array(preds_all),
                                       np.array(probs_all), class_names)
        all_report_dicts[model_type] = test_metrics['report_dict']

        # Bootstrap 95% CI on test-set metrics
        print(f"  Computing bootstrap CI (1000 resamples)...")
        boot = bootstrap_ci(np.array(targets_all), np.array(preds_all),
                            np.array(probs_all), class_names, n_boot=1000)

        print(f"\n  ── FINAL TEST RESULTS ({model_type}) ──────────────────────")
        print(f"  Accuracy          : {test_metrics['acc']:.4f}  "
              f"[{boot['acc']['ci_low']:.4f}, {boot['acc']['ci_high']:.4f}]")
        print(f"  Macro F1          : {test_metrics['macro_f1']:.4f}  "
              f"[{boot['macro_f1']['ci_low']:.4f}, {boot['macro_f1']['ci_high']:.4f}]")
        print(f"  Balanced Accuracy : {test_metrics['bal_acc']:.4f}  "
              f"[{boot['bal_acc']['ci_low']:.4f}, {boot['bal_acc']['ci_high']:.4f}]")
        print(f"  AUC-ROC (macro)   : {test_metrics['auc_roc']:.4f}  "
              f"[{boot['auc_roc']['ci_low']:.4f}, {boot['auc_roc']['ci_high']:.4f}]")
        print(f"  AUC-ROC (micro)   : {test_metrics['auc_roc_micro']:.4f}")

        # Save test metrics
        test_path = os.path.join(args.out_dir, f"{model_type}_test_metrics.txt")
        with open(test_path, 'w') as f:
            f.write(f"Model: {model_type}\n")
            f.write(f"Final model trained on: 90% dev set ({len(dev_df)} neurons)\n")
            f.write(f"Epochs trained: {mean_best_epoch} (mean best from 5-fold CV)\n")
            f.write(f"Test set: 10% held-out ({len(test_df)} neurons)\n")
            f.write("=" * 60 + "\n")
            f.write("FINAL TEST METRICS  [95% bootstrap CI, n=1000]\n" + "=" * 60 + "\n")
            f.write(f"  Accuracy          : {test_metrics['acc']:.4f}"
                    f"  [{boot['acc']['ci_low']:.4f}, {boot['acc']['ci_high']:.4f}]\n")
            f.write(f"  Balanced Accuracy : {test_metrics['bal_acc']:.4f}"
                    f"  [{boot['bal_acc']['ci_low']:.4f}, {boot['bal_acc']['ci_high']:.4f}]\n")
            f.write(f"  Macro F1          : {test_metrics['macro_f1']:.4f}"
                    f"  [{boot['macro_f1']['ci_low']:.4f}, {boot['macro_f1']['ci_high']:.4f}]\n")
            f.write(f"  Weighted F1       : {test_metrics['weighted_f1']:.4f}"
                    f"  [{boot['weighted_f1']['ci_low']:.4f}, {boot['weighted_f1']['ci_high']:.4f}]\n")
            f.write(f"  Macro Precision   : {test_metrics['macro_p']:.4f}\n")
            f.write(f"  Macro Recall      : {test_metrics['macro_r']:.4f}\n")
            f.write(f"  AUC-ROC (macro)   : {test_metrics['auc_roc']:.4f}"
                    f"  [{boot['auc_roc']['ci_low']:.4f}, {boot['auc_roc']['ci_high']:.4f}]\n")
            f.write(f"  AUC-ROC (micro)   : {test_metrics['auc_roc_micro']:.4f}\n")
            f.write("\nPER-CLASS METRICS\n" + "=" * 60 + "\n")
            f.write(test_metrics['report'])
        print(f"  Test metrics saved: {test_path}")

        # Save per-class report as JSON (used by plot_threshold_comparison.py)
        import json as _json
        rd_path = os.path.join(args.out_dir, f"{model_type}_per_class_report.json")
        with open(rd_path, 'w') as _f:
            _json.dump(test_metrics['report_dict'], _f, indent=2)
        print(f"  Per-class report  → {rd_path}")

        # Save bootstrap CIs as JSON for plotting
        boot_all = getattr(main, '_boot_all', {})
        boot_all[model_type] = boot
        main._boot_all = boot_all
        boot_path = os.path.join(args.out_dir, 'bootstrap_ci.json')
        with open(boot_path, 'w') as _f:
            _json.dump(boot_all, _f, indent=2)
        print(f"  Bootstrap CI      : {boot_path}")

        # Save final model weights + label mapping (needed for inference on new datasets)
        weights_path = os.path.join(args.out_dir, f"{model_type}_final_model.pt")
        torch.save({
            'model_state':  final_model.state_dict(),
            'label_to_idx': label_to_idx,
            'class_names':  class_names,
            'num_classes':  num_classes,
            'dataset':      args.dataset,
            'epochs':       mean_best_epoch,
            'model_type':   model_type,
        }, weights_path)
        print(f"  Model weights     : {weights_path}")

        # Per-class F1 plots
        train_counts = dev_df['type'].value_counts().to_dict()
        save_per_class_f1(test_metrics['report_dict'], class_names,
                          train_counts, args.out_dir, model_type)

        # Confusion matrix (PNG + raw .npy for analysis)
        cm_path = os.path.join(args.out_dir, f"{model_type}_confusion_matrix.png")
        save_confusion_matrix(np.array(targets_all), np.array(preds_all),
                              class_names, cm_path,
                              title=f"{model_type} — Test Set Confusion Matrix")
        print(f"  Confusion matrix  : {cm_path}")
        cm_npy = confusion_matrix(np.array(targets_all), np.array(preds_all),
                                  labels=list(range(num_classes)))
        np.save(os.path.join(args.out_dir, f"{model_type}_confusion_matrix.npy"), cm_npy)
        # Save class names once (same for all models)
        import json as _json
        cn_path = os.path.join(args.out_dir, 'class_names.json')
        if not os.path.exists(cn_path):
            with open(cn_path, 'w') as _f:
                _json.dump(class_names, _f)
            print(f"  Class names       : {cn_path}")

        # ── Shuffle-label control ─────────────────────────────────────────────
        if args.shuffle_control:
            shuf_metrics = run_shuffle_control(
                model_type, dev_df, test_df, cfg, label_to_idx, synapse_df,
                unique_labels, num_classes, device,
                mean_best_epoch, args.batch, args.out_dir)
            save_shuffle_comparison_plot(test_metrics, shuf_metrics,
                                         model_type, num_classes, args.out_dir)

        summary_lines.append(f"\n{model_type.upper()} — Final Test (retrained on 90% dev, {mean_best_epoch} epochs)")
        summary_lines.append(f"  Accuracy   : {test_metrics['acc']:.4f}")
        summary_lines.append(f"  Macro F1   : {test_metrics['macro_f1']:.4f}")
        summary_lines.append(f"  Bal Acc    : {test_metrics['bal_acc']:.4f}")
        summary_lines.append(f"  AUC-ROC    : {test_metrics['auc_roc']:.4f}")

    # ── Delta F1 plot (shape+pos vs shape_only) ───────────────────────────────
    if 'shape_only' in all_report_dicts and 'shape_pos' in all_report_dicts:
        print(f"\n{'='*65}")
        print("  DELTA F1 PLOT (shape+pos vs shape_only)")
        print(f"{'='*65}")
        save_delta_f1_plot(all_report_dicts['shape_only'],
                           all_report_dicts['shape_pos'],
                           args.out_dir)

    # ── Final summary file ────────────────────────────────────────────────────
    summary_path = os.path.join(args.out_dir, 'cv_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("5-FOLD CV + FINAL TEST SUMMARY\n")
        f.write("=" * 65 + "\n")
        f.write(f"Dataset : {args.dataset.upper()}\n")
        f.write(f"Dev set : 90% of data (CV + final training)\n")
        f.write(f"Test set: 10% of data (held out, evaluated once)\n")
        f.write("=" * 65 + "\n")
        f.write('\n'.join(summary_lines) + '\n')
    print(f"\nFull summary: {summary_path}")


if __name__ == "__main__":
    main()
