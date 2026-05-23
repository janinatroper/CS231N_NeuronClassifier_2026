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


def make_loader(split_df, cfg, label_to_idx, synapse_df, batch_size, augment):
    ds = OpticLobeDataset(
        split_df,
        skeleton_dir=cfg["skeleton_dir"],
        cache_dir=cfg["cache_dir"],
        flip_midline=cfg["flip_midline"],
        pos_dataset=cfg["pos_dataset"],
        augment=augment,
        global_span=cfg["global_span"],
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
        auc = roc_auc_score(targets_bin, probs, average='macro', multi_class='ovr')
    except ValueError:
        auc = float('nan')
    return {
        'acc':          accuracy_score(targets, preds),
        'bal_acc':      balanced_accuracy_score(targets, preds),
        'macro_f1':     f1_score(targets, preds, average='macro',    zero_division=0),
        'weighted_f1':  f1_score(targets, preds, average='weighted', zero_division=0),
        'macro_p':      precision_score(targets, preds, average='macro', zero_division=0),
        'macro_r':      recall_score(targets,    preds, average='macro', zero_division=0),
        'auc_roc':      auc,
        'report':       classification_report(targets, preds,
                                              labels=list(range(n_classes)),
                                              target_names=class_names,
                                              zero_division=0, digits=4),
        'confusion_matrix': confusion_matrix(targets, preds).tolist(),
    }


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
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Dataset: {args.dataset.upper()} | Epochs: {args.epochs}")

    # ── Load full dataset ─────────────────────────────────────────────────────
    cfg   = DATASET_CONFIGS[args.dataset]
    csv   = args.csv or cfg["csv"]
    skel  = cfg["skeleton_dir"]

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

    models_to_run = (["shape_only", "pos_only", "shape_pos"]
                     if args.model == "all" else [args.model])

    # Summary lines collected for final output file
    summary_lines = []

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
                                       args.batch, augment=True)
            val_loader   = make_loader(val_df,   cfg, label_to_idx, synapse_df,
                                       args.batch, augment=False)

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
                    if k not in ('report', 'confusion_matrix'):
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
                                 args.batch, augment=True)
        final_model = retrain_on_dev(model_type, dev_loader, dev_cw,
                                     num_classes, device, mean_best_epoch)

        # ── STEP 4: Evaluate ONCE on held-out test set ─────────────────────────
        print(f"\n  Evaluating on held-out test set ({len(test_df)} neurons)...")
        test_loader = make_loader(test_df, cfg, label_to_idx, synapse_df,
                                  args.batch, augment=False)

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

        print(f"\n  ── FINAL TEST RESULTS ({model_type}) ──────────────────────")
        print(f"  Accuracy          : {test_metrics['acc']:.4f}")
        print(f"  Macro F1          : {test_metrics['macro_f1']:.4f}")
        print(f"  Balanced Accuracy : {test_metrics['bal_acc']:.4f}")
        print(f"  AUC-ROC           : {test_metrics['auc_roc']:.4f}")

        # Save test metrics
        test_path = os.path.join(args.out_dir, f"{model_type}_test_metrics.txt")
        with open(test_path, 'w') as f:
            f.write(f"Model: {model_type}\n")
            f.write(f"Final model trained on: 90% dev set ({len(dev_df)} neurons)\n")
            f.write(f"Epochs trained: {mean_best_epoch} (mean best from 5-fold CV)\n")
            f.write(f"Test set: 10% held-out ({len(test_df)} neurons)\n")
            f.write("=" * 60 + "\n")
            f.write("FINAL TEST METRICS\n" + "=" * 60 + "\n")
            f.write(f"  Accuracy          : {test_metrics['acc']:.4f}\n")
            f.write(f"  Balanced Accuracy : {test_metrics['bal_acc']:.4f}\n")
            f.write(f"  Macro F1          : {test_metrics['macro_f1']:.4f}\n")
            f.write(f"  Weighted F1       : {test_metrics['weighted_f1']:.4f}\n")
            f.write(f"  Macro Precision   : {test_metrics['macro_p']:.4f}\n")
            f.write(f"  Macro Recall      : {test_metrics['macro_r']:.4f}\n")
            f.write(f"  AUC-ROC           : {test_metrics['auc_roc']:.4f}\n")
            f.write("\nPER-CLASS METRICS\n" + "=" * 60 + "\n")
            f.write(test_metrics['report'])
        print(f"  Test metrics saved: {test_path}")

        # Confusion matrix
        cm_path = os.path.join(args.out_dir, f"{model_type}_confusion_matrix.png")
        save_confusion_matrix(np.array(targets_all), np.array(preds_all),
                              class_names, cm_path,
                              title=f"{model_type} — Test Set Confusion Matrix")
        print(f"  Confusion matrix  : {cm_path}")

        summary_lines.append(f"\n{model_type.upper()} — Final Test (retrained on 90% dev, {mean_best_epoch} epochs)")
        summary_lines.append(f"  Accuracy   : {test_metrics['acc']:.4f}")
        summary_lines.append(f"  Macro F1   : {test_metrics['macro_f1']:.4f}")
        summary_lines.append(f"  Bal Acc    : {test_metrics['bal_acc']:.4f}")
        summary_lines.append(f"  AUC-ROC    : {test_metrics['auc_roc']:.4f}")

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
