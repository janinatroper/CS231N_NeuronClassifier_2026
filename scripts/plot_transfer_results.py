"""
plot_transfer_results.py — Visualize cross-dataset inference results.

Generates:
  1. Normalized confusion matrix (true vs predicted)
  2. Per-class top-1 accuracy bar chart (sorted)

Usage:
    python scripts/plot_transfer_results.py \
        --predictions /path/to/shape_only_predictions.csv \
        --out-dir     /path/to/results_fw2np_bbox_filtered/
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


def plot_confusion_matrix(df, out_dir):
    labeled   = df[df['true_type'].notna()].copy()
    classes   = sorted(labeled['true_type'].unique())
    n         = len(classes)
    cls_to_i  = {c: i for i, c in enumerate(classes)}

    y_true = labeled['true_type'].map(cls_to_i).values
    y_pred = labeled['pred_top1'].map(cls_to_i).values

    # drop rows where pred_top1 is an unknown class (shouldn't happen, but safe)
    valid  = ~(np.isnan(y_true.astype(float)) | np.isnan(y_pred.astype(float)))
    y_true = y_true[valid].astype(int)
    y_pred = y_pred[valid].astype(int)

    cm      = confusion_matrix(y_true, y_pred, labels=list(range(n)))
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100

    fig_sz  = max(14, n * 0.45)
    fig, ax = plt.subplots(figsize=(fig_sz, fig_sz * 0.9))
    im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues', vmin=0, vmax=100)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='% of true class')

    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(classes, rotation=90, fontsize=7)
    ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('True (FlyWire)', fontsize=11)
    ax.set_title('Cross-Dataset Transfer: neuPrint → FlyWire (bbox-norm)\n'
                 'shape_only model, right lobe, 38 shared classes',
                 fontsize=11, pad=10)

    # annotate cells with raw counts
    for i in range(n):
        for j in range(n):
            if cm[i, j] > 0:
                ax.text(j, i, str(cm[i, j]),
                        ha='center', va='center', fontsize=5,
                        color='white' if cm_norm[i, j] > 50 else 'black')

    plt.tight_layout()
    path = os.path.join(out_dir, 'fw2np_bbox_confusion_matrix.png')
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


def plot_per_class_accuracy(df, out_dir):
    labeled  = df[df['true_type'].notna()].copy()
    counts   = labeled['true_type'].value_counts()
    labeled  = labeled[labeled['true_type'].isin(counts[counts >= 5].index)]

    per_class = (labeled.groupby('true_type')
                 .apply(lambda g: (g['pred_top1'] == g['true_type']).mean(),
                        include_groups=False))
    ns        = labeled['true_type'].value_counts()

    per_class = per_class.sort_values()
    classes   = per_class.index.tolist()
    accs      = per_class.values
    counts_   = np.array([ns[c] for c in classes])

    n       = len(classes)
    fig_h   = max(8, n * 0.28)
    fig, ax = plt.subplots(figsize=(11, fig_h))

    # colour bars by accuracy
    colors = ['#d73027' if a < 0.5 else '#f46d43' if a < 0.7
              else '#74add1' if a < 0.9 else '#313695'
              for a in accs]

    bars = ax.barh(range(n), accs, color=colors, alpha=0.85, height=0.75)

    # count labels on bars
    for i, (a, c) in enumerate(zip(accs, counts_)):
        ax.text(a + 0.005, i, f'{a:.2f}  (n={c})',
                va='center', fontsize=7, color='#222222')

    mean_acc = np.mean(accs)
    ax.axvline(mean_acc, color='black', linestyle='--', linewidth=1.2,
               label=f'Mean top-1 = {mean_acc:.3f}')

    ax.set_yticks(range(n))
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel('Top-1 Accuracy', fontsize=11)
    ax.set_xlim(0, 1.15)
    ax.set_title('Per-Class Transfer Accuracy: neuPrint → FlyWire (bbox-norm)\n'
                 'shape_only model, right lobe, 38 shared classes',
                 fontsize=11, pad=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2, axis='x')

    plt.tight_layout()
    path = os.path.join(out_dir, 'fw2np_bbox_per_class_accuracy.png')
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--predictions', required=True,
                   help='shape_only_predictions.csv from inference.py')
    p.add_argument('--out-dir',     required=True,
                   help='Directory to save figures')
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.predictions)
    print(f"Loaded {len(df)} predictions")

    labeled = df[df['true_type'].notna()]
    correct = (labeled['pred_top1'] == labeled['true_type']).sum()
    print(f"Overall top-1 accuracy: {correct/len(labeled):.3f}  "
          f"({correct}/{len(labeled)})")

    plot_confusion_matrix(df, args.out_dir)
    plot_per_class_accuracy(df, args.out_dir)
    print("\nDone.")


if __name__ == '__main__':
    main()
