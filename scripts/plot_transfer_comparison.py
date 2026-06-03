"""
plot_transfer_comparison.py — Compare shape_only vs shape_pos cross-dataset transfer.

Generates:
  1. Two confusion matrices side by side
  2. Per-class accuracy comparison bar chart (sorted by shape_only accuracy)
  3. Summary printed to console

Usage:
    python scripts/plot_transfer_comparison.py \
        --shape-only  /path/to/shape_only_predictions.csv \
        --shape-pos   /path/to/shape_pos_predictions.csv \
        --out-dir     /path/to/output/
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


# ── helpers ───────────────────────────────────────────────────────────────────

def top1_accuracy(df):
    labeled = df[df['true_type'].notna()]
    return (labeled['pred_top1'] == labeled['true_type']).mean()


def per_class_acc(df, min_n=5):
    labeled = df[df['true_type'].notna()].copy()
    counts  = labeled['true_type'].value_counts()
    labeled = labeled[labeled['true_type'].isin(counts[counts >= min_n].index)]
    return (labeled.groupby('true_type')
            .apply(lambda g: (g['pred_top1'] == g.name).mean(),
                   include_groups=False))


def draw_confusion_matrix(ax, df, title):
    labeled  = df[df['true_type'].notna()].copy()
    classes  = sorted(labeled['true_type'].unique())
    n        = len(classes)
    cls_to_i = {c: i for i, c in enumerate(classes)}

    y_true = labeled['true_type'].map(cls_to_i).values.astype(int)
    y_pred = labeled['pred_top1'].map(lambda x: cls_to_i.get(x, -1)).values

    # keep only rows where prediction is a known class
    valid  = y_pred >= 0
    y_true = y_true[valid]
    y_pred = y_pred[valid]

    cm      = confusion_matrix(y_true, y_pred, labels=list(range(n)))
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100

    im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues', vmin=0, vmax=100)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(classes, rotation=90, fontsize=6)
    ax.set_yticklabels(classes, fontsize=6)
    ax.set_xlabel('Predicted', fontsize=9)
    ax.set_ylabel('True (FlyWire)', fontsize=9)
    ax.set_title(title, fontsize=10, pad=6)
    return im


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--shape-only', required=True,
                   help='shape_only_predictions.csv')
    p.add_argument('--shape-pos',  required=True,
                   help='shape_pos_predictions.csv')
    p.add_argument('--out-dir',    required=True)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    so = pd.read_csv(args.shape_only)
    sp = pd.read_csv(args.shape_pos)

    acc_so = top1_accuracy(so)
    acc_sp = top1_accuracy(sp)
    print(f"shape_only  top-1: {acc_so:.3f}  ({int(acc_so*len(so[so['true_type'].notna()]))} / {len(so[so['true_type'].notna()])})")
    print(f"shape_pos   top-1: {acc_sp:.3f}  ({int(acc_sp*len(sp[sp['true_type'].notna()]))} / {len(sp[sp['true_type'].notna()])})")

    # ── Figure 1: side-by-side confusion matrices ─────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(22, 10))
    im1 = draw_confusion_matrix(
        axes[0], so,
        f'shape only  (top-1 = {acc_so:.1%})\nneuPrint → FlyWire, bbox-norm')
    im2 = draw_confusion_matrix(
        axes[1], sp,
        f'shape + position  (top-1 = {acc_sp:.1%})\nneuPrint → FlyWire, bbox-norm')
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04,
                 label='% of true class')
    plt.suptitle('Cross-Dataset Transfer: neuPrint-trained model evaluated on FlyWire\n'
                 '38 shared cell types, right lobe only',
                 fontsize=12, fontweight='bold', y=1.01)
    plt.tight_layout()
    cm_path = os.path.join(args.out_dir, 'transfer_confusion_comparison.png')
    plt.savefig(cm_path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"Saved: {cm_path}")

    # ── Figure 2: per-class accuracy comparison ───────────────────────────────
    pca_so = per_class_acc(so)
    pca_sp = per_class_acc(sp)

    common   = sorted(set(pca_so.index) & set(pca_sp.index),
                      key=lambda c: pca_so[c])   # sort by shape_only accuracy
    acc_so_v = np.array([pca_so[c] for c in common])
    acc_sp_v = np.array([pca_sp[c] for c in common])
    n        = len(common)

    fig_h = max(8, n * 0.3)
    fig, ax = plt.subplots(figsize=(11, fig_h))

    y   = np.arange(n)
    h   = 0.35
    b1  = ax.barh(y + h/2, acc_so_v, h, label=f'shape only ({acc_so:.1%})',
                  color='steelblue', alpha=0.85)
    b2  = ax.barh(y - h/2, acc_sp_v, h, label=f'shape + position ({acc_sp:.1%})',
                  color='tomato',    alpha=0.85)

    ax.axvline(acc_so, color='steelblue', linestyle='--', linewidth=1, alpha=0.6)
    ax.axvline(acc_sp, color='tomato',    linestyle='--', linewidth=1, alpha=0.6)

    ax.set_yticks(y)
    ax.set_yticklabels(common, fontsize=8)
    ax.set_xlabel('Top-1 Accuracy', fontsize=11)
    ax.set_xlim(0, 1.05)
    ax.set_title('Per-Class Transfer Accuracy: neuPrint → FlyWire (bbox-norm)\n'
                 '38 shared cell types, right lobe only',
                 fontsize=11, pad=10)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.2, axis='x')

    plt.tight_layout()
    bar_path = os.path.join(args.out_dir, 'transfer_perclass_comparison.png')
    plt.savefig(bar_path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"Saved: {bar_path}")


if __name__ == '__main__':
    main()
