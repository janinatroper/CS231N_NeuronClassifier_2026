"""
plot_per_class_analysis.py — Per-class F1 and delta F1 plots.

Reads the *_test_metrics.txt files saved by train_optic_lobe_cv.py and produces:
  1. shape_only_per_class_f1.png   — per-class F1 for shape_only (sorted)
  2. delta_f1.png                  — F1 improvement per class: shape+pos minus shape_only
  3. per_class_f1_all_models.png   — all three models overlaid (sorted by shape_only F1)

Usage:
    python scripts/plot_per_class_analysis.py --results-dir /path/to/results/
"""

import re
import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

MODEL_COLORS = {
    'shape_only': 'steelblue',
    'pos_only':   'tomato',
    'shape_pos':  'mediumseagreen',
}
MODEL_LABELS = {
    'shape_only': 'Shape Only',
    'pos_only':   'Position Only',
    'shape_pos':  'Shape + Position',
}
SKIP_ROWS = {'micro avg', 'macro avg', 'weighted avg', 'accuracy'}


# parse per-class F1 from a *_test_metrics.txt file
def parse_per_class_f1(path):
    per_class = {}
    in_report = False

    with open(path) as f:
        for line in f:
            if 'PER-CLASS METRICS' in line:
                in_report = True
                continue
            if not in_report:
                continue
            if re.match(r'\s*(precision|=+|-+)\s', line):
                continue
            m = re.match(r'\s*(\S+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)', line)
            if m:
                cls, prec, rec, f1, sup = m.groups()
                if cls not in SKIP_ROWS:
                    per_class[cls] = float(f1)

    return per_class


# load all available model results from a results directory
def load_all(results_dir):
    models = {}
    for mk in ['shape_only', 'pos_only', 'shape_pos']:
        path = os.path.join(results_dir, f'{mk}_test_metrics.txt')
        if os.path.exists(path):
            models[mk] = parse_per_class_f1(path)
            print(f"Loaded {mk}: {len(models[mk])} classes")
        else:
            print(f"[skip] not found: {path}")
    return models


# plot per-class F1 for a single model, sorted ascending
def plot_single_model(per_class, model_key, out_dir):
    classes = sorted(per_class, key=lambda c: per_class[c])
    f1s     = [per_class[c] for c in classes]
    n       = len(classes)
    mean_f1 = np.mean(f1s)

    fig, ax = plt.subplots(figsize=(11, max(8, n * 0.28)))

    colors = ['#d73027' if f < 0.7 else '#f46d43' if f < 0.85
              else '#74add1' if f < 0.95 else '#313695' for f in f1s]

    ax.barh(range(n), f1s, color=colors, alpha=0.85, height=0.75)

    for i, (f, c) in enumerate(zip(f1s, classes)):
        ax.text(f + 0.005, i, f'{f:.3f}', va='center', fontsize=7)

    ax.axvline(mean_f1, color='black', linestyle='--', linewidth=1.2,
               label=f'Mean F1 = {mean_f1:.3f}')
    ax.set_yticks(range(n))
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel('F1 Score', fontsize=11)
    ax.set_xlim(0, 1.12)
    ax.set_title(f'{MODEL_LABELS[model_key]} — Per-Class F1 (Test Set, sorted)',
                 fontsize=11, pad=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2, axis='x')

    plt.tight_layout()
    path = os.path.join(out_dir, f'{model_key}_per_class_f1.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


# delta F1 plot: shape+pos minus shape_only per class
def plot_delta_f1(models, out_dir):
    if 'shape_only' not in models or 'shape_pos' not in models:
        print("[skip] delta F1 requires both shape_only and shape_pos")
        return

    f1_shape = models['shape_only']
    f1_pos   = models['shape_pos']
    common   = sorted(set(f1_shape) & set(f1_pos), key=lambda c: f1_pos[c] - f1_shape[c])

    deltas = [f1_pos[c] - f1_shape[c] for c in common]
    n      = len(common)

    fig, ax = plt.subplots(figsize=(10, max(8, n * 0.32)))

    colors = ['#d73027' if d < 0 else '#4393c3' if d < 0.05
              else '#2166ac' for d in deltas]

    bars = ax.barh(range(n), deltas, color=colors, edgecolor='white',
                   linewidth=0.4, height=0.75)

    for i, (bar, val) in enumerate(zip(bars, deltas)):
        x_pos = val + (0.002 if val >= 0 else -0.002)
        ha    = 'left' if val >= 0 else 'right'
        ax.text(x_pos, i, f'{val:+.3f}', va='center', ha=ha, fontsize=7.5)

    ax.set_yticks(range(n))
    ax.set_yticklabels(common, fontsize=9)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Delta F1  (shape+position - shape only)', fontsize=12)
    ax.set_title('Per-class F1 improvement from adding synapse position\n'
                 'shape+pos vs shape only  |  neuPrint optic lobe',
                 fontsize=12, fontweight='bold', pad=12)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.set_xlim(min(deltas) - 0.08, max(deltas) + 0.08)

    n_pos  = sum(1 for d in deltas if d > 0)
    n_neg  = sum(1 for d in deltas if d < 0)
    ax.text(0.01, 0.99,
            f'{n_pos}/{n} types improved  |  {n_neg}/{n} hurt  |  mean delta {np.mean(deltas):+.3f}',
            transform=ax.transAxes, va='top', ha='left', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    pos_patch = mpatches.Patch(color='#2166ac', label='position helps (large)')
    sml_patch = mpatches.Patch(color='#4393c3', label='position helps (small)')
    neg_patch = mpatches.Patch(color='#d73027', label='position hurts')
    ax.legend(handles=[pos_patch, sml_patch, neg_patch], loc='lower right', fontsize=9)

    plt.tight_layout()
    path = os.path.join(out_dir, 'delta_f1.png')
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


# all three models overlaid, sorted by shape_only F1
def plot_all_models(models, out_dir):
    if 'shape_only' not in models:
        print("[skip] per-class all-models plot requires shape_only")
        return

    # sort classes by shape_only F1
    classes = sorted(models['shape_only'], key=lambda c: models['shape_only'][c])
    n       = len(classes)
    n_mods  = len(models)
    bar_h   = 0.8 / n_mods

    fig, ax = plt.subplots(figsize=(14, max(8, n * 0.32)))

    for i, (mk, per_class) in enumerate(models.items()):
        f1s    = [per_class.get(c, 0) for c in classes]
        offset = (i - n_mods / 2 + 0.5) * bar_h
        ax.barh(np.arange(n) + offset, f1s, height=bar_h,
                color=MODEL_COLORS[mk], label=MODEL_LABELS[mk], alpha=0.85)

    ax.set_yticks(range(n))
    ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel('F1 Score', fontsize=11)
    ax.set_xlim(0, 1.05)
    ax.set_title('Per-Class F1 — All Models (sorted by Shape Only F1)', fontsize=11)
    ax.axvline(0.8, color='gray', linestyle='--', alpha=0.4, linewidth=0.8)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.2, axis='x')

    plt.tight_layout()
    path = os.path.join(out_dir, 'per_class_f1_all_models.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results-dir', required=True,
                   help='Directory containing *_test_metrics.txt files from training')
    p.add_argument('--out-dir', default=None,
                   help='Output directory for figures (default: same as results-dir)')
    args = p.parse_args()

    out_dir = args.out_dir or args.results_dir
    os.makedirs(out_dir, exist_ok=True)

    models = load_all(args.results_dir)
    if not models:
        print("No results files found. Check --results-dir.")
        return

    # per-class F1 for each available model
    for mk, per_class in models.items():
        plot_single_model(per_class, mk, out_dir)

    # delta F1 (shape+pos minus shape_only)
    plot_delta_f1(models, out_dir)

    # all models overlaid
    plot_all_models(models, out_dir)


if __name__ == '__main__':
    main()
