"""
plot_training_curves.py — Plot training curves from a SLURM log file.

Reads the log produced by train_optic_lobe_cv.py and produces:
  1. One figure per model: all 5 folds overlaid
  2. One combined figure: mean ± std across folds for all models

Usage:
    python scripts/plot_training_curves.py logs/bbox_train_27287022.log
    python scripts/plot_training_curves.py logs/bbox_train_27287022.log --out-dir figures/
"""

import re
import os
import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# regex patterns to parse the log
MODEL_RE = re.compile(r"MODEL:\s+(\S+)")
FOLD_RE  = re.compile(r"Fold\s+(\d+)/(\d+)\s*\|")
EPOCH_RE = re.compile(
    r"Ep\s+(\d+)\s*\|.*?Tr Loss\s+([\d.]+).*?F1\s+([\d.]+)"
    r".*?Val Loss\s+([\d.]+).*?F1\s+([\d.]+).*?Bal\s+([\d.]+)"
)

# colors and labels for each model type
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


# parse the log file into a nested dict: model → list of folds → list of epoch dicts
def parse_log(path):
    experiments  = {}
    current_model = None
    current_fold  = None

    with open(path) as f:
        for line in f:
            m = MODEL_RE.search(line)
            if m:
                current_model = m.group(1).lower()
                experiments.setdefault(current_model, [])
                current_fold = None
                continue

            m = FOLD_RE.search(line)
            if m and current_model is not None:
                current_fold = int(m.group(1))
                while len(experiments[current_model]) < current_fold:
                    experiments[current_model].append([])
                continue

            m = EPOCH_RE.search(line)
            if m and current_model is not None and current_fold is not None:
                experiments[current_model][current_fold - 1].append({
                    'epoch':    int(m.group(1)),
                    'val_loss': float(m.group(4)),
                    'val_f1':   float(m.group(5)),
                    'val_bal':  float(m.group(6)),
                })

    return experiments


# plot all folds overlaid for a single model
def plot_one_model(model_name, folds, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f'{MODEL_LABELS.get(model_name, model_name)} — All Folds Overlaid',
                 fontsize=13, fontweight='bold')

    colors = plt.cm.tab10(np.linspace(0, 0.9, len(folds)))

    for i, history in enumerate(folds):
        if not history:
            continue
        epochs   = [e['epoch']    for e in history]
        val_loss = [e['val_loss'] for e in history]
        val_f1   = [e['val_f1']  for e in history]
        val_bal  = [e['val_bal'] for e in history]
        label    = f'Fold {i+1}'
        c        = colors[i]

        axes[0].plot(epochs, val_loss, label=label, color=c, marker='o', markersize=3)
        axes[1].plot(epochs, val_f1,   label=label, color=c, marker='o', markersize=3)
        axes[2].plot(epochs, val_bal,  label=label, color=c, marker='o', markersize=3)

    for ax, title, ylabel in zip(axes,
                                  ['Val Loss', 'Val Macro F1', 'Val Balanced Accuracy'],
                                  ['Loss', 'Macro F1', 'Balanced Acc']):
        ax.set_title(f'{title} — All Folds')
        ax.set_ylabel(ylabel)
        ax.set_xlabel('Epoch')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    axes[1].set_ylim(0, 1)
    axes[2].set_ylim(0, 1)

    plt.tight_layout()
    path = os.path.join(out_dir, f'{model_name}_overlaid_curves.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


# plot mean ± std across folds for all models on one figure
def plot_all_models(experiments, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('All Models Compared — Mean ± Std Across Folds',
                 fontsize=13, fontweight='bold')

    for model_name, folds in experiments.items():
        folds = [f for f in folds if f]
        if not folds:
            continue

        n_epochs = min(len(f) for f in folds)
        epochs   = [e['epoch'] for e in folds[0][:n_epochs]]
        color    = MODEL_COLORS.get(model_name, 'gray')
        label    = MODEL_LABELS.get(model_name, model_name)

        for ax, key in zip(axes, ['val_loss', 'val_f1', 'val_bal']):
            arr  = np.array([[e[key] for e in fold[:n_epochs]] for fold in folds])
            mean = arr.mean(axis=0)
            std  = arr.std(axis=0)
            ax.plot(epochs, mean, color=color, label=label, linewidth=2)
            ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.15)

    for ax, title, ylabel in zip(axes,
                                  ['Val Loss', 'Val Macro F1', 'Val Balanced Accuracy'],
                                  ['Loss', 'Macro F1', 'Balanced Acc']):
        ax.set_title(f'{title} — All Models')
        ax.set_ylabel(ylabel)
        ax.set_xlabel('Epoch')
        ax.legend()
        ax.grid(True, alpha=0.3)

    axes[1].set_ylim(0, 1)
    axes[2].set_ylim(0, 1)

    plt.tight_layout()
    path = os.path.join(out_dir, 'all_CNN_models_comparison.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('log', help='Path to SLURM log file from train_optic_lobe_cv.py')
    p.add_argument('--out-dir', default=None,
                   help='Output directory (default: same folder as log)')
    args = p.parse_args()

    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.log))
    os.makedirs(out_dir, exist_ok=True)

    print(f"Parsing: {args.log}")
    experiments = parse_log(args.log)
    print(f"Found models: {list(experiments.keys())}")

    for model_name, folds in experiments.items():
        plot_one_model(model_name, folds, out_dir)

    plot_all_models(experiments, out_dir)


if __name__ == '__main__':
    main()
