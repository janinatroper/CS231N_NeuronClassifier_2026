"""
Parse a train_optic_lobe_cv.py log file and plot all-folds-overlaid curves
(Val Loss, Val Macro F1, Val Balanced Accuracy) by epoch, one figure per model.

Usage:
    python plot_cv_from_log.py <path/to/np_syn_cv_JOBID.log> [--out-dir <dir>]
"""
import re
import sys
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# ── Parse ──────────────────────────────────────────────────────────────────────

MODEL_RE = re.compile(r"MODEL:\s+(\S+)")
FOLD_RE  = re.compile(r"Fold\s+(\d+)/(\d+)\s*\|")
EPOCH_RE = re.compile(
    r"Ep\s+(\d+)\s*\|.*?Tr Loss\s+([\d.]+).*?F1\s+([\d.]+)"
    r".*?Val Loss\s+([\d.]+).*?F1\s+([\d.]+).*?Bal\s+([\d.]+)"
)

def parse_log(path):
    experiments = {}   # model -> list of folds -> list of epoch dicts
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
                    'tr_loss':  float(m.group(2)),
                    'tr_f1':    float(m.group(3)),
                    'val_loss': float(m.group(4)),
                    'val_f1':   float(m.group(5)),
                    'val_bal':  float(m.group(6)),
                })

    return experiments

# ── Plot ───────────────────────────────────────────────────────────────────────

def plot_model(model_name, folds, out_dir):
    k = len(folds)
    colors = cm.tab10(np.linspace(0, 0.9, k))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f'{model_name.upper()} — All Folds Overlaid', fontsize=13, fontweight='bold')

    for i, history in enumerate(folds):
        if not history:
            continue
        epochs   = [e['epoch']    for e in history]
        val_loss = [e['val_loss'] for e in history]
        val_f1   = [e['val_f1']  for e in history]
        val_bal  = [e['val_bal'] for e in history]
        label = f'Fold {i+1}'
        c = colors[i]

        axes[0].plot(epochs, val_loss, label=label, color=c, marker='o', markersize=3)
        axes[1].plot(epochs, val_f1,   label=label, color=c, marker='o', markersize=3)
        axes[2].plot(epochs, val_bal,  label=label, color=c, marker='o', markersize=3)

    axes[0].set_title('Val Loss — All Folds')
    axes[0].set_ylabel('Loss');  axes[0].set_xlabel('Epoch')
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].set_title('Val Macro F1 — All Folds')
    axes[1].set_ylabel('Macro F1'); axes[1].set_xlabel('Epoch')
    axes[1].set_ylim(0, 1); axes[1].legend(); axes[1].grid(True, alpha=0.3)

    axes[2].set_title('Val Balanced Accuracy — All Folds')
    axes[2].set_ylabel('Balanced Acc'); axes[2].set_xlabel('Epoch')
    axes[2].set_ylim(0, 1); axes[2].legend(); axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(out_dir, f'{model_name}_overlaid_curves.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")

# ── Model comparison plot (mean ± std across folds) ───────────────────────────

MODEL_COLORS = {'shape_only': 'steelblue', 'pos_only': 'tomato', 'shape_pos': 'mediumseagreen'}
MODEL_LABELS = {'shape_only': 'Shape Only', 'pos_only': 'Position Only', 'shape_pos': 'Shape + Position'}

def plot_comparison(experiments, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('All Models Compared — Mean ± Std Across Folds', fontsize=13, fontweight='bold')

    axes[0].set_title('Val Loss — All Models');           axes[0].set_ylabel('Loss');         axes[0].set_xlabel('Epoch')
    axes[1].set_title('Val Macro F1 — All Models');       axes[1].set_ylabel('Macro F1');     axes[1].set_xlabel('Epoch'); axes[1].set_ylim(0, 1)
    axes[2].set_title('Val Balanced Accuracy — All Models'); axes[2].set_ylabel('Balanced Acc'); axes[2].set_xlabel('Epoch'); axes[2].set_ylim(0, 1)

    for model_name, folds in experiments.items():
        folds = [f for f in folds if f]
        if not folds:
            continue
        n_epochs = min(len(f) for f in folds)
        epochs   = [e['epoch']    for e in folds[0][:n_epochs]]

        def stack(key):
            return np.array([[e[key] for e in fold[:n_epochs]] for fold in folds])

        for ax, key in zip(axes, ['val_loss', 'val_f1', 'val_bal']):
            arr  = stack(key)
            mean = arr.mean(axis=0)
            std  = arr.std(axis=0)
            c    = MODEL_COLORS.get(model_name, 'gray')
            lbl  = MODEL_LABELS.get(model_name, model_name)
            ax.plot(epochs, mean, color=c, label=lbl, linewidth=2)
            ax.fill_between(epochs, mean - std, mean + std, color=c, alpha=0.15)

    for ax in axes:
        ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(out_dir, 'all_models_comparison.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument('log', help='Path to the SLURM log file')
    p.add_argument('--out-dir', default=None,
                   help='Output directory (default: same folder as log)')
    args = p.parse_args()

    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.log))
    os.makedirs(out_dir, exist_ok=True)

    experiments = parse_log(args.log)
    if not experiments:
        print("No epoch data found in log. Check that the log contains lines like:")
        print("  Ep 01 | Tr Loss ... | Val Loss ... F1 ... Bal ...")
        sys.exit(1)

    for model_name, folds in experiments.items():
        print(f"Plotting {model_name} ({len(folds)} folds)...")
        plot_model(model_name, folds, out_dir)

    if len(experiments) > 1:
        print("Plotting model comparison...")
        plot_comparison(experiments, out_dir)

    print("Done.")

if __name__ == '__main__':
    main()
