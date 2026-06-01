"""
plot_inference.py

Visualizes results from inference.py output folder.

Generates:
    1. per_class_accuracy.png   — top-1 accuracy per cell type, shape_only vs shape_pos
    2. confusion_matrix.png     — confusion matrix for each model
    3. confidence_dist.png      — confidence score distributions
    4. model_agreement.png      — where the two models agree/disagree

Usage:
    python analysis/plot_inference.py --results-dir /path/to/inference_neuprint_model_YYYYMMDD
    python analysis/plot_inference.py --results-dir ~/Desktop/inference_neuprint_model_20260526
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.metrics import confusion_matrix


# ── helpers ───────────────────────────────────────────────────────────────────

def load_preds(results_dir, model_type):
    """Load predictions CSV for a model type. Returns DataFrame or None."""
    path = os.path.join(results_dir, f'{model_type}_predictions.csv')
    if not os.path.exists(path):
        print(f"  [warn] not found: {path}")
        return None
    df = pd.read_csv(path)
    # keep only rows with a known true type
    df = df[df['true_type'].notna() & (df['true_type'] != '')].copy()
    return df


def per_class_acc(df):
    """Returns DataFrame with columns [type, n, top1_acc]."""
    rows = []
    for cell_type, grp in df.groupby('true_type'):
        n      = len(grp)
        top1   = (grp['pred_top1'] == grp['true_type']).sum()
        rows.append({'type': cell_type, 'n': n, 'top1_acc': top1 / n})
    return pd.DataFrame(rows).set_index('type')


# ── plot 1: per-class accuracy ────────────────────────────────────────────────

def plot_per_class(dfs, out_path, min_n=5):
    """Bar chart of per-class top-1 accuracy, sorted by shape_only acc."""
    # build combined table
    tables = {}
    for model_type, df in dfs.items():
        tables[model_type] = per_class_acc(df)

    # use shape_only order if available, else first model
    ref_key  = 'shape_only' if 'shape_only' in tables else list(tables.keys())[0]
    ref      = tables[ref_key]

    # filter to classes with enough samples
    keep = ref[ref['n'] >= min_n].index
    ref  = ref.loc[keep].sort_values('top1_acc')
    types = ref.index.tolist()

    n_types  = len(types)
    n_models = len(tables)
    bar_w    = 0.35
    x        = np.arange(n_types)

    fig, ax = plt.subplots(figsize=(max(12, n_types * 0.4), 7))

    colors = ['#4C72B0', '#DD8452']
    for i, (model_type, table) in enumerate(tables.items()):
        accs = [table.loc[t, 'top1_acc'] if t in table.index else 0.0 for t in types]
        offset = (i - (n_models - 1) / 2) * bar_w
        ax.bar(x + offset, accs, bar_w, label=model_type, color=colors[i % len(colors)],
               alpha=0.85, edgecolor='white', linewidth=0.5)

    ax.axhline(0.5, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(types, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Top-1 Accuracy')
    ax.set_ylim(0, 1.05)
    ax.set_title(f'Per-class Top-1 Accuracy (neuPrint model → FlyWire, n≥{min_n})')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # annotate sample sizes
    for j, t in enumerate(types):
        n = ref.loc[t, 'n']
        ax.text(x[j], -0.07, str(n), ha='center', va='top',
                fontsize=6, color='gray', transform=ax.get_xaxis_transform())

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


# ── plot 2: confusion matrix ──────────────────────────────────────────────────

def plot_confusion(df, model_type, out_path):
    """Normalized confusion matrix."""
    classes = sorted(df['true_type'].unique())
    cm = confusion_matrix(df['true_type'], df['pred_top1'], labels=classes, normalize='true')

    fig, ax = plt.subplots(figsize=(max(10, len(classes) * 0.4),
                                    max(10, len(classes) * 0.4)))
    im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=90, fontsize=6)
    ax.set_yticklabels(classes, fontsize=6)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'Confusion Matrix — {model_type} (row-normalized)')

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


# ── plot 3: confidence distribution ──────────────────────────────────────────

def plot_confidence(dfs, out_path):
    """Histogram of top-1 confidence, split by correct/incorrect."""
    n_models = len(dfs)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5), sharey=True)
    if n_models == 1:
        axes = [axes]

    for ax, (model_type, df) in zip(axes, dfs.items()):
        correct   = df[df['pred_top1'] == df['true_type']]['conf_top1']
        incorrect = df[df['pred_top1'] != df['true_type']]['conf_top1']

        bins = np.linspace(0, 1, 25)
        ax.hist(correct,   bins=bins, alpha=0.7, label='Correct',   color='#4C72B0', density=True)
        ax.hist(incorrect, bins=bins, alpha=0.7, label='Incorrect', color='#DD8452', density=True)
        ax.set_title(f'{model_type}')
        ax.set_xlabel('Top-1 Confidence')
        ax.set_ylabel('Density')
        ax.legend()
        ax.grid(alpha=0.3)

        med_c = correct.median()   if len(correct)   > 0 else 0
        med_i = incorrect.median() if len(incorrect) > 0 else 0
        ax.axvline(med_c, color='#4C72B0', linestyle='--', linewidth=1.5, alpha=0.8)
        ax.axvline(med_i, color='#DD8452', linestyle='--', linewidth=1.5, alpha=0.8)

    fig.suptitle('Top-1 Confidence Distribution (neuPrint → FlyWire)', fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


# ── plot 4: model agreement ───────────────────────────────────────────────────

def plot_agreement(combined_path, out_path):
    """Per-class agreement rate between shape_only and shape_pos."""
    if not os.path.exists(combined_path):
        print(f"  [warn] combined_predictions.csv not found — skipping agreement plot")
        return

    df = pd.read_csv(combined_path)
    df = df[df['true_type'].notna()].copy()

    # per class: agreement rate + accuracy of each model
    rows = []
    for cell_type, grp in df.groupby('true_type'):
        n         = len(grp)
        agree     = grp['models_agree'].mean()
        so_acc    = (grp['shape_only_pred'] == grp['true_type']).mean()
        sp_acc    = (grp['shape_pos_pred']  == grp['true_type']).mean()
        rows.append({'type': cell_type, 'n': n,
                     'agreement': agree, 'shape_only_acc': so_acc, 'shape_pos_acc': sp_acc})

    tbl = pd.DataFrame(rows).sort_values('agreement')
    types = tbl['type'].tolist()
    x = np.arange(len(types))

    fig, ax = plt.subplots(figsize=(max(12, len(types) * 0.4), 6))

    ax.bar(x, tbl['agreement'], color='#8172B2', alpha=0.8, label='Agreement rate')
    ax.plot(x, tbl['shape_only_acc'], 'o-', color='#4C72B0', markersize=4,
            linewidth=1.2, label='shape_only acc')
    ax.plot(x, tbl['shape_pos_acc'],  's-', color='#DD8452', markersize=4,
            linewidth=1.2, label='shape_pos acc')

    overall = df['models_agree'].mean()
    ax.axhline(overall, color='gray', linestyle='--', linewidth=1,
               label=f'Overall agreement: {overall:.2f}')

    ax.set_xticks(x)
    ax.set_xticklabels(types, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Rate')
    ax.set_ylim(0, 1.05)
    ax.set_title('Per-class Model Agreement: shape_only vs shape_pos (neuPrint → FlyWire)')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results-dir', required=True,
                   help='Path to inference output folder '
                        '(e.g. inference_neuprint_model_20260526)')
    p.add_argument('--min-n', type=int, default=5,
                   help='Min neurons per class to show in per-class plot (default: 5)')
    args = p.parse_args()

    rdir = args.results_dir
    print(f"Results dir: {rdir}")

    # load available model predictions
    dfs = {}
    for model_type in ['shape_only', 'shape_pos']:
        df = load_preds(rdir, model_type)
        if df is not None:
            dfs[model_type] = df
            n       = len(df)
            top1    = (df['pred_top1'] == df['true_type']).mean()
            print(f"  {model_type}: {n} neurons | top-1 acc = {top1:.3f}")

    if not dfs:
        print("[ERROR] No prediction CSVs found in results dir.")
        return

    # plot 1 — per-class accuracy
    plot_per_class(dfs, os.path.join(rdir, 'per_class_accuracy.png'), min_n=args.min_n)

    # plot 2 — confusion matrices
    for model_type, df in dfs.items():
        plot_confusion(df, model_type,
                       os.path.join(rdir, f'confusion_matrix_{model_type}.png'))

    # plot 3 — confidence distribution
    plot_confidence(dfs, os.path.join(rdir, 'confidence_dist.png'))

    # plot 4 — model agreement (needs both models)
    plot_agreement(os.path.join(rdir, 'combined_predictions.csv'),
                   os.path.join(rdir, 'model_agreement.png'))

    print(f"\nAll plots saved to: {rdir}")


if __name__ == '__main__':
    main()
