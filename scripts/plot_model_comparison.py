"""
plot_model_comparison.py — Bar chart comparing macro F1 across model variants.

Parses fold-level F1 scores from a SLURM log and produces:
  - Mean ± std bars for each model (pos_only, shape_only, shape_pos)
  - Individual fold dots overlaid
  - Paired t-test significance brackets between all pairs

Usage:
    python scripts/plot_model_comparison.py logs/bbox_train_27287022.log
    python scripts/plot_model_comparison.py logs/bbox_train_27287022.log --out-dir figures/
"""

import re
import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from itertools import combinations

try:
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("[warn] scipy not installed — significance brackets will be skipped")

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
MODEL_ORDER = ['pos_only', 'shape_only', 'shape_pos']


# parse fold-level macro F1 from the SLURM log
def parse_fold_f1(log_path):
    MODEL_RE = re.compile(r"MODEL:\s+(\S+)")
    FOLD_RE  = re.compile(r"Fold\s+(\d+)[^|]+\|[^|]+\|\s*MacroF1\s+([\d.]+)")

    results      = {}
    current_model = None

    with open(log_path) as f:
        for line in f:
            m = MODEL_RE.search(line)
            if m:
                current_model = m.group(1).lower()
                results.setdefault(current_model, [])

            if current_model:
                m2 = FOLD_RE.search(line)
                if m2:
                    results[current_model].append(float(m2.group(2)))

    # keep only models with a full 5 folds
    return {k: v for k, v in results.items() if len(v) == 5}


# Cohen's d for paired samples
def cohens_d(a, b):
    diff = np.array(a) - np.array(b)
    return diff.mean() / (diff.std(ddof=1) + 1e-12)


def plot_comparison(fold_f1, out_dir):
    # use only models present in data, in our preferred order
    model_keys = [m for m in MODEL_ORDER if m in fold_f1]
    n = len(model_keys)

    fig, ax = plt.subplots(figsize=(3 * n, 6))

    bar_means = []
    bar_stds  = []

    for i, mk in enumerate(model_keys):
        vals  = fold_f1[mk]
        mean  = np.mean(vals)
        std   = np.std(vals)
        color = MODEL_COLORS[mk]
        label = MODEL_LABELS[mk]

        bar_means.append(mean)
        bar_stds.append(std)

        # main bar
        ax.bar(i, mean, color=color, alpha=0.8, label=label, width=0.5)

        # error bar
        ax.errorbar(i, mean, yerr=std, fmt='none', color='black',
                    capsize=5, linewidth=1.5)

        # individual fold dots
        jitter = np.random.default_rng(42).uniform(-0.08, 0.08, len(vals))
        ax.scatter(i + jitter, vals, color='white', edgecolors=color,
                   zorder=5, s=40, linewidth=1.5)

        # mean label on top of bar
        ax.text(i, mean + std + 0.005, f'{mean:.4f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')

    # significance brackets
    if HAS_SCIPY and n >= 2:
        y_top = max(bar_means) + max(bar_stds) + 0.04
        step  = 0.04

        for j, (a_idx, b_idx) in enumerate(combinations(range(n), 2)):
            mk_a = model_keys[a_idx]
            mk_b = model_keys[b_idx]
            t, p = stats.ttest_rel(fold_f1[mk_a], fold_f1[mk_b])
            d    = cohens_d(fold_f1[mk_a], fold_f1[mk_b])

            stars = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
            y     = y_top + j * step

            ax.plot([a_idx, a_idx, b_idx, b_idx],
                    [y - 0.005, y, y, y - 0.005], color='black', linewidth=1)
            ax.text((a_idx + b_idx) / 2, y + 0.002,
                    f'{stars}  (d={abs(d):.1f})',
                    ha='center', va='bottom', fontsize=8)

    ax.set_xticks(range(n))
    ax.set_xticklabels([MODEL_LABELS[m] for m in model_keys], fontsize=11)
    ax.set_ylabel('Macro F1 Score (5-fold CV, val sets)', fontsize=11)
    ax.set_ylim(0.55, max(bar_means) + max(bar_stds) + 0.15)
    ax.set_title('Model Comparison — Macro F1 across 5 Folds\n'
                 'bars = mean ± std   dots = individual folds   brackets = paired t-test',
                 fontsize=11, fontweight='bold')
    ax.axhline(1.0, color='gray', linestyle='--', alpha=0.3)
    ax.grid(True, alpha=0.15, axis='y')

    plt.tight_layout()
    path = os.path.join(out_dir, 'stats_comparison_CNN.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")

    # print summary to console
    print(f"\n{'Model':<15} {'Mean':>8} {'Std':>8}  Fold values")
    for mk in model_keys:
        vals = fold_f1[mk]
        print(f"  {mk:<13} {np.mean(vals):.4f}   {np.std(vals):.4f}  "
              f"{[f'{v:.4f}' for v in vals]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('log', help='Path to SLURM log file from train_optic_lobe_cv.py')
    p.add_argument('--out-dir', default=None,
                   help='Output directory (default: same folder as log)')
    args = p.parse_args()

    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.log))
    os.makedirs(out_dir, exist_ok=True)

    print(f"Parsing: {args.log}")
    fold_f1 = parse_fold_f1(args.log)
    print(f"Found models: {list(fold_f1.keys())}")

    plot_comparison(fold_f1, out_dir)


if __name__ == '__main__':
    main()
