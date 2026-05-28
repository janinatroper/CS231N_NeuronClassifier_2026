"""
plot_threshold_comparison.py — Compare shape_pos across min-per-class thresholds.

For each threshold run (100, 200, 300), reads:
    {results_dir}/shape_pos_per_class_report.json   (precision / recall / F1 / support)
    {results_dir}/shape_pos_test_metrics.txt        (overall macro F1 header)

Produces:
    threshold_macro_f1.png        — overall macro F1 bar chart
    threshold_per_class_f1.png    — per-class F1 scatter (x=support, y=F1) per threshold
    threshold_precision_recall.png — per-class P vs R scatter, colored by support
    threshold_worst_classes.png   — classes with worst F1, faceted by threshold

Usage (run locally after copying results from OAK):
    python analysis/plot_threshold_comparison.py \\
        --results-dirs ~/Desktop/results_min300 ~/Desktop/results_min200 ~/Desktop/results_min100 \\
        --thresholds 300 200 100 \\
        --out-dir ~/Desktop/threshold_comparison
"""
import os
import re
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize

SKIP_KEYS = {'accuracy', 'macro avg', 'weighted avg'}
PALETTE   = ['#2196F3', '#FF9800', '#4CAF50']   # blue / orange / green


# ─── IO helpers ──────────────────────────────────────────────────────────────

def load_per_class_json(results_dir):
    """Load per-class metrics from shape_pos_per_class_report.json."""
    path = os.path.join(results_dir, 'shape_pos_per_class_report.json')
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Per-class report not found: {path}\n"
            "Make sure you ran train_optic_lobe_cv.py with the updated code "
            "(it saves shape_pos_per_class_report.json alongside test_metrics.txt)."
        )
    with open(path) as f:
        return json.load(f)


def load_macro_f1(results_dir):
    """Parse overall macro F1 from shape_pos_test_metrics.txt."""
    path = os.path.join(results_dir, 'shape_pos_test_metrics.txt')
    if not os.path.exists(path):
        raise FileNotFoundError(f"Test metrics not found: {path}")
    with open(path) as f:
        for line in f:
            m = re.search(r'Macro F1\s*:\s*([\d.]+)', line)
            if m:
                return float(m.group(1))
    raise ValueError(f"Could not parse Macro F1 from {path}")


def build_dataframe(results_dirs, thresholds):
    """Return a tidy DataFrame with one row per (threshold, class)."""
    rows = []
    macro_f1s = {}
    for thr, d in zip(thresholds, results_dirs):
        report = load_per_class_json(d)
        macro_f1s[thr] = load_macro_f1(d)
        for cls, vals in report.items():
            if cls in SKIP_KEYS:
                continue
            rows.append({
                'threshold': thr,
                'class':     cls,
                'precision': vals['precision'],
                'recall':    vals['recall'],
                'f1':        vals['f1-score'],
                'support':   int(vals['support']),
            })
    df = pd.DataFrame(rows)
    return df, macro_f1s


# ─── Plot 1: overall macro F1 bar chart ──────────────────────────────────────

def plot_macro_f1(macro_f1s, out_dir):
    thresholds = sorted(macro_f1s.keys(), reverse=True)  # 300 → 200 → 100
    f1s        = [macro_f1s[t] for t in thresholds]
    colors     = [PALETTE[i % len(PALETTE)] for i in range(len(thresholds))]
    labels     = [f"≥{t}" for t in thresholds]

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, f1s, color=colors, width=0.55, edgecolor='white', linewidth=1.2)
    for bar, val in zip(bars, f1s):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.004,
                f'{val:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax.set_ylabel('Macro F1 (test set)', fontsize=12)
    ax.set_xlabel('Min neurons per class', fontsize=12)
    ax.set_title('shape+pos: macro F1 vs class threshold', fontsize=13)
    ax.set_ylim(0, min(1.05, max(f1s) + 0.07))
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()

    path = os.path.join(out_dir, 'threshold_macro_f1.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


# ─── Plot 2: per-class F1 vs support (scatter) ───────────────────────────────

def plot_f1_vs_support(df, out_dir, worst_n=10):
    thresholds = sorted(df['threshold'].unique(), reverse=True)
    n_cols     = len(thresholds)
    fig, axes  = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5), sharey=True)
    if n_cols == 1:
        axes = [axes]

    all_f1 = df['f1'].values
    vmin, vmax = all_f1.min(), all_f1.max()

    for ax, thr, color in zip(axes, thresholds, PALETTE):
        sub = df[df['threshold'] == thr].copy()
        sc  = ax.scatter(sub['support'], sub['f1'],
                         c=sub['f1'], cmap='RdYlGn',
                         vmin=vmin, vmax=vmax,
                         s=40, alpha=0.75, edgecolors='none')

        # Label worst classes
        worst = sub.nsmallest(worst_n, 'f1')
        for _, row in worst.iterrows():
            ax.annotate(row['class'],
                        xy=(row['support'], row['f1']),
                        xytext=(4, 0), textcoords='offset points',
                        fontsize=6.5, color='#b71c1c', alpha=0.85)

        ax.axhline(sub['f1'].mean(), color='steelblue', linestyle='--',
                   linewidth=1.0, label=f"mean F1 = {sub['f1'].mean():.3f}")
        ax.set_title(f"min ≥{thr}  ({sub['class'].nunique()} classes)", fontsize=11)
        ax.set_xlabel('Support (test neurons)', fontsize=10)
        if ax is axes[0]:
            ax.set_ylabel('F1-score', fontsize=10)
        ax.legend(fontsize=8)
        ax.spines[['top', 'right']].set_visible(False)

    fig.suptitle('shape+pos: per-class F1 vs support by threshold', fontsize=13, y=1.02)
    cbar = fig.colorbar(sc, ax=axes, fraction=0.02, pad=0.02)
    cbar.set_label('F1', fontsize=9)
    fig.tight_layout()

    path = os.path.join(out_dir, 'threshold_per_class_f1.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


# ─── Plot 3: precision vs recall scatter ─────────────────────────────────────

def plot_precision_recall(df, out_dir, worst_n=8):
    thresholds = sorted(df['threshold'].unique(), reverse=True)
    n_cols     = len(thresholds)
    fig, axes  = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5), sharex=True, sharey=True)
    if n_cols == 1:
        axes = [axes]

    sup_max = df['support'].max()

    for ax, thr in zip(axes, thresholds):
        sub = df[df['threshold'] == thr].copy()
        norm = Normalize(vmin=sub['support'].min(), vmax=sub['support'].max())
        cmap = cm.YlOrRd

        sc = ax.scatter(sub['recall'], sub['precision'],
                        c=sub['support'], cmap=cmap, norm=norm,
                        s=40, alpha=0.8, edgecolors='none')

        # Diagonal for reference (P = R → F1 = harmonic mean)
        lim = [0, 1]
        ax.plot(lim, lim, 'k--', linewidth=0.7, alpha=0.4)

        # Label worst F1 classes
        worst = sub.nsmallest(worst_n, 'f1')
        for _, row in worst.iterrows():
            ax.annotate(row['class'],
                        xy=(row['recall'], row['precision']),
                        xytext=(4, 2), textcoords='offset points',
                        fontsize=6.5, color='#b71c1c', alpha=0.9)

        fig.colorbar(sc, ax=ax, label='Support', fraction=0.04, pad=0.02)
        ax.set_title(f"min ≥{thr}  ({sub['class'].nunique()} classes)", fontsize=11)
        ax.set_xlabel('Recall', fontsize=10)
        if ax is axes[0]:
            ax.set_ylabel('Precision', fontsize=10)
        ax.set_xlim(-0.02, 1.05)
        ax.set_ylim(-0.02, 1.05)
        ax.spines[['top', 'right']].set_visible(False)

    fig.suptitle('shape+pos: precision vs recall by threshold\n(color = test support)',
                 fontsize=13, y=1.02)
    fig.tight_layout()

    path = os.path.join(out_dir, 'threshold_precision_recall.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


# ─── Plot 4: worst classes ranked, shown across thresholds ───────────────────

def plot_worst_classes(df, out_dir, worst_n=20):
    """
    Take the worst_n classes by F1 at the LOWEST threshold (most inclusive),
    and show their F1 across all thresholds side-by-side.
    Classes absent at higher thresholds (not enough samples) are shown as NaN.
    """
    thresholds = sorted(df['threshold'].unique())   # ascending: 100 → 200 → 300
    lowest_thr = thresholds[0]

    worst_classes = (df[df['threshold'] == lowest_thr]
                     .nsmallest(worst_n, 'f1')['class'].tolist())

    # Pivot: index=class, columns=threshold, values=F1
    pivot = (df[df['class'].isin(worst_classes)]
             .pivot_table(index='class', columns='threshold', values='f1',
                          aggfunc='first')
             .reindex(worst_classes))   # keep original rank order

    # Support at the lowest threshold for y-axis annotation
    sup_map = (df[df['threshold'] == lowest_thr]
               .set_index('class')['support'].to_dict())

    fig, ax = plt.subplots(figsize=(10, 6))
    x     = np.arange(len(worst_classes))
    width = 0.7 / len(thresholds)
    offsets = np.linspace(-0.7/2 + width/2, 0.7/2 - width/2, len(thresholds))

    for thr, offset, color in zip(sorted(thresholds, reverse=True), offsets, PALETTE):
        vals = pivot[thr].values if thr in pivot.columns else [np.nan] * len(worst_classes)
        # Replace NaN with 0 for plotting; add hatch to mark "not trained"
        plot_vals = np.where(np.isnan(vals), 0, vals)
        hatches   = ['//' if np.isnan(v) else '' for v in vals]
        for xi, pv, h in zip(x + offset, plot_vals, hatches):
            ax.bar(xi, pv, width=width * 0.9,
                   color=color, alpha=0.8, hatch=h,
                   edgecolor='white', linewidth=0.6,
                   label=f"≥{thr}" if xi == (x + offset)[0] else "")

    # Annotate support on x-axis labels
    xlabels = [f"{c}\n(n={sup_map.get(c, '?')})" for c in worst_classes]
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, rotation=35, ha='right', fontsize=8)
    ax.set_ylabel('F1-score', fontsize=11)
    ax.set_title(
        f'Worst {worst_n} classes at min≥{lowest_thr} — F1 across thresholds\n'
        '(hatched = class excluded at that threshold)', fontsize=12
    )
    ax.set_ylim(0, 1.05)
    ax.axhline(0.5, color='grey', linestyle=':', linewidth=0.8)

    # Deduplicate legend
    handles, labels_ = ax.get_legend_handles_labels()
    seen, h2, l2 = set(), [], []
    for h, l in zip(handles, labels_):
        if l not in seen:
            seen.add(l); h2.append(h); l2.append(l)
    ax.legend(h2, l2, title='Min per class', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()

    path = os.path.join(out_dir, 'threshold_worst_classes.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


# ─── CSV table ────────────────────────────────────────────────────────────────

def save_comparison_csv(df, out_dir):
    """Wide-format CSV: one row per class, columns for each threshold's P/R/F1/support."""
    thresholds = sorted(df['threshold'].unique(), reverse=True)
    parts = []
    for thr in thresholds:
        sub = (df[df['threshold'] == thr]
               .set_index('class')
               [['precision', 'recall', 'f1', 'support']]
               .rename(columns={
                   'precision': f'P_min{thr}',
                   'recall':    f'R_min{thr}',
                   'f1':        f'F1_min{thr}',
                   'support':   f'N_min{thr}',
               }))
        parts.append(sub)
    wide = pd.concat(parts, axis=1).sort_index()

    # Sort by F1 at the largest threshold (strictest baseline)
    sort_col = f'F1_min{max(thresholds)}'
    if sort_col in wide.columns:
        wide = wide.sort_values(sort_col)

    path = os.path.join(out_dir, 'threshold_per_class_table.csv')
    wide.to_csv(path)
    print(f"Saved: {path}")
    return wide


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Compare shape_pos across min-per-class thresholds."
    )
    p.add_argument('--results-dirs', nargs='+', required=True,
                   help='One results directory per threshold (same order as --thresholds)')
    p.add_argument('--thresholds',   nargs='+', type=int, required=True,
                   help='Min-per-class values matching --results-dirs (e.g. 300 200 100)')
    p.add_argument('--out-dir',      default='threshold_comparison',
                   help='Where to save plots and CSV (created if absent)')
    p.add_argument('--worst-n',      type=int, default=20,
                   help='Number of worst classes to highlight (default: 20)')
    args = p.parse_args()

    if len(args.results_dirs) != len(args.thresholds):
        p.error("--results-dirs and --thresholds must have the same number of entries")

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading results for thresholds: {args.thresholds}")
    df, macro_f1s = build_dataframe(args.results_dirs, args.thresholds)

    print(f"\nOverall macro F1:")
    for thr, f1 in sorted(macro_f1s.items(), reverse=True):
        n_classes = df[df['threshold'] == thr]['class'].nunique()
        n_neurons = df[df['threshold'] == thr]['support'].sum()
        print(f"  min≥{thr:3d}: {f1:.4f}  ({n_classes} classes, {n_neurons} test neurons)")

    print("\nGenerating plots ...")
    plot_macro_f1(macro_f1s, args.out_dir)
    plot_f1_vs_support(df, args.out_dir, worst_n=args.worst_n)
    plot_precision_recall(df, args.out_dir, worst_n=8)
    plot_worst_classes(df, args.out_dir, worst_n=args.worst_n)
    save_comparison_csv(df, args.out_dir)

    print(f"\nAll outputs → {args.out_dir}/")


if __name__ == '__main__':
    main()
