# -*- coding: utf-8 -*-
"""
Delta F1 plot: per-class F1(shape+pos) - F1(shape_only)

Shows which neuron types benefit most from adding synapse position
to the shape model. Sorted by delta — positive = position helps,
negative = position hurts (rare).

Usage:
    python plot_delta_f1.py                          # uses default paths
    python plot_delta_f1.py --results-dir ~/Desktop/results_synapse
    python plot_delta_f1.py --shape-only shape_only_test_metrics.txt \
                             --shape-pos  shape_pos_test_metrics.txt \
                             --out        delta_f1.png
"""
import argparse
import os
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ── Parse classification report from metrics .txt file ───────────────────────

def parse_per_class_f1(filepath):
    """
    Reads a *_test_metrics.txt file and returns {class_name: f1_score}.
    Skips summary rows (micro/macro/weighted avg).
    """
    f1_scores = {}
    in_report = False

    with open(filepath) as f:
        for line in f:
            if 'PER-CLASS METRICS' in line:
                in_report = True
                continue
            if not in_report:
                continue

            # Skip header and separator lines
            line = line.rstrip()
            if not line or 'precision' in line or line.startswith('=') or line.startswith('-'):
                continue

            # Skip summary rows
            if any(x in line for x in ['micro avg', 'macro avg', 'weighted avg',
                                        'accuracy', 'samples avg']):
                continue

            # Parse: "   ClassName    0.1234    0.5678    0.9012    123"
            # class name may contain spaces/special chars — grab last 4 numbers
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                # Last 4 tokens: precision, recall, f1, support
                f1      = float(parts[-2])
                # Everything before last 4 tokens is the class name
                name    = ' '.join(parts[:-4]).strip()
                if name:
                    f1_scores[name] = f1
            except ValueError:
                continue

    return f1_scores


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default=os.path.expanduser("~/Desktop/results_synapse"),
                   help="Directory containing the test_metrics.txt files")
    p.add_argument("--shape-only",  default=None,
                   help="Override path to shape_only_test_metrics.txt")
    p.add_argument("--shape-pos",   default=None,
                   help="Override path to shape_pos_test_metrics.txt")
    p.add_argument("--out",         default=None,
                   help="Output PNG path (default: delta_f1.png in results-dir)")
    p.add_argument("--min-support", type=int, default=0,
                   help="Only show classes with >= N test samples")
    args = p.parse_args()

    results_dir  = args.results_dir
    shape_only_f = args.shape_only or os.path.join(results_dir, "shape_only_test_metrics.txt")
    shape_pos_f  = args.shape_pos  or os.path.join(results_dir, "shape_pos_test_metrics.txt")
    out_path     = args.out        or os.path.join(results_dir, "delta_f1.png")

    # Check files exist
    for path, label in [(shape_only_f, "shape_only"), (shape_pos_f, "shape_pos")]:
        if not os.path.exists(path):
            print(f"[ERROR] {label} metrics file not found: {path}")
            print("Use --results-dir or --shape-only / --shape-pos to set paths.")
            return

    print(f"Reading: {shape_only_f}")
    print(f"Reading: {shape_pos_f}")

    f1_shape = parse_per_class_f1(shape_only_f)
    f1_pos   = parse_per_class_f1(shape_pos_f)

    # Classes present in both
    common = sorted(set(f1_shape) & set(f1_pos))
    if not common:
        print("[ERROR] No common classes found. Check that both files have PER-CLASS METRICS section.")
        return

    print(f"Found {len(common)} classes in both files.")

    # Compute deltas
    deltas     = {c: f1_pos[c] - f1_shape[c] for c in common}
    sorted_cls = sorted(deltas, key=lambda c: deltas[c])   # ascending — top = best
    delta_vals = [deltas[c] for c in sorted_cls]

    # ── Plot ──────────────────────────────────────────────────────────────────
    n       = len(sorted_cls)
    fig_h   = max(8, n * 0.32)
    fig, ax = plt.subplots(figsize=(10, fig_h))

    colors  = ['#d73027' if d < 0 else '#4393c3' if d < 0.05
               else '#2166ac' for d in delta_vals]

    bars = ax.barh(range(n), delta_vals, color=colors, edgecolor='white',
                   linewidth=0.4, height=0.75)

    # Annotate bars with value
    for i, (bar, val) in enumerate(zip(bars, delta_vals)):
        x_pos = val + (0.002 if val >= 0 else -0.002)
        ha    = 'left' if val >= 0 else 'right'
        ax.text(x_pos, i, f'{val:+.3f}', va='center', ha=ha,
                fontsize=7.5, color='#222222')

    ax.set_yticks(range(n))
    ax.set_yticklabels(sorted_cls, fontsize=9)
    ax.axvline(0, color='black', linewidth=0.8, linestyle='-')
    ax.set_xlabel(r'$\Delta$ F1  (shape+position $-$ shape only)', fontsize=12)
    ax.set_title('Per-class F1 improvement from adding synapse position\n'
                 r'shape$+$pos vs shape only  |  neuPrint optic lobe',
                 fontsize=12, fontweight='bold', pad=12)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.set_xlim(min(delta_vals) - 0.08, max(delta_vals) + 0.08)

    # Legend
    pos_patch = mpatches.Patch(color='#2166ac', label='position helps (large)')
    sml_patch = mpatches.Patch(color='#4393c3', label='position helps (small)')
    neg_patch = mpatches.Patch(color='#d73027', label='position hurts')
    ax.legend(handles=[pos_patch, sml_patch, neg_patch],
              loc='lower right', fontsize=9, framealpha=0.8)

    # Aggregate stats in corner
    n_pos  = sum(1 for d in delta_vals if d > 0)
    n_neg  = sum(1 for d in delta_vals if d < 0)
    mean_d = np.mean(delta_vals)
    ax.text(0.01, 0.99,
            f'{n_pos}/{n} types improved  |  {n_neg}/{n} hurt  |  mean delta {mean_d:+.3f}',
            transform=ax.transAxes, va='top', ha='left',
            fontsize=9, color='#444444',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {out_path}")

    # Print top winners and losers
    print(f"\nTop 10 types where position helps most:")
    for c in reversed(sorted_cls[-10:]):
        print(f"  {c:<20s}  {f1_shape[c]:.3f} -> {f1_pos[c]:.3f}  (delta {deltas[c]:+.3f})")
    print(f"\nTypes where position hurts most:")
    for c in sorted_cls[:5]:
        if deltas[c] < 0:
            print(f"  {c:<20s}  {f1_shape[c]:.3f} -> {f1_pos[c]:.3f}  (delta {deltas[c]:+.3f})")


if __name__ == "__main__":
    main()
