"""
Plot per-class F1 comparison between two evaluation reports.

Usage:
    python plot_f1_comparison.py --base results/report_test_nopos.txt \
                                 --pos  results/report_test_pos.txt \
                                 --out  results/f1_improvement.png
"""

import argparse
import os
import re

import matplotlib.pyplot as plt
import numpy as np


def parse_report(path: str) -> dict[str, float]:
    """Parse per-class F1 scores from a classification_report text file."""
    f1 = {}
    with open(path) as f:
        for line in f:
            # Skip summary rows and header
            if re.match(r"\s*(macro|weighted|accuracy|\s*precision)", line):
                continue
            parts = line.split()
            # Rows look like: ClassName  prec  recall  f1  support
            if len(parts) >= 4:
                try:
                    support = int(parts[-1])
                    f1_score = float(parts[-2])
                    class_name = " ".join(parts[:-4])
                    if class_name:
                        f1[class_name] = f1_score
                except ValueError:
                    continue
    return f1


def plot_comparison(base_path: str, pos_path: str, out_path: str):
    base_f1 = parse_report(base_path)
    pos_f1  = parse_report(pos_path)

    classes = sorted(set(base_f1) & set(pos_f1))
    base_vals = np.array([base_f1[c] for c in classes])
    pos_vals  = np.array([pos_f1[c]  for c in classes])
    delta     = pos_vals - base_vals

    # Sort by improvement descending
    order     = np.argsort(delta)[::-1]
    classes   = [classes[i] for i in order]
    base_vals = base_vals[order]
    pos_vals  = pos_vals[order]
    delta     = delta[order]

    n = len(classes)
    x = np.arange(n)
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(14, n * 0.5), 10),
                                   gridspec_kw={"height_ratios": [2, 1]})

    # Top: side-by-side F1 bars
    ax1.bar(x - w / 2, base_vals, w, label="Shape only",       color="#4C72B0", alpha=0.85)
    ax1.bar(x + w / 2, pos_vals,  w, label="Shape + Position", color="#DD8452", alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel("F1 Score")
    ax1.set_title("Per-class F1: Shape vs Shape + Position")
    ax1.legend()
    ax1.set_ylim(0, 1.05)
    ax1.grid(axis="y", alpha=0.3)

    # Bottom: improvement bar
    colors = ["#2ca02c" if d >= 0 else "#d62728" for d in delta]
    ax2.bar(x, delta, color=colors, alpha=0.85)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax2.set_ylabel("F1 Improvement")
    ax2.set_title("F1 Improvement from Positional Encoding (green = better)")
    ax2.grid(axis="y", alpha=0.3)

    # Annotate mean improvement
    mean_delta = delta.mean()
    ax2.axhline(mean_delta, color="navy", linewidth=1.2, linestyle="--",
                label=f"Mean Δ = {mean_delta:+.3f}")
    ax2.legend(fontsize=9)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")
    print(f"Mean F1 improvement: {mean_delta:+.4f}")
    print(f"Classes improved: {(delta > 0).sum()}/{n}")
    print(f"Classes hurt:     {(delta < 0).sum()}/{n}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="results/report_test_nopos.txt",
                        help="Report file for shape-only model")
    parser.add_argument("--pos",  default="results/report_test_pos.txt",
                        help="Report file for shape + position model")
    parser.add_argument("--out",  default="results/f1_improvement.png")
    args = parser.parse_args()

    plot_comparison(args.base, args.pos, args.out)
