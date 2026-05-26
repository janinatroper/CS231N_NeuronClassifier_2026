# -*- coding: utf-8 -*-
"""
Statistical model comparison + top confused pairs analysis.

Two analyses:
  1. Paired t-test and Wilcoxon signed-rank on 5-fold val Macro F1 scores
     across every model pair. Parsed from the SLURM log file.
     --> Can run NOW with the current log file.

  2. Top confused pairs from the test-set confusion matrix.
     --> Requires {model}_confusion_matrix.npy saved by train_optic_lobe_cv.py
         (available from the NEXT run onward).

Usage:
    python plot_stats_analysis.py --log ~/Desktop/np_syn_cv_25936650.log \
                                  --results-dir ~/Desktop/shape_pos_5CV_40epochs
"""
import argparse
import os
import re
import json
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
    print("[warn] scipy not found — install with: pip install scipy")
    print("       Effect sizes (Cohen's d) will still be computed.\n")


# ── Parse fold-level F1 scores from log ──────────────────────────────────────

def parse_fold_f1(log_path):
    """
    Returns {model_type: [f1_fold1, f1_fold2, ...]} parsed from log lines like:
      Fold 2 | Best epoch 38 | MacroF1 0.8789 | Acc ...
    """
    MODEL_RE = re.compile(r"MODEL:\s+(\S+)")
    FOLD_RE  = re.compile(r"Fold\s+(\d+)[^|]+\|[^|]+\|\s*MacroF1\s+([\d.]+)")

    results    = {}
    current    = None

    with open(log_path) as f:
        for line in f:
            m = MODEL_RE.search(line)
            if m:
                current = m.group(1).lower()
                if current not in results:
                    results[current] = []
            if current:
                m2 = FOLD_RE.search(line)
                if m2:
                    results[current].append(float(m2.group(2)))

    # Keep only models with exactly 5 folds
    clean = {k: v for k, v in results.items() if len(v) == 5}
    return clean


# ── Cohen's d ────────────────────────────────────────────────────────────────

def cohens_d(a, b):
    """Paired Cohen's d = mean(diff) / std(diff)."""
    diff = np.array(a) - np.array(b)
    return diff.mean() / (diff.std(ddof=1) + 1e-12)


# ── Statistical comparison ────────────────────────────────────────────────────

def run_stats(fold_f1, out_dir):
    model_keys = list(fold_f1.keys())
    print("\n" + "=" * 65)
    print("STATISTICAL COMPARISON — 5-Fold Paired Tests on Val Macro F1")
    print("=" * 65)
    print(f"  (paired within fold: same train/val split across models)\n")

    # Per-model summary
    for mk in model_keys:
        vals = fold_f1[mk]
        print(f"  {mk:<15s}  folds: {[f'{v:.4f}' for v in vals]}")
        print(f"               mean {np.mean(vals):.4f}  std {np.std(vals):.4f}\n")

    lines = ["STATISTICAL COMPARISON — 5-Fold Paired Tests on Val Macro F1\n",
             "=" * 65 + "\n"]

    # ── Levene's test for equality of variances ───────────────────────────────
    if HAS_SCIPY and len(model_keys) >= 2:
        groups = [np.array(fold_f1[k]) for k in model_keys]

        # All models together
        lev_stat, lev_p = stats.levene(*groups, center='median')
        lev_line = (f"\n  Levene's test (all models, center=median):\n"
                    f"    W={lev_stat:.4f},  p={lev_p:.2e}")
        if lev_p > 0.05:
            lev_line += "  (n.s.) — variances are homogeneous, t-test assumption holds\n"
        else:
            lev_line += "  * — variances differ; interpret paired t-test with care\n"
        print(lev_line)
        lines.append(lev_line)

        # Each pair — Levene's
        pair_lev_lines = "  Levene's test per pair (independence check only):\n"
        for a_key, b_key in combinations(model_keys, 2):
            a = np.array(fold_f1[a_key])
            b = np.array(fold_f1[b_key])
            w, p = stats.levene(a, b, center='median')
            sig  = "(n.s.)" if p > 0.05 else "* variances differ"
            pair_lev_lines += (f"    {a_key:<15s} vs {b_key:<15s}: "
                               f"W={w:.4f}  p={p:.2e}  {sig}\n")
        print(pair_lev_lines)
        lines.append(pair_lev_lines)

        # ── Shapiro-Wilk on differences (correct paired t-test assumption) ────
        sw_lines = ("  Shapiro-Wilk on within-fold differences\n"
                    "  (the actual assumption for paired t-test):\n")
        for a_key, b_key in combinations(model_keys, 2):
            a    = np.array(fold_f1[a_key])
            b    = np.array(fold_f1[b_key])
            diff = a - b
            sw_stat, sw_p = stats.shapiro(diff)
            if sw_p > 0.05:
                interp = "(n.s.) — differences are normal, paired t-test valid"
            else:
                interp = "* — differences not normal; prefer Wilcoxon signed-rank"
            sw_lines += (f"    {a_key:<15s} vs {b_key:<15s}: "
                         f"W={sw_stat:.4f}  p={sw_p:.2e}  {interp}\n")
        print(sw_lines)
        lines.append(sw_lines)

    rows = []  # (a_key, b_key, mean_diff, t_p, cohen_d)
    for a_key, b_key in combinations(model_keys, 2):
        a = np.array(fold_f1[a_key])
        b = np.array(fold_f1[b_key])
        diff = a - b
        d    = cohens_d(a, b)

        line = f"\n  {a_key}  vs  {b_key}\n"
        line += f"    Mean diff      : {diff.mean():+.4f}  (favours {'former' if diff.mean()>0 else 'latter'})\n"
        line += f"    Cohen's d      : {abs(d):.3f}  ({'large' if abs(d)>0.8 else 'medium' if abs(d)>0.5 else 'small'})\n"

        t_p = None
        if HAS_SCIPY:
            t_stat, t_p = stats.ttest_rel(a, b)
            w_stat, w_p = stats.wilcoxon(a, b, alternative='two-sided')
            line += f"    Paired t-test  : t={t_stat:+.3f},  p={t_p:.2e}"
            line += "  ***\n" if t_p < 0.001 else "  **\n" if t_p < 0.01 else "  *\n" if t_p < 0.05 else "  (n.s.)\n"
            line += f"    Wilcoxon       : W={w_stat:.1f},   p={w_p:.2e}"
            line += "  ***\n" if w_p < 0.001 else "  **\n" if w_p < 0.01 else "  *\n" if w_p < 0.05 else "  (n.s.)\n"

        rows.append((a_key, b_key, diff.mean(), t_p, abs(d)))
        print(line)
        lines.append(line)

    # Save text
    txt_path = os.path.join(out_dir, 'stats_comparison.txt')
    with open(txt_path, 'w') as f:
        f.writelines(lines)
    print(f"  Saved: {txt_path}")

    # ── Main figure: F1 bars + std + fold dots + significance brackets ────────
    MODEL_ORDER  = ['pos_only', 'shape_only', 'shape_pos']
    MODEL_LABELS = {'shape_only': 'Shape Only',
                    'pos_only':   'Position Only',
                    'shape_pos':  'Shape + Position'}
    COLORS = {'shape_only': '#4393c3',
              'pos_only':   '#d6604d',
              'shape_pos':  '#2ca25f'}

    # Only plot models we actually have
    plot_keys = [k for k in MODEL_ORDER if k in fold_f1]
    means = [np.mean(fold_f1[k]) for k in plot_keys]
    stds  = [np.std(fold_f1[k])  for k in plot_keys]
    x     = np.arange(len(plot_keys))

    fig, ax = plt.subplots(figsize=(7, 6))

    # Bars
    bars = ax.bar(x, means, yerr=stds, capsize=6, width=0.5,
                  color=[COLORS[k] for k in plot_keys],
                  edgecolor='white', linewidth=0.5,
                  error_kw=dict(elinewidth=1.5, ecolor='#333333', capthick=1.5),
                  alpha=0.88, zorder=2)

    # Individual fold dots
    rng = np.random.default_rng(42)
    for xi, mk in enumerate(plot_keys):
        jitter = rng.uniform(-0.08, 0.08, size=5)
        ax.scatter(xi + jitter, fold_f1[mk],
                   color='white', edgecolors=COLORS[mk],
                   s=55, zorder=4, linewidth=1.5)

    # Mean value labels on bars
    for xi, (mean, std) in enumerate(zip(means, stds)):
        ax.text(xi, mean + std + 0.008, f'{mean:.4f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')

    # Significance brackets
    def sig_label(p):
        if p is None: return ''
        return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'

    # Build bracket lookup keyed by (a_key, b_key) both directions
    pair_stats = {}
    for a_key, b_key, diff, t_p, d in rows:
        pair_stats[(a_key, b_key)] = (t_p, d)
        pair_stats[(b_key, a_key)] = (t_p, d)

    bracket_pairs = list(combinations(range(len(plot_keys)), 2))
    y_top  = max(means) + max(stds) + 0.02
    step   = 0.055

    for level, (i, j) in enumerate(bracket_pairs):
        mk_i, mk_j = plot_keys[i], plot_keys[j]
        t_p, d = pair_stats.get((mk_i, mk_j), (None, None))
        label  = sig_label(t_p)
        if not label:
            continue
        y = y_top + level * step
        ax.plot([i, i, j, j], [y, y + 0.01, y + 0.01, y],
                color='#333333', linewidth=1.2)
        d_str = f'd={d:.1f}' if d is not None else ''
        ax.text((i + j) / 2, y + 0.012,
                f'{label}  ({d_str})',
                ha='center', va='bottom', fontsize=9, color='#333333')

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[k] for k in plot_keys], fontsize=11)
    ax.set_ylabel('Macro F1 Score (5-fold CV, val sets)', fontsize=11)
    ax.set_ylim(0.55, y_top + len(bracket_pairs) * step + 0.07)
    ax.set_title('Model Comparison — Macro F1 across 5 Folds\n'
                 'bars = mean ± std   dots = individual folds   brackets = paired t-test',
                 fontsize=11, fontweight='bold', pad=10)
    ax.axhline(1.0, color='gray', linewidth=0.5, linestyle='--', alpha=0.4)
    ax.grid(True, alpha=0.25, axis='y', zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    path = os.path.join(out_dir, 'stats_comparison.png')
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# ── Top confused pairs ────────────────────────────────────────────────────────

def top_confused_pairs(cm, class_names, model_type, out_dir, top_n=15):
    """
    Finds the top off-diagonal confusion pairs.
    cm: numpy array (n_classes x n_classes), raw counts.
    Returns sorted list of (true_class, pred_class, count, pct_of_true).
    """
    n     = len(class_names)
    pairs = []
    for i in range(n):
        row_total = cm[i].sum()
        if row_total == 0:
            continue
        for j in range(n):
            if i == j:
                continue
            if cm[i, j] > 0:
                pairs.append((class_names[i], class_names[j],
                               int(cm[i, j]), cm[i, j] / row_total * 100))

    pairs.sort(key=lambda x: x[2], reverse=True)
    top = pairs[:top_n]

    print(f"\n  Top {top_n} confusions — {model_type}")
    print(f"  {'True':<20} {'Predicted':<20} {'Count':>6} {'% of True':>10}")
    print("  " + "-" * 60)
    lines = [f"Top {top_n} off-diagonal confusions — {model_type}\n",
             f"  {'True':<20} {'Predicted':<20} {'Count':>6} {'% of True':>10}\n",
             "  " + "-" * 60 + "\n"]
    for true_c, pred_c, cnt, pct in top:
        row = f"  {true_c:<20} {pred_c:<20} {cnt:>6} {pct:>9.1f}%"
        print(row)
        lines.append(row + "\n")

    txt_path = os.path.join(out_dir, f'{model_type}_top_confusions.txt')
    with open(txt_path, 'w') as f:
        f.writelines(lines)
    print(f"  Saved: {txt_path}")

    # ── Dot plot ──────────────────────────────────────────────────────────────
    labels = [f"{t} -> {p}" for t, p, _, _ in top]
    pcts   = [x[3] for x in top]
    counts = [x[2] for x in top]

    fig, ax = plt.subplots(figsize=(10, max(5, len(top) * 0.38)))
    scatter = ax.scatter(pcts, range(len(top))[::-1],
                         s=[c * 4 for c in counts],
                         c=pcts, cmap='Reds', vmin=0, vmax=max(pcts),
                         edgecolors='gray', linewidth=0.5, alpha=0.85)
    plt.colorbar(scatter, ax=ax, label='% of true class misclassified')
    ax.set_yticks(range(len(top))[::-1])
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('% of true class predicted as other type', fontsize=10)
    ax.set_title(f'Top {top_n} Confusion Pairs — {model_type}\n'
                 f'(bubble size = raw count)', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    for xi, yi, cnt in zip(pcts, range(len(top))[::-1], counts):
        ax.text(xi + 0.3, yi, str(cnt), va='center', fontsize=8)
    plt.tight_layout()
    path = os.path.join(out_dir, f'{model_type}_top_confusions.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")

    return top


# ── Bootstrap CI plot ────────────────────────────────────────────────────────

def plot_bootstrap_ci(boot_all, out_dir, metric='macro_f1'):
    """
    Bar chart of test-set point estimates + 95% bootstrap CI error bars,
    one bar per model. Non-overlapping CIs = airtight evidence.
    """
    MODEL_ORDER  = ['pos_only', 'shape_only', 'shape_pos']
    MODEL_LABELS = {'shape_only': 'Shape Only',
                    'pos_only':   'Position Only',
                    'shape_pos':  'Shape + Position'}
    COLORS = {'shape_only': '#4393c3',
              'pos_only':   '#d6604d',
              'shape_pos':  '#2ca25f'}

    plot_keys = [k for k in MODEL_ORDER if k in boot_all]
    means     = [boot_all[k][metric]['mean']    for k in plot_keys]
    ci_lows   = [boot_all[k][metric]['ci_low']  for k in plot_keys]
    ci_highs  = [boot_all[k][metric]['ci_high'] for k in plot_keys]
    yerr_low  = [m - l for m, l in zip(means, ci_lows)]
    yerr_high = [h - m for m, h in zip(means, ci_highs)]
    x         = np.arange(len(plot_keys))

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x, means,
           yerr=[yerr_low, yerr_high], capsize=8, width=0.5,
           color=[COLORS[k] for k in plot_keys],
           edgecolor='white', linewidth=0.5,
           error_kw=dict(elinewidth=2, ecolor='#222222', capthick=2),
           alpha=0.88, zorder=2)

    # CI range labels
    for xi, mean, lo, hi in zip(x, means, ci_lows, ci_highs):
        ax.text(xi, hi + 0.004, f'{mean:.4f}\n[{lo:.4f}, {hi:.4f}]',
                ha='center', va='bottom', fontsize=8.5, fontweight='bold',
                linespacing=1.4)

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[k] for k in plot_keys], fontsize=11)
    ax.set_ylabel('Test-Set Macro F1', fontsize=11)
    ax.set_ylim(min(ci_lows) - 0.05, max(ci_highs) + 0.08)
    ax.set_title('Held-Out Test Set Performance\n'
                 f'point estimate + 95% bootstrap CI  '
                 f'(n=1000 resamples, {boot_all[plot_keys[0]][metric]["n_boot"]} '
                 f'neurons)',
                 fontsize=11, fontweight='bold', pad=10)
    ax.grid(True, alpha=0.25, axis='y', zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    path = os.path.join(out_dir, 'bootstrap_ci.png')
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"\n  Bootstrap CI plot : {path}")

    # Print paper-ready sentence
    print("\n  Paper-ready CI summary (Macro F1):")
    for k in plot_keys:
        b = boot_all[k][metric]
        print(f"    {MODEL_LABELS[k]:<20s}: {b['mean']:.4f}  "
              f"[{b['ci_low']:.4f}, {b['ci_high']:.4f}]")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--log',         default=None,
                   help='Path to SLURM log file (for fold F1 parsing)')
    p.add_argument('--results-dir', default=os.path.expanduser('~/Desktop/shape_pos_5CV_40epochs'),
                   help='Folder with *_test_metrics.txt and *_confusion_matrix.npy files')
    p.add_argument('--top-n',       type=int, default=15,
                   help='Number of top confused pairs to report')
    args = p.parse_args()

    out_dir = args.results_dir
    os.makedirs(out_dir, exist_ok=True)

    # ── 1. Statistical test (needs log file) ─────────────────────────────────
    log_path = args.log
    if log_path is None:
        # Check if log is inside the results dir
        candidates = [f for f in os.listdir(out_dir) if f.endswith('.log')]
        if candidates:
            log_path = os.path.join(out_dir, candidates[0])
            print(f"[auto] Found log: {log_path}")

    if log_path and os.path.exists(log_path):
        fold_f1 = parse_fold_f1(log_path)
        if fold_f1:
            run_stats(fold_f1, out_dir)
        else:
            print("[warn] No complete fold F1 scores found in log.")
    else:
        print("[skip] No log file found — skipping statistical tests.")
        print("       Pass --log path/to/np_syn_cv_JOBID.log to enable.\n")

    # ── 2. Bootstrap CI plot (needs bootstrap_ci.json) ───────────────────────
    boot_path = os.path.join(out_dir, 'bootstrap_ci.json')
    if os.path.exists(boot_path):
        import json as _json
        boot_all = _json.load(open(boot_path))
        plot_bootstrap_ci(boot_all, out_dir)
    else:
        print("\n[skip] bootstrap_ci.json not found — will be available after next training run.")

    # ── 3. Top confused pairs (needs .npy confusion matrix) ───────────────────
    print("\n" + "=" * 65)
    print("TOP CONFUSED PAIRS")
    print("=" * 65)
    found_any = False
    for model_type in ['shape_only', 'pos_only', 'shape_pos']:
        cm_path   = os.path.join(out_dir, f'{model_type}_confusion_matrix.npy')
        meta_path = os.path.join(out_dir, 'class_names.json')
        if os.path.exists(cm_path) and os.path.exists(meta_path):
            cm           = np.load(cm_path)
            class_names  = json.load(open(meta_path))
            top_confused_pairs(cm, class_names, model_type, out_dir, args.top_n)
            found_any = True
        else:
            print(f"  [skip] {model_type}: no .npy confusion matrix found.")

    if not found_any:
        print("\n  Confusion matrix data not yet saved as .npy files.")
        print("  This will be available after the NEXT training run")
        print("  (train_optic_lobe_cv.py now saves them automatically).")

    print("\nDone.")


if __name__ == '__main__':
    main()
