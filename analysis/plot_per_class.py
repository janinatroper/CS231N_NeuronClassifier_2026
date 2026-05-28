"""
Parse *_test_metrics.txt files and plot per-class precision, recall, F1
compared across models.

Usage:
    python plot_per_class.py --results-dir ~/Desktop/shape_pos_results/
"""
import re
import os
import argparse
import numpy as np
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

# ── Parse one test_metrics.txt ────────────────────────────────────────────────

def parse_metrics_txt(path):
    per_class = {}
    in_report = False
    with open(path) as f:
        for line in f:
            if 'PER-CLASS METRICS' in line:
                in_report = True
                continue
            if not in_report:
                continue
            # skip header and summary rows
            if re.match(r'\s*(precision|accuracy|macro avg|weighted avg|=+)\s', line):
                continue
            m = re.match(
                r'\s*(\S+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)', line)
            if m:
                cls, prec, rec, f1, sup = m.groups()
                per_class[cls] = {
                    'precision': float(prec),
                    'recall':    float(rec),
                    'f1':        float(f1),
                    'support':   int(sup),
                }
    return per_class

# ── Load all models ───────────────────────────────────────────────────────────

def load_all(results_dir):
    models = {}
    for model_key in ['shape_only', 'pos_only', 'shape_pos']:
        path = os.path.join(results_dir, f'{model_key}_test_metrics.txt')
        if os.path.exists(path):
            models[model_key] = parse_metrics_txt(path)
            print(f"Loaded {model_key}: {len(models[model_key])} classes")
        else:
            print(f"[skip] {path} not found")
    return models

# ── Plot 1: sorted F1 per class, all models overlaid ─────────────────────────

def plot_f1_comparison(models, out_dir):
    # Use shape_only class order as reference (sorted by its F1)
    ref_key   = next(iter(models))
    ref       = models[ref_key]
    classes   = sorted(ref.keys(), key=lambda c: ref[c]['f1'])

    y = np.arange(len(classes))
    n = len(models)
    bar_h = 0.8 / n

    fig, ax = plt.subplots(figsize=(14, max(8, len(classes) * 0.32)))
    for i, (model_key, per_class) in enumerate(models.items()):
        f1s    = [per_class.get(c, {}).get('f1', 0) for c in classes]
        offset = (i - n / 2 + 0.5) * bar_h
        ax.barh(y + offset, f1s, height=bar_h,
                color=MODEL_COLORS[model_key],
                label=MODEL_LABELS[model_key], alpha=0.85)

    ax.set_yticks(y)
    ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel('F1 Score')
    ax.set_xlim(0, 1.05)
    ax.set_title('Per-Class F1 — All Models (sorted by Shape Only F1)', fontsize=11)
    ax.axvline(0.8, color='gray', linestyle='--', alpha=0.4, linewidth=0.8)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.2, axis='x')
    plt.tight_layout()
    path = os.path.join(out_dir, 'per_class_f1_all_models.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")

# ── Plot 2: precision / recall / F1 per class for each model ─────────────────

def plot_prec_rec_f1(model_key, per_class, out_dir):
    classes = sorted(per_class.keys(), key=lambda c: per_class[c]['f1'])
    precs   = [per_class[c]['precision'] for c in classes]
    recs    = [per_class[c]['recall']    for c in classes]
    f1s     = [per_class[c]['f1']        for c in classes]
    y       = np.arange(len(classes))

    fig, ax = plt.subplots(figsize=(14, max(8, len(classes) * 0.32)))
    ax.barh(y - 0.25, precs, height=0.25, label='Precision',  color='steelblue',      alpha=0.85)
    ax.barh(y,         recs,  height=0.25, label='Recall',     color='tomato',         alpha=0.85)
    ax.barh(y + 0.25,  f1s,   height=0.25, label='F1',         color='mediumseagreen', alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel('Score')
    ax.set_xlim(0, 1.05)
    ax.set_title(f'{MODEL_LABELS.get(model_key, model_key)} — Per-Class Precision / Recall / F1', fontsize=11)
    ax.axvline(0.8, color='gray', linestyle='--', alpha=0.4, linewidth=0.8)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.2, axis='x')
    plt.tight_layout()
    path = os.path.join(out_dir, f'{model_key}_per_class_prec_rec_f1.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")

# ── Table output ─────────────────────────────────────────────────────────────

def save_tables(models, out_dir):
    """Save a CSV and a pretty-printed text table of P/R/F1 per class per model."""
    # Collect all class names across all models
    all_classes = sorted(set(c for m in models.values() for c in m.keys()))
    model_keys  = list(models.keys())

    # ── CSV ──────────────────────────────────────────────────────────────────
    csv_path = os.path.join(out_dir, 'per_class_metrics_table.csv')
    with open(csv_path, 'w') as f:
        # Header
        header = ['class']
        for mk in model_keys:
            header += [f'{mk}_precision', f'{mk}_recall', f'{mk}_f1']
        header += ['support']
        f.write(','.join(header) + '\n')

        for cls in all_classes:
            row = [cls]
            sup = 0
            for mk in model_keys:
                d = models[mk].get(cls, {})
                row += [f"{d.get('precision', 0):.4f}",
                        f"{d.get('recall',    0):.4f}",
                        f"{d.get('f1',        0):.4f}"]
                if d.get('support', 0):
                    sup = d['support']
            row.append(str(sup))
            f.write(','.join(row) + '\n')
    print(f"Saved: {csv_path}")

    # ── Text table ────────────────────────────────────────────────────────────
    txt_path = os.path.join(out_dir, 'per_class_metrics_table.txt')
    col_w = 10
    with open(txt_path, 'w') as f:
        # Header
        f.write(f"{'Class':<22}")
        for mk in model_keys:
            label = mk.replace('_', '+') if mk == 'shape_pos' else mk.replace('_', ' ')
            f.write(f"  {label.center(col_w*3 + 4)}")
        f.write(f"  {'Support':>8}\n")

        f.write(f"{'':22}")
        for mk in model_keys:
            f.write(f"  {'Prec':>{col_w}} {'Rec':>{col_w}} {'F1':>{col_w}}  ")
        f.write("\n")
        f.write("-" * (22 + len(model_keys) * (col_w * 3 + 6) + 10) + "\n")

        for cls in all_classes:
            f.write(f"  {cls:<20}")
            sup = 0
            for mk in model_keys:
                d = models[mk].get(cls, {})
                f.write(f"  {d.get('precision', 0):>{col_w}.4f}"
                        f" {d.get('recall',    0):>{col_w}.4f}"
                        f" {d.get('f1',        0):>{col_w}.4f}  ")
                if d.get('support', 0):
                    sup = d['support']
            f.write(f"  {sup:>8}\n")

        # Summary row
        f.write("-" * (22 + len(model_keys) * (col_w * 3 + 6) + 10) + "\n")
        f.write(f"  {'MEAN':<20}")
        for mk in model_keys:
            vals = models[mk]
            mp = np.mean([v['precision'] for v in vals.values()])
            mr = np.mean([v['recall']    for v in vals.values()])
            mf = np.mean([v['f1']        for v in vals.values()])
            f.write(f"  {mp:>{col_w}.4f} {mr:>{col_w}.4f} {mf:>{col_w}.4f}  ")
        f.write("\n")

    print(f"Saved: {txt_path}")

    # Print summary to terminal
    print(f"\n{'Class':<22}", end="")
    for mk in model_keys:
        print(f"  {'F1 ('+mk+')':>18}", end="")
    print(f"  {'Support':>9}")
    print("-" * (22 + len(model_keys) * 20 + 11))
    for cls in all_classes:
        print(f"  {cls:<20}", end="")
        sup = 0
        for mk in model_keys:
            d = models[mk].get(cls, {})
            print(f"  {d.get('f1', 0):>18.4f}", end="")
            if d.get('support', 0):
                sup = d['support']
        print(f"  {sup:>9}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results-dir', default=os.path.expanduser('~/Desktop/shape_pos_5CV_40epochs'),
                   help='Folder containing *_test_metrics.txt files')
    p.add_argument('--out-dir',     default=None, help='Output folder (default: same as results-dir)')
    args = p.parse_args()

    out_dir = args.out_dir or args.results_dir
    os.makedirs(out_dir, exist_ok=True)

    models = load_all(args.results_dir)
    if not models:
        print("No test_metrics.txt files found.")
        return

    plot_f1_comparison(models, out_dir)
    for model_key, per_class in models.items():
        plot_prec_rec_f1(model_key, per_class, out_dir)
    save_tables(models, out_dir)

    print("\nDone.")

if __name__ == '__main__':
    main()
