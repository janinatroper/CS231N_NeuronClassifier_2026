# plots.py — figure generation functions called after training

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import confusion_matrix


# normalized confusion matrix — rows = true class, columns = predicted
def save_confusion_matrix(targets, preds, class_names, save_path, title=""):
    cm      = confusion_matrix(targets, preds, labels=list(range(len(class_names))))
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
    n       = len(class_names)
    fig_sz  = max(12, n * 0.45)

    fig, ax = plt.subplots(figsize=(fig_sz, fig_sz * 0.85))
    im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues', vmin=0, vmax=100)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='% of true class')

    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=90, fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('True', fontsize=11)
    if title:
        ax.set_title(title, fontsize=11)

    for i in range(n):
        for j in range(n):
            if cm[i, j] > 0:
                ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=6,
                        color='white' if cm_norm[i, j] > 50 else 'black')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# per-class F1 bar chart sorted by score, with a second version colored by training count
def save_per_class_f1(report_dict, class_names, train_counts, out_dir, model_type):
    skips   = {'accuracy', 'macro avg', 'weighted avg'}
    classes = [c for c in class_names if c not in skips and c in report_dict]
    f1s     = np.array([report_dict[c]['f1-score'] for c in classes])
    counts  = np.array([train_counts.get(c, 0) for c in classes])

    order   = np.argsort(f1s)
    classes = [classes[i] for i in order]
    f1s     = f1s[order]
    counts  = counts[order]

    # plot 1: sorted by F1
    fig, ax = plt.subplots(figsize=(14, max(6, len(classes) * 0.28)))
    y = np.arange(len(classes))
    ax.barh(y, f1s, color='steelblue', alpha=0.8)
    ax.axvline(np.mean(f1s), color='tomato', linestyle='--', linewidth=1.2,
               label=f'Mean F1 = {np.mean(f1s):.3f}')
    ax.set_yticks(y); ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel('F1 Score'); ax.set_xlim(0, 1.05)
    ax.set_title(f'{model_type} — Per-Class F1 (Test Set, sorted)', fontsize=11)
    ax.legend(); ax.grid(True, alpha=0.2, axis='x')
    plt.tight_layout()
    path1 = os.path.join(out_dir, f'{model_type}_per_class_f1.png')
    plt.savefig(path1, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Per-class F1      : {path1}")

    # plot 2: same bars colored by training sample count
    norm   = plt.Normalize(vmin=counts.min(), vmax=counts.max())
    cmap   = plt.cm.YlOrRd
    colors = cmap(norm(counts))

    fig, ax = plt.subplots(figsize=(14, max(6, len(classes) * 0.28)))
    ax.barh(y, f1s, color=colors, alpha=0.9)
    ax.axvline(np.mean(f1s), color='black', linestyle='--', linewidth=1.2,
               label=f'Mean F1 = {np.mean(f1s):.3f}')
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label='Training samples per class')
    ax.set_yticks(y); ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel('F1 Score'); ax.set_xlim(0, 1.05)
    ax.set_title(f'{model_type} — Per-Class F1 Colored by Training Count', fontsize=11)
    ax.legend(); ax.grid(True, alpha=0.2, axis='x')
    plt.tight_layout()
    path2 = os.path.join(out_dir, f'{model_type}_per_class_f1_by_count.png')
    plt.savefig(path2, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  F1 by train count : {path2}")


# delta F1 bar chart: how much does adding position help each cell type?
def save_delta_f1_plot(report_dict_shape, report_dict_pos, out_dir):
    skip     = {'accuracy', 'macro avg', 'weighted avg', 'micro avg', 'samples avg'}
    f1_shape = {k: v['f1-score'] for k, v in report_dict_shape.items()
                if k not in skip and isinstance(v, dict)}
    f1_pos   = {k: v['f1-score'] for k, v in report_dict_pos.items()
                if k not in skip and isinstance(v, dict)}

    common = sorted(set(f1_shape) & set(f1_pos))
    if not common:
        print("  [delta F1] no common classes found — skipping")
        return

    deltas     = {c: f1_pos[c] - f1_shape[c] for c in common}
    sorted_cls = sorted(deltas, key=lambda c: deltas[c])
    delta_vals = [deltas[c] for c in sorted_cls]
    n          = len(sorted_cls)

    fig, ax = plt.subplots(figsize=(10, max(8, n * 0.32)))

    colors = ['#d73027' if d < 0 else '#4393c3' if d < 0.05 else '#2166ac'
              for d in delta_vals]
    bars = ax.barh(range(n), delta_vals, color=colors,
                   edgecolor='white', linewidth=0.4, height=0.75)

    for i, (bar, val) in enumerate(zip(bars, delta_vals)):
        x_pos = val + (0.002 if val >= 0 else -0.002)
        ha    = 'left' if val >= 0 else 'right'
        ax.text(x_pos, i, f'{val:+.3f}', va='center', ha=ha, fontsize=7.5)

    ax.set_yticks(range(n))
    ax.set_yticklabels(sorted_cls, fontsize=9)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Delta F1  (shape+position - shape only)', fontsize=12)
    ax.set_title('Per-class F1 improvement from adding synapse position\n'
                 'shape+pos vs shape only  |  neuPrint optic lobe',
                 fontsize=12, fontweight='bold', pad=12)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.set_xlim(min(delta_vals) - 0.08, max(delta_vals) + 0.08)

    pos_patch = mpatches.Patch(color='#2166ac', label='position helps (large)')
    sml_patch = mpatches.Patch(color='#4393c3', label='position helps (small)')
    neg_patch = mpatches.Patch(color='#d73027', label='position hurts')
    ax.legend(handles=[pos_patch, sml_patch, neg_patch], loc='lower right', fontsize=9)

    n_pos  = sum(1 for d in delta_vals if d > 0)
    n_neg  = sum(1 for d in delta_vals if d < 0)
    ax.text(0.01, 0.99,
            f'{n_pos}/{n} types improved  |  {n_neg}/{n} hurt  |  '
            f'mean delta {np.mean(delta_vals):+.3f}',
            transform=ax.transAxes, va='top', ha='left', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    plt.tight_layout()
    out_path = os.path.join(out_dir, 'delta_f1.png')
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  Delta F1 plot     : {out_path}")

    print(f"\n  Top 10 types where position helps most:")
    for c in reversed(sorted_cls[-10:]):
        print(f"    {c:<20s}  {f1_shape[c]:.3f} -> {f1_pos[c]:.3f}  "
              f"(delta {deltas[c]:+.3f})")


# 2x2 grid showing macro F1, acc, bal acc, auc across the 5 folds
def save_cv_plot(all_fold_metrics, model_type, out_dir):
    metrics_to_plot = ['macro_f1', 'acc', 'bal_acc', 'auc_roc']
    n_folds = len(all_fold_metrics)
    folds   = range(1, n_folds + 1)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle(f'5-Fold CV Results — {model_type}', fontsize=13, fontweight='bold')
    colors = ['steelblue', 'mediumseagreen', 'mediumpurple', 'tomato']

    for ax, metric, color in zip(axes.flat, metrics_to_plot, colors):
        vals = [all_fold_metrics[k][metric] for k in range(n_folds)]
        mean, std = np.mean(vals), np.std(vals)
        ax.plot(folds, vals, marker='o', color=color, linewidth=2)
        ax.axhline(mean, color=color, linestyle='--', alpha=0.6,
                   label=f'mean {mean:.4f} +/- {std:.4f}')
        ax.fill_between(folds, mean - std, mean + std, color=color, alpha=0.1)
        ax.set_title(metric.replace('_', ' ').title())
        ax.set_xlabel('Fold'); ax.set_xticks(list(folds))
        ax.set_ylim(0, 1); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(out_dir, f'{model_type}_cv_plot.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  CV plot: {path}")


# bar chart comparing real vs shuffle-label metrics side by side
def save_shuffle_comparison_plot(real_metrics, shuf_metrics, model_type,
                                 num_classes, out_dir):
    metrics   = ['acc', 'macro_f1', 'bal_acc', 'auc_roc']
    labels    = ['Accuracy', 'Macro F1', 'Balanced Acc', 'AUC-ROC\n(macro)']
    real_vals = [real_metrics[m] for m in metrics]
    shuf_vals = [shuf_metrics[m] for m in metrics]
    chance    = 1.0 / num_classes

    x   = np.arange(len(metrics))
    w   = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w/2, real_vals, w, label='Real labels',     color='steelblue', alpha=0.85)
    ax.bar(x + w/2, shuf_vals, w, label='Shuffled labels', color='tomato',    alpha=0.85)
    ax.axhline(chance, color='black', linestyle='--', linewidth=1,
               label=f'Chance (1/{num_classes} = {chance:.3f})')

    for i, (rv, sv) in enumerate(zip(real_vals, shuf_vals)):
        ax.text(i - w/2, rv + 0.01, f'{rv:.3f}', ha='center', va='bottom', fontsize=8)
        ax.text(i + w/2, sv + 0.01, f'{sv:.3f}', ha='center', va='bottom', fontsize=8)

    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Score')
    ax.set_title(f'{model_type} — Real vs Shuffle-Label Control', fontsize=11)
    ax.legend(); ax.grid(True, alpha=0.2, axis='y')
    plt.tight_layout()

    path = os.path.join(out_dir, f'{model_type}_shuffle_comparison.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Shuffle plot      : {path}")
