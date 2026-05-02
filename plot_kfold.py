import json
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

log_path = sys.argv[1] if len(sys.argv) > 1 else 'kfold_results.json'

with open(log_path) as f:
    data = json.load(f)

import os
out_dir = os.path.dirname(os.path.abspath(log_path))
def out(name):
    return os.path.join(out_dir, name)

folds = data['folds']
k = len(folds)
test_metrics = data['test_metrics']
colors = cm.tab10(np.linspace(0, 0.5, k))

# ── 1. Per-fold training curves ───────────────────────────────────────────────
fig, axes = plt.subplots(k, 3, figsize=(15, 3 * k))
fig.suptitle('Per-Fold Training Curves', fontsize=14, fontweight='bold')

for i, fold in enumerate(folds):
    h = fold['history']
    epochs     = [e['epoch']       for e in h]
    train_loss = [e['train_loss']  for e in h]
    val_loss   = [e['val_loss']    for e in h]
    val_f1     = [e['val_f1']      for e in h]
    val_bal    = [e['val_bal_acc'] for e in h]
    lrs        = [e['lr']          for e in h]

    ax = axes[i]
    ax[0].plot(epochs, train_loss, label='Train', color='steelblue', marker='o', markersize=3)
    ax[0].plot(epochs, val_loss,   label='Val',   color='tomato',    marker='o', markersize=3)
    ax[0].set_title(f'Fold {i+1} — Loss')
    ax[0].set_ylabel('Loss')
    ax[0].legend(fontsize=8)
    ax[0].grid(True, alpha=0.3)

    ax[1].plot(epochs, val_f1,  label='Macro F1',    color='mediumseagreen', marker='o', markersize=3)
    ax[1].plot(epochs, val_bal, label='Balanced Acc', color='mediumpurple',  marker='o', markersize=3, linestyle='--')
    ax[1].axhline(max(val_f1), color='mediumseagreen', linestyle=':', alpha=0.5)
    ax[1].set_title(f'Fold {i+1} — F1 & Balanced Acc')
    ax[1].set_ylabel('Score')
    ax[1].set_ylim(0, 1)
    ax[1].legend(fontsize=8)
    ax[1].grid(True, alpha=0.3)

    ax[2].plot(epochs, lrs, color='darkorange', marker='o', markersize=3)
    ax[2].set_title(f'Fold {i+1} — Learning Rate')
    ax[2].set_ylabel('LR')
    ax[2].set_xlabel('Epoch')
    ax[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(out('kfold_per_fold_curves.png'), dpi=150, bbox_inches='tight')
print(f"Saved: {out('kfold_per_fold_curves.png')}")
plt.close()

# ── 2. Overlapping curves across folds ────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('All Folds Overlaid', fontsize=14, fontweight='bold')

for i, fold in enumerate(folds):
    h = fold['history']
    epochs     = [e['epoch']      for e in h]
    val_loss   = [e['val_loss']   for e in h]
    val_f1     = [e['val_f1']     for e in h]
    val_bal    = [e['val_bal_acc']for e in h]
    label = f'Fold {i+1}'
    c = colors[i]

    axes[0].plot(epochs, val_loss, label=label, color=c, marker='o', markersize=3)
    axes[1].plot(epochs, val_f1,   label=label, color=c, marker='o', markersize=3)
    axes[2].plot(epochs, val_bal,  label=label, color=c, marker='o', markersize=3)

axes[0].set_title('Val Loss — All Folds')
axes[0].set_ylabel('Loss')
axes[0].set_xlabel('Epoch')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].set_title('Val Macro F1 — All Folds')
axes[1].set_ylabel('F1')
axes[1].set_xlabel('Epoch')
axes[1].set_ylim(0, 1)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

axes[2].set_title('Val Balanced Accuracy — All Folds')
axes[2].set_ylabel('Balanced Acc')
axes[2].set_xlabel('Epoch')
axes[2].set_ylim(0, 1)
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(out('kfold_overlaid_curves.png'), dpi=150, bbox_inches='tight')
print(f"Saved: {out('kfold_overlaid_curves.png')}")
plt.close()

# ── 3. Cross-fold summary bar chart ───────────────────────────────────────────
metrics_to_plot = ['accuracy', 'balanced_accuracy', 'macro_f1', 'weighted_f1', 'auc_roc']
metric_labels   = ['Accuracy', 'Balanced\nAccuracy', 'Macro F1', 'Weighted\nF1', 'AUC-ROC']

fold_vals = {m: [fold['metrics'][m] for fold in folds] for m in metrics_to_plot}
means = [np.mean(fold_vals[m]) for m in metrics_to_plot]
stds  = [np.std( fold_vals[m]) for m in metrics_to_plot]

fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(metrics_to_plot))
bars = ax.bar(x, means, yerr=stds, capsize=5, color='steelblue', alpha=0.8, width=0.5)
ax.scatter(np.repeat(x, k).reshape(len(metrics_to_plot), k).T.flatten(),
           [fold_vals[m][i] for i in range(k) for m in metrics_to_plot],
           color='black', zorder=5, s=20, alpha=0.6)
ax.set_xticks(x)
ax.set_xticklabels(metric_labels)
ax.set_ylim(0.6, 1.05)
ax.set_ylabel('Score')
ax.set_title('Cross-Fold Summary (mean ± std, individual folds shown)')
ax.axhline(1.0, color='gray', linestyle='--', alpha=0.3)
for bar, mean, std in zip(bars, means, stds):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.005,
            f'{mean:.3f}', ha='center', va='bottom', fontsize=9)
ax.grid(True, alpha=0.2, axis='y')
plt.tight_layout()
plt.savefig(out('kfold_summary_bar.png'), dpi=150, bbox_inches='tight')
print(f"Saved: {out('kfold_summary_bar.png')}")
plt.close()

# ── 4. Per-class F1 bar chart ─────────────────────────────────────────────────
per_class = test_metrics.get('per_class')
if per_class is None:
    print("Skipping per-class and confusion matrix plots (re-run kfold to get updated JSON)")
    sys.exit(0)
classes = [c for c in per_class if c not in ('accuracy', 'macro avg', 'weighted avg')]
class_f1 = [per_class[c]['f1-score'] for c in classes]
class_prec = [per_class[c]['precision'] for c in classes]
class_rec  = [per_class[c]['recall']    for c in classes]

sort_idx = np.argsort(class_f1)
classes    = [classes[i]    for i in sort_idx]
class_f1   = [class_f1[i]   for i in sort_idx]
class_prec = [class_prec[i] for i in sort_idx]
class_rec  = [class_rec[i]  for i in sort_idx]

fig, ax = plt.subplots(figsize=(14, 10))
y = np.arange(len(classes))
ax.barh(y - 0.25, class_prec, height=0.25, label='Precision', color='steelblue',  alpha=0.8)
ax.barh(y,        class_rec,  height=0.25, label='Recall',    color='tomato',     alpha=0.8)
ax.barh(y + 0.25, class_f1,   height=0.25, label='F1',        color='mediumseagreen', alpha=0.8)
ax.set_yticks(y)
ax.set_yticklabels(classes, fontsize=8)
ax.set_xlabel('Score')
ax.set_title('Per-Class Precision / Recall / F1 (Test Set, sorted by F1)')
ax.axvline(0.7, color='gray', linestyle='--', alpha=0.4, label='0.70 threshold')
ax.legend()
ax.set_xlim(0, 1.05)
ax.grid(True, alpha=0.2, axis='x')
plt.tight_layout()
plt.savefig(out('kfold_per_class_metrics.png'), dpi=150, bbox_inches='tight')
print(f"Saved: {out('kfold_per_class_metrics.png')}")
plt.close()

# ── 5. Confusion matrix ───────────────────────────────────────────────────────
cm_data = np.array(test_metrics['confusion_matrix'])
fig, ax = plt.subplots(figsize=(18, 16))
im = ax.imshow(cm_data, cmap='Blues')
plt.colorbar(im, ax=ax, fraction=0.03)
all_labels = list(per_class.keys())
all_labels = [l for l in all_labels if l not in ('accuracy', 'macro avg', 'weighted avg')]
ax.set_xticks(range(len(all_labels)))
ax.set_yticks(range(len(all_labels)))
ax.set_xticklabels(all_labels, rotation=90, fontsize=7)
ax.set_yticklabels(all_labels, fontsize=7)
ax.set_xlabel('Predicted')
ax.set_ylabel('True')
ax.set_title('Confusion Matrix — Test Set')
plt.tight_layout()
plt.savefig(out('kfold_confusion_matrix.png'), dpi=150, bbox_inches='tight')
print(f"Saved: {out('kfold_confusion_matrix.png')}")
plt.close()

print(f"\nAll plots saved to: {out_dir}")
print("  kfold_per_fold_curves.png   — training curves for each fold")
print("  kfold_overlaid_curves.png   — all folds overlaid")
print("  kfold_summary_bar.png       — cross-fold metric summary")
print("  kfold_per_class_metrics.png — per-class precision/recall/F1")
print("  kfold_confusion_matrix.png  — confusion matrix")
