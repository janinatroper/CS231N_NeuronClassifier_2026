import json
import matplotlib.pyplot as plt
import sys

log_path = sys.argv[1] if len(sys.argv) > 1 else 'training_log.json'

with open(log_path) as f:
    history = json.load(f)

epochs     = [d['epoch']       for d in history]
train_loss = [d['train_loss']  for d in history]
val_loss   = [d['val_loss']    for d in history]
val_f1     = [d['val_f1']      for d in history]
val_bal    = [d['val_bal_acc'] for d in history]
lrs        = [d['lr']          for d in history]

fig, axes = plt.subplots(3, 1, figsize=(10, 12))
fig.suptitle('Neuron Classifier Training', fontsize=14, fontweight='bold')

# Loss
axes[0].plot(epochs, train_loss, label='Train Loss', color='steelblue', marker='o', markersize=3)
axes[0].plot(epochs, val_loss,   label='Val Loss',   color='tomato',    marker='o', markersize=3)
axes[0].set_ylabel('Loss')
axes[0].set_title('Train vs Validation Loss')
axes[0].legend()
axes[0].grid(True, alpha=0.3)
axes[0].set_yscale('log')

# F1 and Balanced Accuracy
axes[1].plot(epochs, val_f1,  label='Val F1',           color='mediumseagreen', marker='o', markersize=3)
axes[1].plot(epochs, val_bal, label='Val Balanced Acc', color='mediumpurple',   marker='o', markersize=3, linestyle='--')
axes[1].axhline(y=max(val_f1), color='mediumseagreen', linestyle=':', alpha=0.5, label=f'Best F1: {max(val_f1):.4f}')
axes[1].set_ylabel('Score')
axes[1].set_title('Validation F1 and Balanced Accuracy')
axes[1].legend()
axes[1].grid(True, alpha=0.3)
axes[1].set_ylim(0, 1)

# Learning Rate
axes[2].plot(epochs, lrs, color='darkorange', marker='o', markersize=3)
axes[2].set_ylabel('Learning Rate')
axes[2].set_xlabel('Epoch')
axes[2].set_title('Learning Rate Schedule (Cosine Annealing)')
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
print(f"Saved to training_curves.png  (best val F1: {max(val_f1):.4f} at epoch {epochs[val_f1.index(max(val_f1))]})")
