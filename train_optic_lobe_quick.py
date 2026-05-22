"""
Training + full evaluation for optic lobe neuron classification.
Tests all 3 model variants, saves best checkpoint per model, then evaluates
on the held-out test set with full per-class and aggregate metrics.

Usage:
    python train_optic_lobe_quick.py                          # all 3 models, 2000 neurons, 5 epochs
    python train_optic_lobe_quick.py --limit 500 --epochs 3   # faster smoke test
    python train_optic_lobe_quick.py --model shape_only       # single model
    python train_optic_lobe_quick.py --no-limit --epochs 20   # full dataset

Models:
    shape_only  — 3D CNN, no position
    pos_only    — position (6-dim) → FC only, no shape
    shape_pos   — 3D CNN + 6-dim position (full model)

Outputs (saved to --out-dir, default logs/):
    {model}_best.pt                 — best checkpoint (by val F1)
    {model}_test_metrics.txt        — aggregate + per-class metrics
    {model}_confusion_matrix.png    — confusion matrix heatmap
    summary.txt                     — comparison table of all models
"""
import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (f1_score, balanced_accuracy_score, accuracy_score,
                              precision_score, recall_score,
                              classification_report, confusion_matrix)
from tqdm import tqdm

from dataset_optic_lobe import prepare_optic_lobe_data
from model import Neuron3DCNN as ShapeOnlyModel
from model_pos import Neuron3DCNN as ShapePosModel


# ── Position-only baseline ────────────────────────────────────────────────────

class PosOnlyModel(nn.Module):
    """Simple MLP that classifies from 6-dim position alone."""
    def __init__(self, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6,  64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )
    def forward(self, pos):
        return self.net(pos)


# ── Training helpers ──────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, model_type, train=True):
    model.train() if train else model.eval()
    total_loss, preds_all, targets_all = 0.0, [], []

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for voxels, pos, labels in tqdm(loader, leave=False,
                                        desc="train" if train else "val  "):
            voxels  = voxels.to(device)
            pos     = pos.to(device)
            labels  = labels.to(device)

            if model_type == "shape_only":
                out = model(voxels)
            elif model_type == "pos_only":
                out = model(pos)
            else:  # shape_pos
                out = model(voxels, pos)

            loss = criterion(out, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += loss.item()
            preds_all.extend(torch.argmax(out, 1).cpu().numpy())
            targets_all.extend(labels.cpu().numpy())

    f1  = f1_score(targets_all, preds_all, average='macro', zero_division=0)
    bal = balanced_accuracy_score(targets_all, preds_all)
    return total_loss / len(loader), f1, bal, preds_all, targets_all


# ── Confusion matrix plot ─────────────────────────────────────────────────────

def save_confusion_matrix(targets, preds, class_names, save_path):
    cm = confusion_matrix(targets, preds)
    # Normalize to percentages per true class
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    n = len(class_names)
    fig_size = max(12, n * 0.45)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))

    im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues', vmin=0, vmax=100)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='% of true class')

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=90, fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('True', fontsize=11)

    # Annotate cells with count (not %) to keep it readable
    thresh = 50
    for i in range(n):
        for j in range(n):
            if cm[i, j] > 0:
                ax.text(j, i, str(cm[i, j]),
                        ha='center', va='center', fontsize=6,
                        color='white' if cm_norm[i, j] > thresh else 'black')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ── Full test evaluation ──────────────────────────────────────────────────────

def evaluate_test(model, loader, device, model_type, class_names, out_dir, tag, criterion):
    model.eval()
    preds_all, targets_all = [], []
    total_loss = 0.0

    with torch.no_grad():
        for voxels, pos, labels in tqdm(loader, leave=False, desc="test "):
            voxels = voxels.to(device)
            pos    = pos.to(device)
            labels_dev = labels.to(device)

            if model_type == "shape_only":
                out = model(voxels)
            elif model_type == "pos_only":
                out = model(pos)
            else:
                out = model(voxels, pos)

            total_loss += criterion(out, labels_dev).item()
            preds_all.extend(torch.argmax(out, 1).cpu().numpy())
            targets_all.extend(labels.numpy())

    test_loss = total_loss / len(loader)

    # ── Aggregate metrics ─────────────────────────────────────────────────────
    acc      = accuracy_score(targets_all, preds_all)
    macro_f1 = f1_score(targets_all, preds_all, average='macro',    zero_division=0)
    micro_f1 = f1_score(targets_all, preds_all, average='micro',    zero_division=0)
    w_f1     = f1_score(targets_all, preds_all, average='weighted', zero_division=0)
    bal_acc  = balanced_accuracy_score(targets_all, preds_all)
    macro_p  = precision_score(targets_all, preds_all, average='macro',    zero_division=0)
    macro_r  = recall_score(targets_all,    preds_all, average='macro',    zero_division=0)

    # ── Per-class report ──────────────────────────────────────────────────────
    report = classification_report(targets_all, preds_all,
                                   target_names=class_names,
                                   zero_division=0, digits=4)

    # ── Save metrics text ─────────────────────────────────────────────────────
    metrics_path = os.path.join(out_dir, f"{tag}_test_metrics.txt")
    with open(metrics_path, 'w') as f:
        f.write(f"Model: {tag}\n")
        f.write("=" * 60 + "\n")
        f.write("AGGREGATE METRICS (test set)\n")
        f.write("=" * 60 + "\n")
        f.write(f"  Test Loss         : {test_loss:.4f}\n")
        f.write(f"  Accuracy          : {acc:.4f}\n")
        f.write(f"  Balanced Accuracy : {bal_acc:.4f}\n")
        f.write(f"  Macro  F1         : {macro_f1:.4f}\n")
        f.write(f"  Micro  F1         : {micro_f1:.4f}\n")
        f.write(f"  Weighted F1       : {w_f1:.4f}\n")
        f.write(f"  Macro  Precision  : {macro_p:.4f}\n")
        f.write(f"  Macro  Recall     : {macro_r:.4f}\n")
        f.write("\n" + "=" * 60 + "\n")
        f.write("PER-CLASS METRICS\n")
        f.write("=" * 60 + "\n")
        f.write(report)

    print(f"\n  ── Test results ({tag}) ──────────────────────────────")
    print(f"  Test Loss         : {test_loss:.4f}")
    print(f"  Accuracy          : {acc:.4f}")
    print(f"  Balanced Accuracy : {bal_acc:.4f}")
    print(f"  Macro F1          : {macro_f1:.4f}  |  Weighted F1: {w_f1:.4f}")
    print(f"  Macro Precision   : {macro_p:.4f}  |  Macro Recall: {macro_r:.4f}")
    print(f"  Full report saved : {metrics_path}")

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm_path = os.path.join(out_dir, f"{tag}_confusion_matrix.png")
    save_confusion_matrix(targets_all, preds_all, class_names, cm_path)
    print(f"  Confusion matrix  : {cm_path}")

    return {"test_loss": test_loss, "acc": acc, "bal_acc": bal_acc,
            "macro_f1": macro_f1, "weighted_f1": w_f1,
            "macro_p": macro_p, "macro_r": macro_r}


# ── Training curve plot ───────────────────────────────────────────────────────

def save_training_curves(history, model_type, out_dir):
    """
    Saves a 3-panel plot: Val Loss | Val Macro F1 | Val Balanced Accuracy.
    Best and mean values are annotated on each panel.
    """
    epochs   = [h['epoch']    for h in history]
    tr_loss  = [h['tr_loss']  for h in history]
    vl_loss  = [h['vl_loss']  for h in history]
    vl_f1    = [h['vl_f1']    for h in history]
    vl_bal   = [h['vl_bal']   for h in history]

    best_loss_ep  = epochs[vl_loss.index(min(vl_loss))]
    best_f1_ep    = epochs[vl_f1.index(max(vl_f1))]
    best_bal_ep   = epochs[vl_bal.index(max(vl_bal))]

    fig, axes = plt.subplots(3, 1, figsize=(10, 12))
    fig.suptitle(f'Training Curves — {model_type}', fontsize=14, fontweight='bold')

    # ── Panel 1: Loss ─────────────────────────────────────────────────────────
    axes[0].plot(epochs, tr_loss, label='Train Loss', color='steelblue',
                 marker='o', markersize=3)
    axes[0].plot(epochs, vl_loss, label='Val Loss',   color='tomato',
                 marker='o', markersize=3)
    axes[0].axvline(best_loss_ep, color='tomato', linestyle=':', alpha=0.6)
    axes[0].annotate(f'best {min(vl_loss):.4f}\n(ep {best_loss_ep})',
                     xy=(best_loss_ep, min(vl_loss)),
                     xytext=(best_loss_ep + 0.5, min(vl_loss) * 1.05),
                     fontsize=8, color='tomato')
    axes[0].text(0.98, 0.95, f'mean val loss: {np.mean(vl_loss):.4f}',
                 transform=axes[0].transAxes, ha='right', va='top',
                 fontsize=8, color='tomato')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Train vs Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # ── Panel 2: Val Macro F1 ─────────────────────────────────────────────────
    axes[1].plot(epochs, vl_f1, label='Val Macro F1', color='mediumseagreen',
                 marker='o', markersize=3)
    axes[1].axhline(max(vl_f1), color='mediumseagreen', linestyle=':', alpha=0.6)
    axes[1].axvline(best_f1_ep, color='mediumseagreen', linestyle=':', alpha=0.6)
    axes[1].annotate(f'best {max(vl_f1):.4f}\n(ep {best_f1_ep})',
                     xy=(best_f1_ep, max(vl_f1)),
                     xytext=(best_f1_ep + 0.5, max(vl_f1) - 0.04),
                     fontsize=8, color='mediumseagreen')
    axes[1].text(0.98, 0.05, f'mean val F1: {np.mean(vl_f1):.4f}',
                 transform=axes[1].transAxes, ha='right', va='bottom',
                 fontsize=8, color='mediumseagreen')
    axes[1].set_ylabel('Macro F1')
    axes[1].set_title('Validation Macro F1')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(0, 1)

    # ── Panel 3: Val Balanced Accuracy ────────────────────────────────────────
    axes[2].plot(epochs, vl_bal, label='Val Balanced Acc', color='mediumpurple',
                 marker='o', markersize=3, linestyle='--')
    axes[2].axhline(max(vl_bal), color='mediumpurple', linestyle=':', alpha=0.6)
    axes[2].axvline(best_bal_ep, color='mediumpurple', linestyle=':', alpha=0.6)
    axes[2].annotate(f'best {max(vl_bal):.4f}\n(ep {best_bal_ep})',
                     xy=(best_bal_ep, max(vl_bal)),
                     xytext=(best_bal_ep + 0.5, max(vl_bal) - 0.04),
                     fontsize=8, color='mediumpurple')
    axes[2].text(0.98, 0.05, f'mean bal acc: {np.mean(vl_bal):.4f}',
                 transform=axes[2].transAxes, ha='right', va='bottom',
                 fontsize=8, color='mediumpurple')
    axes[2].set_ylabel('Balanced Accuracy')
    axes[2].set_xlabel('Epoch')
    axes[2].set_title('Validation Balanced Accuracy')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    axes[2].set_ylim(0, 1)

    plt.tight_layout()
    save_path = os.path.join(out_dir, f"{model_type}_training_curves.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Training curves   : {save_path}")


# ── Overlapping comparison plot ───────────────────────────────────────────────

def save_comparison_plot(all_histories, out_dir):
    """
    Overlays all models on the same 3-panel plot:
    Val Loss | Val Macro F1 | Val Balanced Accuracy.
    Best value for each model is annotated in the legend.
    """
    colors = {
        'shape_only': 'steelblue',
        'pos_only':   'tomato',
        'shape_pos':  'mediumseagreen',
    }

    fig, axes = plt.subplots(3, 1, figsize=(10, 12))
    fig.suptitle('Model Comparison — All Variants', fontsize=14, fontweight='bold')

    for model_type, history in all_histories.items():
        epochs  = [h['epoch']   for h in history]
        vl_loss = [h['vl_loss'] for h in history]
        vl_f1   = [h['vl_f1']  for h in history]
        vl_bal  = [h['vl_bal'] for h in history]
        c = colors.get(model_type, 'gray')

        axes[0].plot(epochs, vl_loss, label=f"{model_type} (best {min(vl_loss):.4f})",
                     color=c, marker='o', markersize=3)
        axes[1].plot(epochs, vl_f1,   label=f"{model_type} (best {max(vl_f1):.4f})",
                     color=c, marker='o', markersize=3)
        axes[2].plot(epochs, vl_bal,  label=f"{model_type} (best {max(vl_bal):.4f})",
                     color=c, marker='o', markersize=3, linestyle='--')

    for ax, title, ylabel in zip(
        axes,
        ['Validation Loss', 'Validation Macro F1', 'Validation Balanced Accuracy'],
        ['Loss', 'Macro F1', 'Balanced Accuracy']
    ):
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    axes[1].set_ylim(0, 1)
    axes[2].set_ylim(0, 1)
    axes[2].set_xlabel('Epoch')

    plt.tight_layout()
    save_path = os.path.join(out_dir, "comparison_all_models.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nComparison plot     : {save_path}")


# ── Train one model ───────────────────────────────────────────────────────────

def train_model(model_type, train_loader, val_loader, test_loader,
                class_weights, num_classes, label_to_idx, device, epochs, out_dir):
    print(f"\n{'='*55}")
    print(f"  MODEL: {model_type.upper()}")
    print(f"{'='*55}")

    if model_type == "shape_only":
        model = ShapeOnlyModel(num_classes=num_classes).to(device)
    elif model_type == "pos_only":
        model = PosOnlyModel(num_classes=num_classes).to(device)
    else:
        model = ShapePosModel(num_classes=num_classes).to(device)

    cw        = class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_f1   = 0.0
    ckpt_path     = os.path.join(out_dir, f"{model_type}_best.pt")
    history       = []

    for epoch in range(1, epochs + 1):
        tr_loss, tr_f1, tr_bal, _, _ = run_epoch(
            model, train_loader, criterion, optimizer, device, model_type, train=True)
        vl_loss, vl_f1, vl_bal, _, _ = run_epoch(
            model, val_loader, criterion, None, device, model_type, train=False)
        scheduler.step()

        history.append({'epoch': epoch, 'tr_loss': tr_loss,
                        'vl_loss': vl_loss, 'vl_f1': vl_f1, 'vl_bal': vl_bal})

        print(f"  Epoch {epoch:02d} | "
              f"Train Loss {tr_loss:.3f} F1 {tr_f1:.3f} | "
              f"Val Loss {vl_loss:.3f} F1 {vl_f1:.3f} Bal {vl_bal:.3f}")

        if vl_f1 > best_val_f1:
            best_val_f1 = vl_f1
            torch.save(model.state_dict(), ckpt_path)

    print(f"  → Best val F1: {best_val_f1:.4f}  |  checkpoint: {ckpt_path}")
    save_training_curves(history, model_type, out_dir)

    # ── Load best checkpoint and evaluate on test set ─────────────────────────
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    idx_to_label  = {i: l for l, i in label_to_idx.items()}
    class_names   = [idx_to_label[i] for i in range(num_classes)]
    test_metrics  = evaluate_test(model, test_loader, device, model_type,
                                  class_names, out_dir, model_type, criterion)

    return best_val_f1, test_metrics, history


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",      default="neuprint", choices=["neuprint", "flywire"])
    p.add_argument("--csv",          default=None)
    p.add_argument("--synapse-csv",  default=None,
                   help="Path to neuprint_synapse_positions.csv; if set, uses "
                        "synapse centroids instead of soma+terminal for position")
    p.add_argument("--model",   default="all",
                   choices=["all", "shape_only", "pos_only", "shape_pos"])
    p.add_argument("--limit",   type=int, default=2000)
    p.add_argument("--epochs",  type=int, default=5)
    p.add_argument("--batch",   type=int, default=32)
    p.add_argument("--no-limit", action="store_true")
    p.add_argument("--out-dir", default="logs",
                   help="Directory for checkpoints, metrics, and plots")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    limit = None if args.no_limit else args.limit
    print(f"Dataset: {args.dataset.upper()} | limit={limit}")

    train_loader, val_loader, test_loader, class_weights, num_classes, label_to_idx = \
        prepare_optic_lobe_data(dataset=args.dataset, csv_path=args.csv,
                                batch_size=args.batch, limit=limit,
                                synapse_csv=args.synapse_csv)

    models_to_run = (["shape_only", "pos_only", "shape_pos"]
                     if args.model == "all" else [args.model])

    all_results  = {}
    all_histories = {}
    for model_type in models_to_run:
        best_val_f1, test_metrics, history = train_model(
            model_type, train_loader, val_loader, test_loader,
            class_weights, num_classes, label_to_idx, device, args.epochs, args.out_dir)
        all_results[model_type]   = {"best_val_f1": best_val_f1, **test_metrics}
        all_histories[model_type] = history

    if len(all_histories) > 1:
        save_comparison_plot(all_histories, args.out_dir)

    # ── Final summary table ───────────────────────────────────────────────────
    header = f"\n{'='*75}\nSUMMARY\n{'='*75}"
    row_fmt = ("  {:<15s}  Val F1 {:.4f}  |  "
               "Test Loss {:.4f}  Acc {:.4f}  MacroF1 {:.4f}  BalAcc {:.4f}")

    print(header)
    lines = [header]
    for name, r in all_results.items():
        row = row_fmt.format(name, r["best_val_f1"],
                             r["test_loss"], r["acc"], r["macro_f1"], r["bal_acc"])
        print(row)
        lines.append(row)

    summary_path = os.path.join(args.out_dir, "summary.txt")
    with open(summary_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f"\nSummary saved: {summary_path}")


if __name__ == "__main__":
    main()
