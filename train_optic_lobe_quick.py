"""
Quick validation run on optic_lobe_v1_1 data.
Tests all 3 model variants for a few epochs on a small subset.

Usage:
    python train_optic_lobe_quick.py                         # all 3 models, 2000 neurons, 5 epochs
    python train_optic_lobe_quick.py --limit 500 --epochs 3  # faster smoke test
    python train_optic_lobe_quick.py --model shape_only      # single model

Models:
    shape_only  — 3D CNN, no position
    pos_only    — position (6-dim) → FC only, no shape
    shape_pos   — 3D CNN + 6-dim position (full model)
"""
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import f1_score, balanced_accuracy_score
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
    return total_loss / len(loader), f1, bal


def train_model(model_type, train_loader, val_loader, class_weights,
                num_classes, device, epochs):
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

    best_f1 = 0.0
    for epoch in range(1, epochs + 1):
        tr_loss, tr_f1, tr_bal = run_epoch(model, train_loader, criterion,
                                            optimizer, device, model_type, train=True)
        vl_loss, vl_f1, vl_bal = run_epoch(model, val_loader,   criterion,
                                            None,      device, model_type, train=False)
        scheduler.step()
        best_f1 = max(best_f1, vl_f1)
        print(f"  Epoch {epoch:02d} | "
              f"Train Loss {tr_loss:.3f} F1 {tr_f1:.3f} | "
              f"Val Loss {vl_loss:.3f} F1 {vl_f1:.3f} Bal {vl_bal:.3f}")

    print(f"  → Best val F1: {best_f1:.4f}")
    return best_f1


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="neuprint", choices=["neuprint", "flywire"],
                   help="neuprint = neuPrint_optic_lobe_data (6-col); "
                        "flywire  = flyWire_optic_lobe_data  (7-col)")
    p.add_argument("--csv",     default=None,
                   help="Override CSV path (default chosen from --dataset)")
    p.add_argument("--model",   default="all",
                   choices=["all", "shape_only", "pos_only", "shape_pos"])
    p.add_argument("--limit",   type=int, default=2000,
                   help="Number of neurons to subsample (None = full dataset)")
    p.add_argument("--epochs",  type=int, default=5)
    p.add_argument("--batch",   type=int, default=32)
    p.add_argument("--no-limit", action="store_true",
                   help="Use full dataset (ignores --limit)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    limit = None if args.no_limit else args.limit
    print(f"Dataset: {args.dataset.upper()} | limit={limit}")

    train_loader, val_loader, test_loader, class_weights, num_classes, _ = \
        prepare_optic_lobe_data(dataset=args.dataset, csv_path=args.csv,
                                batch_size=args.batch, limit=limit)

    models_to_run = (["shape_only", "pos_only", "shape_pos"]
                     if args.model == "all" else [args.model])

    results = {}
    for model_type in models_to_run:
        best_f1 = train_model(model_type, train_loader, val_loader,
                               class_weights, num_classes, device, args.epochs)
        results[model_type] = best_f1

    print(f"\n{'='*55}")
    print("SUMMARY")
    print(f"{'='*55}")
    for name, f1 in results.items():
        print(f"  {name:15s}  val F1 = {f1:.4f}")


if __name__ == "__main__":
    main()
