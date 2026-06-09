"""
Evaluate a saved PointConv checkpoint.

Usage:
    python evaluate_pointconv.py --ckpt checkpoints/fold1_best.pth
    python evaluate_pointconv.py --ckpt checkpoints/fold1_best.pth --split test
    python evaluate_pointconv.py --ckpt checkpoints/fold1_best.pth --synapse-csv neuprint_synapse_positions.csv
"""

import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from tqdm import tqdm

from models.pointconv import PointConvClassifier
from train_pointconv import load_dataframe, make_loader


def evaluate_split(model, loader, criterion, device, class_names, split, tag=None):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for pts, pos, labels in tqdm(loader, desc=f"Evaluating {split}"):
            pts, pos, labels = pts.to(device), pos.to(device), labels.to(device)
            logits = model(pts, pos)
            total_loss += criterion(logits, labels).item()
            preds = logits.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())

    loss    = total_loss / len(loader)
    acc     = correct / total
    bal_acc = balanced_accuracy_score(all_targets, all_preds)
    report  = classification_report(all_targets, all_preds,
                                    target_names=class_names, digits=3)

    print(f"\n{'='*55}")
    print(f"  {split.upper()} RESULTS")
    print(f"{'='*55}")
    print(f"  Loss              : {loss:.4f}")
    print(f"  Accuracy          : {acc:.4f}")
    print(f"  Balanced Accuracy : {bal_acc:.4f}")
    print(f"{'='*55}")
    print(f"\n{report}")

    suffix = f"_{tag}" if tag else ""
    os.makedirs("results", exist_ok=True)
    report_path = f"results/report_{split}{suffix}.txt"
    with open(report_path, "w") as f:
        f.write(f"Loss:              {loss:.4f}\n")
        f.write(f"Accuracy:          {acc:.4f}\n")
        f.write(f"Balanced Accuracy: {bal_acc:.4f}\n\n")
        f.write(report)
    print(f"Saved: {report_path}")

    cm = confusion_matrix(all_targets, all_preds)
    fig, ax = plt.subplots(figsize=(14, 12))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names).plot(
        ax=ax, xticks_rotation=45, colorbar=True, cmap="Blues"
    )
    ax.set_title(f"Confusion Matrix — {split} set")
    plt.tight_layout()
    cm_path = f"results/confusion_matrix_{split}{suffix}.png"
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Saved: {cm_path}")


def evaluate(
    ckpt_path: str,
    split: str = "both",
    batch_size: int = 32,
    num_workers: int = 4,
    cache_dir: str = os.path.join(os.path.expanduser("~"), ".cache", "hf_neuprint_optic_lobe"),
    synapse_csv: str = None,
    tag: str = None,
    force_pos: bool = False,
):
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Device: {device}  |  Checkpoint: {ckpt_path}")

    ckpt              = torch.load(ckpt_path, map_location=device, weights_only=False)
    n_classes         = ckpt["n_classes"]
    n_points          = ckpt.get("n_points", 1024)
    position_encoded  = ckpt.get("position_encoded", False)
    label_to_idx      = ckpt.get("label_to_idx")

    # Infer pos_dim from the classifier weight shape if not explicitly saved
    if "pos_dim" in ckpt:
        pos_dim = ckpt["pos_dim"]
    else:
        global_feat_dim = ckpt["model_state"]["classifier.0.weight"].shape[1]
        pos_dim = global_feat_dim - 1024  # 1024 = g_ch * 2 from global_mlp

    # Load position encoder if checkpoint was trained with it, or --force-pos overrides
    position_encoder = None
    if position_encoded or force_pos:
        if synapse_csv and os.path.exists(synapse_csv):
            from utils.position_utils import PositionEncoder
            position_encoder = PositionEncoder(synapse_csv, dataset="neuprint")
        else:
            print(f"[WARN] Positional encoding requested but synapse CSV not found "
                  f"at '{synapse_csv}' — evaluating with zeros")

    # Rebuild the same splits used during training (fixed random_state=42)
    from sklearn.model_selection import train_test_split
    df = load_dataframe(cache_dir)
    if label_to_idx is None:
        unique_labels = sorted(df["type"].unique())
        label_to_idx  = {lbl: i for i, lbl in enumerate(unique_labels)}

    trainval_df, test_df = train_test_split(
        df, test_size=0.1, stratify=df["type"], random_state=42
    )
    _, val_df = train_test_split(
        trainval_df.reset_index(drop=True),
        test_size=0.1111, stratify=trainval_df["type"], random_state=42
    )

    idx_to_label = {v: k for k, v in label_to_idx.items()}
    class_names  = [idx_to_label[i] for i in range(n_classes)]

    model = PointConvClassifier(num_classes=n_classes, n_points=n_points, pos_dim=pos_dim).to(device)
    model.load_state_dict(ckpt["model_state"])

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    if split in ("val", "both"):
        val_loader = make_loader(val_df, label_to_idx, n_points, batch_size,
                                 num_workers, False, False, position_encoder)
        evaluate_split(model, val_loader, criterion, device, class_names, "val", tag=tag)

    if split in ("test", "both"):
        test_loader = make_loader(test_df, label_to_idx, n_points, batch_size,
                                  num_workers, False, False, position_encoder)
        evaluate_split(model, test_loader, criterion, device, class_names, "test", tag=tag)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt",        default="checkpoints/fold1_best.pth")
    parser.add_argument("--split",       default="both", choices=["val", "test", "both"])
    parser.add_argument("--batch-size",  type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--cache-dir",   default=os.path.join(os.path.expanduser("~"),
                                                               ".cache", "hf_neuprint_optic_lobe"))
    parser.add_argument("--synapse-csv", default=os.path.join(os.path.dirname(__file__),
                                                               "neuprint_synapse_positions.csv"))
    parser.add_argument("--tag",         default=None)
    parser.add_argument("--force-pos",   action="store_true",
                        help="Force positional encoding even if checkpoint predates the flag")
    args = parser.parse_args()

    evaluate(
        ckpt_path=args.ckpt,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        cache_dir=args.cache_dir,
        synapse_csv=args.synapse_csv,
        tag=args.tag,
        force_pos=args.force_pos,
    )
