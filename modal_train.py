"""
Modal training script for PointConv neuron classifier.
Uses the official DylanWusee/pointconv_pytorch model compiled with CUDA.

Setup (once):
    pip install modal
    modal setup
    modal secret create huggingface HF_TOKEN=hf_...

Run:
    modal run modal_train.py
    modal run modal_train.py --epochs 50 --batch-size 32
    modal run modal_train.py --download-only

Fetch results:
    modal volume get neuron-classifier checkpoints/ ./checkpoints
"""

import os
import modal

# ---------------------------------------------------------------------------
# Image  —  PyTorch CUDA devel base so we can compile the PointConv C++ ops
# ---------------------------------------------------------------------------

image = (
    modal.Image.from_registry("pytorch/pytorch:2.3.1-cuda12.1-cudnn8-devel")
    .apt_install("git")
    .pip_install(
        "numpy",
        "pandas",
        "scikit-learn",
        "tqdm",
        "huggingface_hub",
    )
    .run_commands(
        "git clone https://github.com/DylanWusee/pointconv_pytorch /opt/pointconv",
        "cd /opt/pointconv/lib && python setup.py install",
    )
)

# ---------------------------------------------------------------------------
# App + persistent volume
# ---------------------------------------------------------------------------

app = modal.App("pointconv-neuron-classifier", image=image)

vol = modal.Volume.from_name("neuron-classifier", create_if_missing=True)
VOL_ROOT = "/vol"
DATA_DIR = f"{VOL_ROOT}/dataset"
CKPT_DIR = f"{VOL_ROOT}/checkpoints"

# Local source mount (data loading + preprocessing helpers)
src_mount = modal.Mount.from_local_dir(
    local_path=".",
    remote_path="/root/src",
    condition=lambda p: p.endswith(".py"),
)

# ---------------------------------------------------------------------------
# Dataset download  (run once; subsequent calls are no-ops)
# ---------------------------------------------------------------------------

@app.function(
    volumes={VOL_ROOT: vol},
    mounts=[src_mount],
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=60 * 60 * 3,
    memory=8192,
)
def download_dataset():
    import sys, glob
    sys.path.insert(0, "/root/src")
    from data.hf_neuprint_dataset import _download_dataset, _build_dataframe

    os.makedirs(DATA_DIR, exist_ok=True)
    skeletons = os.path.join(DATA_DIR, "skeletons")
    if os.path.isdir(skeletons):
        n = len(glob.glob(os.path.join(skeletons, "**", "*.swc"), recursive=True))
        if n > 0:
            print(f"[Modal] Dataset already present ({n} files). Skipping.")
            return

    print("[Modal] Downloading dataset ...")
    _download_dataset(DATA_DIR, token=os.environ.get("HF_TOKEN"))
    df = _build_dataframe(DATA_DIR)
    print(f"[Modal] Done — {len(df)} skeletons, {df['type'].nunique()} types")
    vol.commit()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@app.function(
    gpu="A10G",
    volumes={VOL_ROOT: vol},
    mounts=[src_mount],
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=60 * 60 * 12,
    memory=32768,
)
def train(
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 1e-3,
    n_points: int = 1024,
    num_workers: int = 4,
):
    import sys, json, glob
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import f1_score, balanced_accuracy_score
    from tqdm import tqdm

    sys.path.insert(0, "/root/src")
    sys.path.insert(0, "/opt/pointconv")

    from data.hf_neuprint_dataset import _build_dataframe
    from train_pointconv import NeuronPointDataset, prepare_pointconv_data
    from PointConv import PointConvDensityClsSsg   # GitHub model

    os.makedirs(CKPT_DIR, exist_ok=True)

    device = torch.device("cuda")
    print(f"[Modal] GPU: {torch.cuda.get_device_name(0)}")

    # ── data ────────────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader, class_weights, n_classes, _ = \
        prepare_pointconv_data(
            batch_size=batch_size,
            cache_dir=DATA_DIR,
            n_points=n_points,
            num_workers=num_workers,
        )

    print(f"[Modal] Classes: {n_classes}")

    # ── model  (GitHub PointConvDensityClsSsg) ───────────────────────────────
    model = PointConvDensityClsSsg(num_classes=n_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Modal] Params: {n_params:,}")

    class_weights = class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ckpt_path = os.path.join(CKPT_DIR, "best_pointconv.pth")
    log_path  = os.path.join(CKPT_DIR, "pointconv_log.json")
    best_f1, history = 0.0, []

    if os.path.exists(log_path):
        with open(log_path) as f:
            history = json.load(f)

    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if "model_state" in ckpt:
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            scheduler.load_state_dict(ckpt["scheduler_state"])
            best_f1 = ckpt.get("best_f1", 0.0)
            print(f"[Modal] Resumed (best F1 {best_f1:.4f})")

    for epoch in range(1, epochs + 1):
        # train
        model.train()
        train_loss = 0.0
        for pts, labels in tqdm(train_loader, desc=f"Epoch {epoch:3d} train"):
            pts    = pts.to(device).permute(0, 2, 1)   # (B,N,3) → (B,3,N)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits, _ = model(pts)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # validate
        model.eval()
        val_loss, preds, targets = 0.0, [], []
        with torch.no_grad():
            for pts, labels in tqdm(val_loader, desc=f"Epoch {epoch:3d} val  "):
                pts    = pts.to(device).permute(0, 2, 1)
                labels = labels.to(device)
                logits, _ = model(pts)
                val_loss += criterion(logits, labels).item()
                preds.extend(logits.argmax(1).cpu().numpy())
                targets.extend(labels.cpu().numpy())
        val_loss /= len(val_loader)
        val_f1  = f1_score(targets, preds, average="macro", zero_division=0)
        val_bal = balanced_accuracy_score(targets, preds)

        print(
            f"Epoch {epoch:3d} | train {train_loss:.4f} | "
            f"val {val_loss:.4f} | F1 {val_f1:.4f} | BalAcc {val_bal:.4f}"
        )

        history.append({
            "epoch": epoch, "train_loss": train_loss,
            "val_loss": val_loss, "val_f1": val_f1, "val_bal_acc": val_bal,
            "lr": scheduler.get_last_lr()[0],
        })
        with open(log_path, "w") as f:
            json.dump(history, f, indent=2)

        scheduler.step()

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_f1": best_f1,
                "n_classes": n_classes,
                "n_points": n_points,
            }, ckpt_path)
            print(f"  ✓ saved best (F1 {best_f1:.4f})")

    # test
    print("\n[Modal] Loading best checkpoint for test evaluation ...")
    model.load_state_dict(
        torch.load(ckpt_path, map_location=device, weights_only=False)["model_state"]
    )
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for pts, labels in tqdm(test_loader, desc="Test"):
            pts = pts.to(device).permute(0, 2, 1)
            preds.extend(model(pts)[0].argmax(1).cpu().numpy())
            targets.extend(labels.to(device).cpu().numpy())

    test_f1  = f1_score(targets, preds, average="macro", zero_division=0)
    test_bal = balanced_accuracy_score(targets, preds)
    print(f"\nTest F1: {test_f1:.4f} | Test BalAcc: {test_bal:.4f}")
    vol.commit()


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main(
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 1e-3,
    n_points: int = 1024,
    download_only: bool = False,
):
    download_dataset.remote()
    if not download_only:
        train.remote(epochs=epochs, batch_size=batch_size, lr=lr, n_points=n_points)
