"""
Modal training script for PointConv neuron classifier.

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
# Image
# ---------------------------------------------------------------------------

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.3.1",
        "numpy",
        "pandas",
        "scikit-learn",
        "tqdm",
        "huggingface_hub",
        "wandb",
    )
    .add_local_file("train_pointconv.py",                "/root/src/train_pointconv.py")
    .add_local_file("data/preprocessing.py",             "/root/src/data/preprocessing.py")
    .add_local_file("data/hf_neuprint_dataset.py",       "/root/src/data/hf_neuprint_dataset.py")
    .add_local_file("models/pointconv.py",               "/root/src/models/pointconv.py")
    .add_local_file("utils/position_utils.py",           "/root/src/utils/position_utils.py")
    .add_local_file("neuprint_synapse_positions.csv",     "/root/src/neuprint_synapse_positions.csv")
)

# ---------------------------------------------------------------------------
# App + persistent volume
# ---------------------------------------------------------------------------

app = modal.App("pointconv-neuron-classifier", image=image)

vol = modal.Volume.from_name("neuron-classifier", create_if_missing=True)
VOL_ROOT = "/vol"
DATA_DIR = f"{VOL_ROOT}/dataset"
CKPT_DIR = f"{VOL_ROOT}/checkpoints"

# ---------------------------------------------------------------------------
# Dataset download  (run once; subsequent calls are no-ops)
# ---------------------------------------------------------------------------

@app.function(
    volumes={VOL_ROOT: vol},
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
    secrets=[modal.Secret.from_name("huggingface"), modal.Secret.from_name("wandb")],
    timeout=60 * 60 * 12,
    memory=32768,
)
def train(
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 1e-3,
    n_points: int = 1024,
    n_folds: int = 5,
    num_workers: int = 4,
    wandb_project: str = "neuron-pointconv",
    synapse_csv: str = "/root/src/neuprint_synapse_positions.csv",
    mode: str = "cv",
):
    import sys
    sys.path.insert(0, "/root/src")

    from train_pointconv import train_cv, train_holdout

    os.makedirs(CKPT_DIR, exist_ok=True)

    common = dict(
        epochs=epochs, batch_size=batch_size, lr=lr, n_points=n_points,
        cache_dir=DATA_DIR, output_dir=CKPT_DIR, num_workers=num_workers,
        wandb_project=wandb_project, synapse_csv=synapse_csv,
    )

    if mode == "holdout":
        train_holdout(**common)
    else:
        train_cv(**common, n_folds=n_folds)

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
    n_folds: int = 5,
    wandb_project: str = "neuron-pointconv",
    synapse_csv: str = "/root/src/neuprint_synapse_positions.csv",
    mode: str = "cv",
    download_only: bool = False,
):
    download_dataset.remote()
    if not download_only:
        train.remote(epochs=epochs, batch_size=batch_size, lr=lr, n_points=n_points,
                     n_folds=n_folds, wandb_project=wandb_project,
                     synapse_csv=synapse_csv, mode=mode)
