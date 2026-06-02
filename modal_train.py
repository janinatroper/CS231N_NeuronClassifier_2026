"""
modal_train.py — Run neuPrint 3D CNN training on Modal GPU.

Usage (from local Mac, in NeuronClassifier repo):
    modal run modal_train.py --model shape_only
    modal run modal_train.py --model shape_pos

Results are saved to Modal Volume 'neuron-data' under /data/results_<model>/
Download with:
    modal volume get neuron-data /data/results_shape_only/ ~/Desktop/modal_results/
"""

import modal
from pathlib import Path

# ── Modal setup ───────────────────────────────────────────────────────────────
app = modal.App("neuron-classifier")
vol = modal.Volume.from_name("neuron-data")

# Upload local repo code directly — no git clone needed, no auth issues
repo_mount = modal.Mount.from_local_dir(
    Path(__file__).parent,
    remote_path="/repo",
)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.4.1",
        "torchvision",
        "scikit-learn",
        "pandas",
        "numpy",
        "matplotlib",
        "tqdm",
        "scipy",
    )
)

# ── training function ─────────────────────────────────────────────────────────

@app.function(
    image=image,
    gpu="T4",
    volumes={"/data": vol},
    mounts=[repo_mount],
    timeout=60 * 60 * 12,   # 12 hour max
    memory=32768,            # 32 GB RAM
)
def train(model_type: str = "shape_only", epochs: int = 40, bbox_norm: bool = False):
    import subprocess
    import sys
    import os

    os.chdir("/repo")

    # ── build command ─────────────────────────────────────────────────────────
    out_dir = f"/data/results_{model_type}"
    os.makedirs(out_dir, exist_ok=True)

    cmd = [
        sys.executable, "train_optic_lobe_cv.py",
        "--dataset",      "neuprint",
        "--model",        model_type,
        "--epochs",       str(epochs),
        "--no-limit",
        "--csv",          "/data/csvs/neuprint_optic_lobe_neurons.csv",
        "--synapse-csv",  "/data/csvs/neuprint_synapse_positions.csv",
        "--skeleton-dir", "/data/skeletons",
        "--cache-dir",    "/data/voxel_cache",
        "--out-dir",      out_dir,
    ]
    if bbox_norm:
        cmd.append("--bbox-norm")

    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd)

    if result.returncode != 0:
        raise RuntimeError(f"Training failed with return code {result.returncode}")

    print(f"\nTraining complete. Results in Modal volume at {out_dir}")
    vol.commit()
    return out_dir


# ── local entrypoint ──────────────────────────────────────────────────────────

@app.local_entrypoint()
def main(
    model: str = "shape_only",
    epochs: int = 40,
    bbox_norm: bool = False,
):
    print(f"Launching Modal training job: model={model}, epochs={epochs}, bbox_norm={bbox_norm}")
    out_dir = train.remote(model_type=model, epochs=epochs, bbox_norm=bbox_norm)
    print(f"\nDone! Results in Modal volume at: {out_dir}")
    print("Download with:")
    print(f"  modal volume get neuron-data {out_dir}/ ~/Desktop/modal_results/")
