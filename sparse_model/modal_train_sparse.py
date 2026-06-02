"""
modal_train_sparse.py — Run Sparse 3D CNN training on Modal GPU.

Usage (from local Mac, inside NeuronClassifier/):
    modal run sparse_model/modal_train_sparse.py
    modal run sparse_model/modal_train_sparse.py --epochs 40 --bbox-norm

Results saved to Modal Volume 'neuron-data' at /data/results_sparse/
Download with:
    modal volume get neuron-data /data/results_sparse/ ~/Desktop/modal_results/sparse/
"""

import modal
from pathlib import Path

# ── Modal setup ───────────────────────────────────────────────────────────────
app = modal.App("neuron-sparse")
vol = modal.Volume.from_name("neuron-data")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.4.1",
        "torchvision",
        # SpConv prebuilt for CUDA 12.4 (matches torch 2.4.1 default pip wheel).
        # If you see a CUDA version mismatch error, try spconv-cu121 instead.
        "spconv-cu124",
        "scikit-learn",
        "pandas",
        "numpy",
        "matplotlib",
        "tqdm",
        "scipy",
    )
    # Bake local repo code into the image (includes sparse_model/ subdir)
    .add_local_dir(str(Path(__file__).parent.parent), remote_path="/repo")
)


# ── Training function ─────────────────────────────────────────────────────────

@app.function(
    image=image,
    gpu="T4",
    volumes={"/data": vol},
    timeout=60 * 60 * 12,   # 12 hour max
    memory=32768,            # 32 GB RAM
)
def train_sparse(epochs: int = 40, bbox_norm: bool = False):
    import subprocess
    import sys
    import os

    os.chdir("/repo")

    out_dir = "/data/results_sparse"
    os.makedirs(out_dir, exist_ok=True)

    cmd = [
        sys.executable, "sparse_model/train_sparse_cv.py",
        "--dataset",      "neuprint",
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
        raise RuntimeError(f"Training failed (return code {result.returncode})")

    print(f"\nDone. Results at: {out_dir}")
    vol.commit()
    return out_dir


# ── Local entrypoint ──────────────────────────────────────────────────────────

@app.local_entrypoint()
def main(epochs: int = 40, bbox_norm: bool = False):
    print(f"Launching sparse CNN training: epochs={epochs}, bbox_norm={bbox_norm}")
    out_dir = train_sparse.remote(epochs=epochs, bbox_norm=bbox_norm)
    print(f"\nDone! Results in Modal volume at: {out_dir}")
    print("Download with:")
    print(f"  modal volume get neuron-data {out_dir}/ ~/Desktop/modal_results/sparse/")
