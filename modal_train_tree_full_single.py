import os
import subprocess
import modal

app = modal.App("neuron-tree-rnn-full-single")

FEATURE_MODE = "shape_only"
RUN_NAME = f"tree_limit5000_{FEATURE_MODE}_20ep_512"
TOTAL_EPOCHS = 20

BATCH = 16
MAX_NODES = 512
NUM_WORKERS = 2

results_volume = modal.Volume.from_name("tree-rnn-results", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch",
        "numpy",
        "pandas",
        "scikit-learn",
        "tqdm",
    )
    .add_local_dir(
        ".",
        remote_path="/root/NeuronClassifier",
        ignore=[
            "venv/**",
            "__pycache__/**",
            "**/__pycache__/**",
            "logs_tree_cv*/**",
            "logs_tree_full*/**",
            "smoke_tree*/**",
            "*.zip",
            "*.tar.gz",
        ],
    )
)


@app.function(
    image=image,
    gpu="A100",
    timeout=60 * 60 * 24,
    volumes={"/outputs": results_volume},
)
def train():
    os.chdir("/root/NeuronClassifier")

    out_dir = f"/outputs/{RUN_NAME}"

    print(f"=== Full TreeRNN single-split run ===")
    print(f"Feature mode: {FEATURE_MODE}")
    print(f"Output dir: {out_dir}")
    print(f"Epochs: {TOTAL_EPOCHS}")
    print(f"Batch: {BATCH}")
    print(f"Max nodes: {MAX_NODES}")

    os.makedirs(out_dir, exist_ok=True)
    results_volume.commit()

    for epoch_target in range(1, TOTAL_EPOCHS + 1):
        print("\n" + "=" * 80)
        print(f"Running/resuming until epoch {epoch_target}/{TOTAL_EPOCHS}")
        print("=" * 80)

        cmd = [
            "python",
            "train_optic_lobe_tree_single.py",
            "--dataset", "neuprint",
            "--csv", "neuprint_optic_lobe_neurons.csv",
            "--skeleton-dir", "neuPrint_optic_lobe_data/skeletons",
            "--synapse-csv", "neuprint_synapse_positions.csv",
            "--out-dir", out_dir,
            "--epochs", str(epoch_target),
            "--batch", str(BATCH),
            "--max-nodes", str(MAX_NODES),
            "--num-workers", str(NUM_WORKERS),
            "--limit", "5000",
            "--feature-mode", FEATURE_MODE,
            "--save-every-epoch",
            "--resume",
            "--split-dir", "/outputs/tree_limit5000_shape_pos_20ep_512",
        ]

        subprocess.run(cmd, check=True)
        results_volume.commit()
        print(f"[modal] committed Volume after epoch {epoch_target}")

    print("\n=== Modal run finished ===")
    print("Volume: tree-rnn-results")
    print(f"Remote results path: /{RUN_NAME}")


@app.local_entrypoint()
def main():
    train.remote()