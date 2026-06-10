import os
import zipfile
from pathlib import Path
import modal

app = modal.App("zip-tree-rnn-results")

results_volume = modal.Volume.from_name("tree-rnn-results", create_if_missing=False)

FILES_TO_INCLUDE = [
    "test_confusion_matrix.csv",
    "test_confusion_matrix_norm_true.csv",
    "test_per_class_metrics.csv",
    "test_predictions.csv",
    "test_probabilities.csv",
    "test_metrics.json",
    "test_metrics.txt",
    "epoch_history.csv",
]

RUNS = {
    "shape_pos": "tree_limit5000_shape_pos_20ep_512",
    "shape_only": "tree_limit5000_shape_only_20ep_512",
}

@app.function(
    image=modal.Image.debian_slim(python_version="3.10"),
    volumes={"/outputs": results_volume},
    timeout=60 * 10,
)
def make_zip():
    zip_path = Path("/outputs/teammate_tree_rnn_results.zip")

    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for label, run_dir in RUNS.items():
            base = Path("/outputs") / run_dir

            for fname in FILES_TO_INCLUDE:
                src = base / fname
                if src.exists():
                    arcname = f"{label}/{fname}"
                    print(f"Adding {src} -> {arcname}")
                    zf.write(src, arcname)
                else:
                    print(f"WARNING: missing {src}")

    results_volume.commit()
    print(f"Created zip: {zip_path}")
    print("Download with:")
    print("modal volume get tree-rnn-results /teammate_tree_rnn_results.zip ./teammate_tree_rnn_results.zip")


@app.local_entrypoint()
def main():
    make_zip.remote()

