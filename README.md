# NeuronClassifier — 3D CNN

3D CNN-based classification of optic lobe neurons from skeleton morphology
and synapse position, trained on the neuPrint hemibrain dataset.

## Overview

Three model variants are compared using 5-fold cross-validation:

| Model        | Input          | Description                                 |
| ------------ | -------------- | ------------------------------------------- |
| `shape_only` | 64³ voxel grid | CNN on skeleton morphology alone            |
| `pos_only`   | 6-dim vector   | MLP on synapse position centroids alone     |
| `shape_pos`  | both           | CNN + position fused at classification head |

**Position encoding**: z-score normalized pre- and post-synaptic synapse
centroids — a 6-dimensional vector per neuron retrieved from the neuPrint
synapse table.

## Results (neuPrint, 38 classes, 29,379 neurons)

| Model      | Test Accuracy | Test Macro F1 | CV Macro F1 (mean ± std) |
| ---------- | ------------- | ------------- | ------------------------ |
| shape_pos  | 0.946         | **0.950**     | 0.936 ± 0.003            |
| shape_only | 0.887         | 0.897         | 0.881 ± 0.006            |
| pos_only   | 0.687         | 0.672         | 0.676 ± 0.014            |

All pairwise comparisons significant by paired t-test (p < 0.001, Cohen's d > 6).

## Repository Structure

```
NeuronClassifier/
├── train_optic_lobe_cv.py   # 5-fold CV + final test evaluation
├── dataset_optic_lobe.py    # PyTorch Dataset: loads SWC, voxelizes, returns position
├── preprocessing.py         # Voxelization pipeline + synapse position extraction
├── model.py                 # Shape-only 3D CNN
├── model_pos.py             # Shape + Position CNN (shape embedding fused with position MLP)
│
└── scripts/
    ├── run_bbox_train.sh              # SLURM job: trains shape_only + shape_pos
    ├── plot_voxel_examples.py         # Visualize voxelized skeletons
    ├── plot_training_curves.py        # Training curves (val loss/F1) from SLURM log
    ├── plot_model_comparison.py       # Bar chart with significance brackets (from SLURM log)
    ├── plot_per_class_analysis.py     # Per-class F1 and delta F1 (from results dir)
    └── plot_shuffle_control.py        # Shuffle-label control experiment + comparison plot
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare data

You need two files in the repo root:

- `neuprint_optic_lobe_neurons.csv` — neuron metadata (type, filename, body_id)
- `neuprint_synapse_positions.csv` — synapse centroids per neuron

And a directory of `.swc` skeleton files (one per neuron).

### 3. Configure paths

Set environment variables to point to your skeleton and cache directories:

```bash
export NEUPRINT_SKEL_DIR=/path/to/skeletons/
export NEUPRINT_CACHE_DIR=/path/to/voxel_cache/
```

Or pass them directly as command-line flags:

```bash
python train_optic_lobe_cv.py \
    --skeleton-dir /path/to/skeletons/ \
    --cache-dir    /path/to/voxel_cache/
```

## Training

### Run 5-fold CV (Sherlock / SLURM)

```bash
sbatch scripts/run_bbox_train.sh
```

This trains both `shape_only` and `shape_pos` sequentially. Results are
saved to the directory specified by `OUT` inside the script.

### Run locally

```bash
python train_optic_lobe_cv.py \
    --dataset     neuprint \
    --model       shape_pos \
    --epochs      40 \
    --no-limit \
    --synapse-csv neuprint_synapse_positions.csv \
    --skeleton-dir /path/to/skeletons/ \
    --cache-dir    /path/to/voxel_cache/ \
    --out-dir      results/
```

`--model` options: `shape_only`, `pos_only`, `shape_pos`, `all`

## Voxelization

Each neuron skeleton is:

1. Centered on its centroid
2. PCA-aligned to a canonical orientation
3. Rasterized into a 64³ binary occupancy grid at ~500 nm/voxel

Voxel grids are cached to disk after the first computation.

```bash
# Visualize examples
python scripts/plot_voxel_examples.py
```

## Citation

If you use this code, please cite the neuPrint dataset:

> Plaza et al. (2022). Multisynapse connectomics with dense reconstruction.
> _Frontiers in Neural Circuits_.
