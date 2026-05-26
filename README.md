# NeuronClassifier

3D CNN-based classification of optic lobe neurons from skeleton morphology and synapse position, trained on neuPrint (hemibrain v1.2.1) and FlyWire datasets.

## Overview

Three model variants are compared in a rigorous 5-fold cross-validation framework:

| Model | Input | Description |
|---|---|---|
| `shape_only` | 3D voxel grid | CNN on skeleton morphology alone |
| `pos_only` | 6-dim vector | MLP on synapse position centroids alone |
| `shape_pos` | both | CNN + position fused at classification head |

**Position encoding**: center-of-mass of pre-synaptic (output) and post-synaptic (input) synapse clouds — a 6-dimensional vector per neuron.

## Results (neuPrint, 64 classes, 29,379 neurons)

| Model | Test Macro F1 | 95% Bootstrap CI | CV Macro F1 (mean ± std) |
|---|---|---|---|
| shape_pos | 0.946 | [0.939, 0.953] | 0.936 ± 0.003 |
| shape_only | 0.887 | [0.877, 0.897] | 0.881 ± 0.006 |
| pos_only | 0.687 | [0.669, 0.705] | 0.676 ± 0.014 |

All pairwise comparisons significant by paired t-test (p < 0.001, Cohen's d > 6).

## Repository Structure

```
NeuronClassifier/
├── train_optic_lobe_cv.py       # Main pipeline: 5-fold CV + final test evaluation
├── train_optic_lobe_quick.py    # Single-split training (used for FlyWire)
├── dataset_optic_lobe.py        # Dataset loader (neuPrint + FlyWire, auto-detects SWC format)
├── preprocessing.py             # Voxelization, position extraction, normalization
├── model.py                     # Shape-only 3D CNN
├── model_pos.py                 # Shape + Position model (CNN fused with MLP)
├── config.py                    # All data paths — edit OAK_BASE for your system
│
├── analysis/                    # Post-hoc analysis and plotting
│   ├── run_all.py               # Run all analysis with one command
│   ├── plot_cv_from_log.py      # Fold-overlaid training curves from SLURM log
│   ├── plot_per_class.py        # Per-class P/R/F1 table and plots
│   ├── plot_delta_f1.py         # Delta F1: shape+pos vs shape_only per class
│   ├── plot_stats_analysis.py   # Paired t-test, Shapiro-Wilk, bootstrap CI
│   └── plot_threshold_comparison.py  # Compare shape+pos across min-per-class thresholds
│
├── scripts/                     # SLURM job submission scripts
│   ├── run_neuprint_synapse_cv.sh   # Main neuPrint 5-fold CV job (48h, GPU)
│   ├── run_flywire_train.sh         # FlyWire training job (24h, GPU)
│   ├── run_neuprint_synapse_cv_test.sh  # Quick validation run (~15 min)
│   └── run_threshold_cv.sh          # Threshold sweep: shape+pos at min 300/200/100
│
├── setup/                       # One-time data preparation (run before training)
│   ├── compute_synapse_positions.py   # Query neuPrint API → synapse CSV
│   ├── make_optic_lobe_csv.py         # Build neuron metadata CSV from skeletons
│   └── download/
│       ├── download_optic_lobe.py     # Download neuPrint SWC skeletons
│       └── count_types_by_threshold.py
│
└── archive/                     # Legacy scripts kept for reference
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure paths

Edit `config.py` to point to your data storage:

```python
OAK_BASE = "/oak/stanford/groups/trc/data/Janina/MedullaClassifier"
```

### 3. Download skeletons (one-time)

```bash
# Default: downloads all types with ≥300 neurons
python setup/download/download_optic_lobe.py

# For threshold experiment (100/200/300): download types with ≥100 neurons
python setup/download/download_optic_lobe.py --min-per-class 100
```

The `--min-per-class 100` run fetches all neurons needed for every threshold tier. Files that already exist are skipped, so re-running is safe.

### 4. Build neuron CSV

```bash
# neuPrint
python setup/make_optic_lobe_csv.py --dataset neuprint

# FlyWire
python setup/make_optic_lobe_csv.py --dataset flywire --min-per-class 300
```

### 5. Compute synapse positions (neuPrint only)

Requires a neuPrint API token saved to `token.txt`:

```bash
python setup/compute_synapse_positions.py
```

## Training

### neuPrint — 5-fold CV (recommended)

```bash
sbatch scripts/run_neuprint_synapse_cv.sh
```

Runs 5-fold cross-validation on all 3 model variants with synapse position encoding. Results saved to OAK with a date-stamped folder name.

### FlyWire — single split

```bash
sbatch scripts/run_flywire_train.sh
```

### Threshold experiment — shape+pos at different min-per-class

Submits three jobs (one per threshold). Change `MIN_CLASS` at the top of the script before each `sbatch`:

```bash
# Edit MIN_CLASS=300 (or 200 or 100), then:
sbatch scripts/run_threshold_cv.sh
```

Each run saves to a unique OAK folder (`results_shapepos_min{N}_YYYYMMDD`).

## Analysis

After training completes, copy results to your local machine and run all analysis in one command:

```bash
# Copy results from OAK
scp -r troper01@dtn.sherlock.stanford.edu:/oak/.../results_cv5_40ep_YYYYMMDD ~/Desktop/results

# Run all analysis
python analysis/run_all.py \
    --results-dir ~/Desktop/results \
    --log ~/Desktop/results/np_syn_cv_JOBID.log
```

This generates:
- `*_cv_plot.png` — fold-overlaid training curves
- `per_class_f1_all_models.png` — F1 comparison across models
- `*_per_class_prec_rec_f1.png` — precision / recall / F1 per class
- `per_class_metrics_table.csv` — spreadsheet-ready metrics table
- `delta_f1.png` — per-class F1 improvement from adding position
- `stats_comparison.png` — bar chart with mean F1 ± std and significance brackets
- `bootstrap_ci.png` — test-set point estimates with 95% CI
- `stats_comparison.txt` — full statistical report

### Threshold comparison (after running all 3 threshold jobs)

```bash
# Copy all three results folders from OAK, then:
python analysis/plot_threshold_comparison.py \
    --results-dirs ~/Desktop/results_min300 ~/Desktop/results_min200 ~/Desktop/results_min100 \
    --thresholds 300 200 100 \
    --out-dir ~/Desktop/threshold_comparison
```

Generates:
- `threshold_macro_f1.png` — overall macro F1 bar chart across thresholds
- `threshold_per_class_f1.png` — per-class F1 vs support scatter per threshold
- `threshold_precision_recall.png` — precision vs recall scatter, colored by support
- `threshold_worst_classes.png` — worst-performing classes across all thresholds
- `threshold_per_class_table.csv` — spreadsheet with P/R/F1/support per class per threshold

## Statistical Validation

The pipeline includes:
- **Shapiro-Wilk** on within-fold differences (paired t-test assumption check)
- **Levene's test** for variance homogeneity
- **Paired t-test** across 5 CV folds (all comparisons p < 0.001)
- **95% bootstrap CI** on held-out test set metrics (1000 resamples)
- **Shuffle-label control** to verify no data leakage

## Citation

If you use this code, please cite the neuPrint dataset:

> Xu et al. (2020). A Connectome of the Adult Drosophila Central Brain. *bioRxiv*.

## Requirements

- Python 3.12
- PyTorch 2.4.1 (GPU recommended)
- See `requirements.txt` for full list
