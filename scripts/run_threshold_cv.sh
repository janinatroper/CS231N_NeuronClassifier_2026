#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# run_threshold_cv.sh  —  5-fold CV for shape_pos at a given min-per-class
#
# Usage:
#   Change MIN_CLASS below (300, 200, or 100), then:
#     sbatch scripts/run_threshold_cv.sh
#
# Results saved to a unique OAK folder per threshold + date.
# Run once per threshold; compare outputs with analysis/plot_threshold_comparison.py
# ─────────────────────────────────────────────────────────────────────────────

# ── SET THRESHOLD HERE ────────────────────────────────────────────────────────
MIN_CLASS=300

# ─────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=np_thresh_cv
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=48:00:00
#SBATCH --output=logs/np_thresh_cv_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=troper01@stanford.edu

module load py-pytorch/2.4.1_py312
pip install matplotlib scikit-learn neuprint-python --quiet
cd ~/NeuronClassifier

OAK_BASE=/oak/stanford/groups/trc/data/Janina/MedullaClassifier
OAK_RESULTS=${OAK_BASE}/neuPrint_optic_lobe_data/results_shapepos_min${MIN_CLASS}_$(date +%Y%m%d)
NEURON_CSV=neuprint_min${MIN_CLASS}.csv
SYN_CSV=neuprint_synapse_positions.csv

mkdir -p $OAK_RESULTS logs

echo "============================================"
echo " Threshold CV  |  min-per-class = ${MIN_CLASS}"
echo " Output dir    : ${OAK_RESULTS}"
echo " Neuron CSV    : ${NEURON_CSV}"
echo "============================================"
echo ""
echo "NOTE: Skeletons for min≥100 must already be downloaded."
echo "  If not done yet, run FIRST (one-time, on login node):"
echo "    python3 setup/download/download_optic_lobe.py --min-per-class 100"
echo ""

# ── Step 1: Build neuron CSV for this threshold ───────────────────────────────
echo "[1/2] Building ${NEURON_CSV} ..."
python3 setup/make_optic_lobe_csv.py \
    --dataset neuprint \
    --min-per-class ${MIN_CLASS} \
    --out-csv ${NEURON_CSV}

if [ $? -ne 0 ]; then
    echo "[ERROR] make_optic_lobe_csv.py failed — check skeleton directory"
    exit 1
fi

# ── Step 2: Check synapse CSV ─────────────────────────────────────────────────
if [ ! -f "$SYN_CSV" ]; then
    echo "[ERROR] $SYN_CSV not found. Run: python3 setup/compute_synapse_positions.py"
    exit 1
fi

# ── Step 3: Run shape_pos 5-fold CV ──────────────────────────────────────────
echo "[2/2] Running 5-fold CV (shape_pos, ${MIN_CLASS} min per class) ..."
python3 -u train_optic_lobe_cv.py \
    --dataset neuprint \
    --model shape_pos \
    --no-limit \
    --epochs 40 \
    --csv ${NEURON_CSV} \
    --synapse-csv ${SYN_CSV} \
    --out-dir ${OAK_RESULTS}

echo ""
echo "Done. Results: ${OAK_RESULTS}"
