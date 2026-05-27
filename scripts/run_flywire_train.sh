#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# run_flywire_train.sh — 5-fold CV on FlyWire skeletons (same protocol as neuPrint)
#
# Usage:
#   sbatch scripts/run_flywire_train.sh
#
# Results saved to a unique date-stamped folder on OAK.
# ─────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=fw_train_cv
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=/home/users/troper01/NeuronClassifier/logs/fw_train_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=troper01@stanford.edu

module load py-pytorch/2.4.1_py312
pip install matplotlib scikit-learn tqdm --quiet
cd ~/NeuronClassifier
mkdir -p logs

OAK_BASE=/oak/stanford/groups/trc/data/Janina/MedullaClassifier/flyWire_optic_lobe_data
SWC_DIR=${OAK_BASE}
SYN_CSV=flywire_synapse_positions.csv
OUT_DIR=${OAK_BASE}/results_flywire_cv5_$(date +%Y%m%d)
CACHE_DIR=${OAK_BASE}/voxel_cache

mkdir -p $OUT_DIR

echo "============================================"
echo " FlyWire 5-fold CV (shape_only + shape_pos)"
echo " Output dir: ${OUT_DIR}"
echo "============================================"

# Generate the neuron CSV if it doesn't already exist
if [ ! -f flywire_optic_lobe_neurons.csv ]; then
    echo "[setup] Generating flywire_optic_lobe_neurons.csv ..."
    python3 setup/make_optic_lobe_csv.py \
        --dataset     flywire \
        --skeleton-dir ${SWC_DIR} \
        --min-per-class 300
fi

if [ ! -f "$SYN_CSV" ]; then
    echo "[WARN] $SYN_CSV not found — shape_pos will use soma+terminal fallback."
fi

# ── shape_only ────────────────────────────────────────────────────────────────
echo "[1/2] Training shape_only ..."
python3 -u train_optic_lobe_cv.py \
    --dataset     flywire \
    --model       shape_only \
    --no-limit \
    --epochs      40 \
    --folds       5 \
    --out-dir     ${OUT_DIR} \
    --cache-dir   ${CACHE_DIR}

# ── shape_pos ─────────────────────────────────────────────────────────────────
echo "[2/2] Training shape_pos ..."
python3 -u train_optic_lobe_cv.py \
    --dataset     flywire \
    --model       shape_pos \
    --no-limit \
    --epochs      40 \
    --folds       5 \
    --synapse-csv ${SYN_CSV} \
    --out-dir     ${OUT_DIR} \
    --cache-dir   ${CACHE_DIR}

echo ""
echo "Done. Results: ${OUT_DIR}"
