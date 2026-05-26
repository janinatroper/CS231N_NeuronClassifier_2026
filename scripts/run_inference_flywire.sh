#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# run_inference_flywire.sh — Run neuPrint-trained model on FlyWire skeletons
#
# Usage:
#   sbatch scripts/run_inference_flywire.sh
#
# Predictions saved to a unique date-stamped folder on OAK.
# ─────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=fw_inference
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --time=4:00:00
#SBATCH --output=/home/users/troper01/NeuronClassifier/logs/fw_inference_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=troper01@stanford.edu

module load py-pytorch/2.4.1_py312
pip install tqdm --quiet
cd ~/NeuronClassifier

OAK_BASE=/oak/stanford/groups/trc/data/Janina/MedullaClassifier
RESULTS_DIR=${OAK_BASE}/neuPrint_optic_lobe_data/results_cv5_40ep_20260524
CKPT_SHAPE=${RESULTS_DIR}/shape_only_final_model.pt
CKPT_POS=${RESULTS_DIR}/shape_pos_final_model.pt
FLYWIRE_SWC_DIR=${OAK_BASE}/flyWire_optic_lobe_data
TYPE_CSV=${OAK_BASE}/flyWire_optic_lobe_data/visual_neuron_types.csv
SYN_CSV=flywire_synapse_positions.csv
OUT_DIR=${OAK_BASE}/flyWire_optic_lobe_data/inference_neuprint_model_$(date +%Y%m%d)
CACHE_DIR=${OAK_BASE}/flyWire_optic_lobe_data/voxel_cache

mkdir -p $OUT_DIR logs

echo "============================================"
echo " FlyWire Inference (shape_only + shape_pos)"
echo " Results dir: ${RESULTS_DIR}"
echo " SWC dir    : ${FLYWIRE_SWC_DIR}"
echo " Output dir : ${OUT_DIR}"
echo "============================================"

if [ ! -f "$CKPT_SHAPE" ] || [ ! -f "$CKPT_POS" ]; then
    echo "[ERROR] One or both checkpoints not found:"
    echo "  shape_only: $CKPT_SHAPE"
    echo "  shape_pos : $CKPT_POS"
    exit 1
fi

SAMPLE_CSV=${OUT_DIR}/flywire_inference_sample.csv
NEURON_CSV=flywire_optic_lobe_neurons.csv

if [ ! -f "$SYN_CSV" ]; then
    echo "[WARN] $SYN_CSV not found — shape_pos will use soma+terminal fallback."
    echo "       Run setup/compute_flywire_synapse_positions.py to generate it."
fi

# ── Step 1: Stratified sample (shared types only, 20%, min 20 per class) ─────
echo "[1/2] Sampling FlyWire neurons ..."
python3 setup/sample_flywire_for_inference.py \
    --checkpoint    ${CKPT_SHAPE} \
    --type-csv      ${TYPE_CSV} \
    --neuron-csv    ${NEURON_CSV} \
    --frac          0.20 \
    --min-per-class 20 \
    --out           ${SAMPLE_CSV}

if [ $? -ne 0 ]; then
    echo "[ERROR] Sampling failed."
    exit 1
fi

# ── Step 2: Run inference on sample ──────────────────────────────────────────
echo "[2/2] Running inference ..."
python3 -u inference.py \
    --checkpoint  ${CKPT_SHAPE} ${CKPT_POS} \
    --swc-dir     ${FLYWIRE_SWC_DIR} \
    --dataset     flywire \
    --type-csv    ${TYPE_CSV} \
    --synapse-csv ${SYN_CSV} \
    --sample-csv  ${SAMPLE_CSV} \
    --out-dir     ${OUT_DIR} \
    --cache-dir   ${CACHE_DIR} \
    --top-k       5

echo ""
echo "Done. Results: ${OUT_DIR}"
