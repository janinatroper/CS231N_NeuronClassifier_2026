#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# run_inference_right.sh — neuPrint model → FlyWire right-hemisphere inference
#
# Usage:
#   sbatch scripts/run_inference_right.sh
# ─────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=fw_inference
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=/home/users/troper01/NeuronClassifier/logs/fw_inference_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=troper01@stanford.edu

module load py-pytorch/2.4.1_py312
pip install matplotlib scikit-learn tqdm --quiet
cd ~/NeuronClassifier
mkdir -p logs

NP=/oak/stanford/groups/trc/data/Janina/MedullaClassifier/neuPrint_optic_lobe_data/results_cv5_40ep_20260524
FW=/oak/stanford/groups/trc/data/Janina/MedullaClassifier/flyWire_optic_lobe_data

python3 inference.py \
    --checkpoint  ${NP}/shape_only_final_model.pt \
                  ${NP}/shape_pos_final_model.pt \
    --swc-dir     ${FW} \
    --sample-csv  flywire_right_38types.csv \
    --dataset     flywire \
    --synapse-csv flywire_synapse_positions.csv \
    --cache-dir   ${FW}/voxel_cache \
    --out-dir     ${FW}/inference_neuprint_on_flywire_right_38types
