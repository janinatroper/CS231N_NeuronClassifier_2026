#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# run_bbox_train.sh — neuPrint bbox-norm training (shape_only + shape_pos)
#
# Usage:
#   sbatch scripts/run_bbox_train.sh
# ─────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=bbox_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=/home/users/troper01/NeuronClassifier/logs/bbox_train_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=troper01@stanford.edu

module load py-pytorch/2.4.1_py312
pip install matplotlib scikit-learn tqdm --quiet
cd ~/NeuronClassifier
mkdir -p logs

OUT=/oak/stanford/groups/trc/data/Janina/MedullaClassifier/neuPrint_optic_lobe_data/results_bbox_neuprint

python3 train_optic_lobe_cv.py \
    --dataset neuprint \
    --model shape_only \
    --epochs 40 \
    --no-limit \
    --synapse-csv neuprint_synapse_positions.csv \
    --bbox-norm \
    --out-dir ${OUT}

python3 train_optic_lobe_cv.py \
    --dataset neuprint \
    --model shape_pos \
    --epochs 40 \
    --no-limit \
    --synapse-csv neuprint_synapse_positions.csv \
    --bbox-norm \
    --out-dir ${OUT}
