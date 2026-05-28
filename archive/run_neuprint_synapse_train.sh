#!/bin/bash
#SBATCH --job-name=np_syn_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=logs/np_syn_train_%j.log

module load py-pytorch/2.4.1_py312
pip install matplotlib scikit-learn neuprint-python --quiet
cd ~/NeuronClassifier

OAK_RESULTS=/oak/stanford/groups/trc/data/Janina/MedullaClassifier/neuPrint_optic_lobe_data/results_synapse
SYN_CSV=neuprint_synapse_positions.csv
mkdir -p $OAK_RESULTS

# Synapse positions must be pre-computed — run compute_synapse_positions.py first
if [ ! -f "$SYN_CSV" ]; then
    echo "[ERROR] $SYN_CSV not found."
    echo "Run this first on the login node:"
    echo "  python compute_synapse_positions.py"
    exit 1
fi

python3 -u train_optic_lobe_quick.py \
  --dataset neuprint \
  --model all \
  --no-limit \
  --epochs 30 \
  --synapse-csv $SYN_CSV \
  --out-dir $OAK_RESULTS
