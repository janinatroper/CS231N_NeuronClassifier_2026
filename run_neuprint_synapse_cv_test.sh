#!/bin/bash
#SBATCH --job-name=np_syn_cv_test
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --time=00:15:00
#SBATCH --output=logs/np_syn_cv_test_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=troper01@stanford.edu

module load py-pytorch/2.4.1_py312
pip install matplotlib scikit-learn neuprint-python --quiet
cd ~/NeuronClassifier

SYN_CSV=neuprint_synapse_positions.csv

if [ ! -f "$SYN_CSV" ]; then
    echo "[ERROR] $SYN_CSV not found. Run compute_synapse_positions.py first."
    exit 1
fi

mkdir -p logs/test_run

python3 -u train_optic_lobe_cv.py \
  --dataset neuprint \
  --model shape_only \
  --limit 500 \
  --epochs 1 \
  --synapse-csv $SYN_CSV \
  --out-dir logs/test_run
