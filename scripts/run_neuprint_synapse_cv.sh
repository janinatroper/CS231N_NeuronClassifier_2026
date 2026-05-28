#!/bin/bash
#SBATCH --job-name=np_syn_cv
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=48:00:00
#SBATCH --output=logs/np_syn_cv_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=troper01@stanford.edu

module load py-pytorch/2.4.1_py312
pip install matplotlib scikit-learn neuprint-python --quiet
cd ~/NeuronClassifier

OAK_RESULTS=/oak/stanford/groups/trc/data/Janina/MedullaClassifier/neuPrint_optic_lobe_data/results_cv5_40ep_$(date +%Y%m%d)
SYN_CSV=neuprint_synapse_positions.csv
mkdir -p $OAK_RESULTS

if [ ! -f "$SYN_CSV" ]; then
    echo "[ERROR] $SYN_CSV not found. Run: python3 setup/compute_synapse_positions.py"
    exit 1
fi

python3 -u train_optic_lobe_cv.py \
  --dataset neuprint \
  --model all \
  --no-limit \
  --epochs 40 \
  --synapse-csv $SYN_CSV \
  --shuffle-control \
  --out-dir $OAK_RESULTS
