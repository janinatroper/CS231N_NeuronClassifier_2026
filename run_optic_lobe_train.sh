#!/bin/bash
#SBATCH --job-name=optic_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=logs/optic_train_%j.log

module load py-pytorch/2.4.1_py312
pip install matplotlib scikit-learn --quiet
cd ~/NeuronClassifier

OAK_RESULTS=/oak/stanford/groups/trc/data/Janina/MedullaClassifier/neuPrint_optic_lobe_data/results
mkdir -p $OAK_RESULTS

python3 -u train_optic_lobe_quick.py \
  --dataset neuprint \
  --model all \
  --no-limit \
  --epochs 30 \
  --out-dir $OAK_RESULTS
