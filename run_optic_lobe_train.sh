#!/bin/bash
#SBATCH --job-name=optic_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=4:00:00
#SBATCH --output=logs/optic_train_%j.log

module load py-pytorch/2.4.1_py312
cd ~/NeuronClassifier

python3 train_optic_lobe_quick.py \
  --dataset neuprint \
  --model all \
  --limit 2000 \
  --epochs 5
