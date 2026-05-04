#!/bin/bash
#SBATCH --job-name=neuron_base
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/oak/stanford/groups/trc/data/Janina/MedullaClassifier/quick_baseline_%j.out

module load py-pytorch/2.4.1_py312
module load py-scikit-learn/1.5.1_py312
module load viz py-matplotlib/3.8.3_py312

cd ~/NeuronClassifier
python3 train_quick_baseline.py
