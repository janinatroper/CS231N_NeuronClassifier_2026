#!/bin/bash
#SBATCH --job-name=flywire_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=logs/flywire_train_%j.log

module load py-pytorch/2.4.1_py312
pip install matplotlib scikit-learn --quiet
cd ~/NeuronClassifier

OAK_RESULTS=/oak/stanford/groups/trc/data/Janina/MedullaClassifier/flyWire_optic_lobe_data/results
mkdir -p $OAK_RESULTS

# Generate the CSV if it doesn't already exist
if [ ! -f flywire_optic_lobe_neurons.csv ]; then
    echo "[setup] Generating flywire_optic_lobe_neurons.csv ..."
    python3 setup/make_optic_lobe_csv.py --dataset flywire --min-per-class 300
fi

python3 -u train_optic_lobe_quick.py \
  --dataset flywire \
  --model all \
  --no-limit \
  --epochs 30 \
  --out-dir $OAK_RESULTS
