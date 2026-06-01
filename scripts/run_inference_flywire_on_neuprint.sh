#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# run_inference_flywire_on_neuprint.sh
# FlyWire-trained model → neuPrint data (reverse cross-dataset transfer)
#
# Usage:
#   sbatch scripts/run_inference_flywire_on_neuprint.sh
# ─────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=fw2np_infer
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=/home/users/troper01/NeuronClassifier/logs/fw2np_inference_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=troper01@stanford.edu

module load py-pytorch/2.4.1_py312
pip install matplotlib scikit-learn tqdm --quiet
cd ~/NeuronClassifier
mkdir -p logs

FW=/oak/stanford/groups/trc/data/Janina/MedullaClassifier/flyWire_optic_lobe_data
NP=/oak/stanford/groups/trc/data/Janina/MedullaClassifier/neuPrint_optic_lobe_data

# Find the FlyWire CV results folder
FW_RESULTS=${FW}/results_flywire_cv5_20260527

python3 inference.py \
    --checkpoint  ${FW_RESULTS}/shape_only_final_model.pt \
                  ${FW_RESULTS}/shape_pos_final_model.pt \
    --swc-dir     ${NP}/skeletons \
    --sample-csv  neuprint_optic_lobe_neurons.csv \
    --dataset     neuprint \
    --synapse-csv neuprint_synapse_positions.csv \
    --cache-dir   ${NP}/voxel_cache \
    --out-dir     ${NP}/inference_flywire_model_on_neuprint
