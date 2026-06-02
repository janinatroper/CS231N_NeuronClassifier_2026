#!/bin/bash
#SBATCH --job-name=fw2np_bbox
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=4:00:00
#SBATCH --output=/home/users/troper01/NeuronClassifier/logs/fw2np_bbox_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=troper01@stanford.edu

module load py-pytorch/2.4.1_py312
cd ~/NeuronClassifier

MODEL=/oak/stanford/groups/trc/data/Janina/MedullaClassifier/neuPrint_optic_lobe_data/results_bbox_neuprint/shape_only_final_model.pt
OUT=/oak/stanford/groups/trc/data/Janina/MedullaClassifier/neuPrint_optic_lobe_data/results_fw2np_bbox
SAMPLE=flywire_right_shared.csv

# Step 1: build filtered sample CSV (right lobe + shared classes only)
echo "Building filtered FlyWire sample CSV..."
python3 scripts/make_flywire_sample.py \
    --flywire-csv flywire_optic_lobe_neurons.csv \
    --neuprint-model ${MODEL} \
    --out ${SAMPLE}

# Step 2: run inference on filtered sample
echo "Running inference..."
python3 inference.py \
    --checkpoint ${MODEL} \
    --swc-dir /oak/stanford/groups/trc/data/Janina/MedullaClassifier/flyWire_optic_lobe_data \
    --dataset flywire \
    --sample-csv ${SAMPLE} \
    --bbox-norm \
    --cache-dir /oak/stanford/groups/trc/data/Janina/MedullaClassifier/flyWire_optic_lobe_data/voxel_cache_bbox \
    --out-dir ${OUT}_filtered
