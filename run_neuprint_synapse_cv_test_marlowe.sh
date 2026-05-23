#!/bin/sh
#SBATCH --job-name=np_syn_cv_test
#SBATCH -p batch
#SBATCH --nodes=1
#SBATCH -G 1
#SBATCH -A marlowe-m000246-test
#SBATCH --time=00:15:00
#SBATCH --output=logs/np_syn_cv_test_%j.log
#SBATCH --error=logs/np_syn_cv_test_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=troper01@stanford.edu

# TODO: verify correct Python/PyTorch module name on Marlowe with: module avail python
module load slurm
module load nvhpc
module load cudnn/cuda12/9.3.0.75
# module load python/3.12   # uncomment and adjust once you know the module name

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
  --limit 300 \
  --epochs 1 \
  --synapse-csv $SYN_CSV \
  --out-dir logs/test_run
