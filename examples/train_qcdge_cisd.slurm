#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --output=runs/slurm-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONWARNINGS=ignore
python_bin=/home/chenghaoc/mace-3bpa-bj4xIF/.venv-gpu/bin/python
echo "Job $SLURM_JOB_ID | QCDGE MACE-CIS(D) | host=$(hostname) | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
"$python_bin" -u examples/witness_mixed_cisd.py configs/qcdge-A9-20k-cisd.yaml --device cuda --batch 10 --large
"$python_bin" -u -m cismace.training.trainer configs/qcdge-A9-20k-cisd.yaml
