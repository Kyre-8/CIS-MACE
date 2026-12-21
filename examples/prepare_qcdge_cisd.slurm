#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=runs/prepare-cisd-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
python_bin=/home/chenghaoc/mace-3bpa-bj4xIF/.venv-gpu/bin/python
"$python_bin" -u examples/prepare_cisd_integrals.py data/qcdge_A9_20k_seed0/singlets.npz \
    data/qcdge_A9_20k_seed0_cisd --workers "$SLURM_CPUS_PER_TASK"
