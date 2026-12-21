#!/bin/bash
#SBATCH --job-name=qemfi-GradSCF
#SBATCH --partition=gpu
#SBATCH --gres=gpu:5090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=runs/slurm-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
base=/home/chenghaoc/mace-3bpa-bj4xIF
python_bin="$base/.venv-gpu/bin/python"
export PYTHONPATH="$PWD/jax-deps:$PWD/gradscf-1.0.0/src:$PWD/deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$PWD/.jax-cache"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=/usr/local/cuda-12.8"
export PATH="/usr/local/cuda-12.8/bin:$PATH"
for lib in "$base"/.venv/lib/python3.11/site-packages/nvidia/*/lib; do
  export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done
export PYTHONWARNINGS=ignore
echo "Job $SLURM_JOB_ID | GradSCF CIS(D)-MACE | host=$(hostname) | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
"$python_bin" -u examples/witness_gradscf_qemfi.py configs/qemfi-acrolein-gradscf.yaml --device cuda
"$python_bin" -u -m cismace.training.trainer configs/qemfi-acrolein-gradscf.yaml
