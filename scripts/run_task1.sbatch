#!/bin/bash
#SBATCH --job-name=eeg_t1
#SBATCH --account=bjor-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --gpus-per-node=1 --mem=64g
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Submit from the repo root:
#   sbatch --export=ALL,TAG=r2_shared,ARGS="--heads shared --aug" scripts/run_task1.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs runs
source "${EEG_TASK1_ENV:-./env.sh}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -u scripts/train_task1.py --out "runs/${TAG}" ${ARGS:-}
