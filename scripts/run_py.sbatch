#!/bin/bash
#SBATCH --account=bjor-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --gpus-per-node=1 --mem=64g
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Submit from the repo root:
#   sbatch -J eeg_2a --export=ALL,SCRIPT=clip_2a.py,ARGS="--out runs/clip2a" scripts/run_py.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs runs
source "${EEG_TASK2_ENV:-venv/bin/activate}"
export HF_HOME="${HF_HOME:-$PWD/hf_cache}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi --query-gpu=name --format=csv,noheader
python -u "scripts/${SCRIPT}" ${ARGS:-}
