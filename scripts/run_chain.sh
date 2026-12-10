#!/bin/bash
#SBATCH -J eeg_chain
#SBATCH -A bjor-delta-gpu
#SBATCH -p gpuA40x4
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --gpus-per-node=1 --mem=64g
#SBATCH -t 10:00:00
#SBATCH -o logs/chain_%j.out
# Runs every unfinished line of a queue file back to back inside ONE job, so the
# queue wait happens once. Skips tags that already have runs/<tag>/results.json.
# Submit from the repo root:  sbatch scripts/run_chain.sh experiments/queue1.txt
# Optional environment variables (see README):
#   EEG_DATA_ROOT  dataset folder (default: the course copy on Delta)
#   EEG_TASK1_ENV  script to source for Task 1 jobs (default: ./env.sh, which loads the course env)
#   EEG_TASK2_ENV  script to source for Task 2 jobs (default: venv/bin/activate)
#   HF_HOME        Hugging Face cache with CLIP and roberta-large (default: ./hf_cache)
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs runs
export HF_HOME="${HF_HOME:-$PWD/hf_cache}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi --query-gpu=name --format=csv,noheader
while IFS='|' read -r TAG SCRIPT ARGS; do
  [ -z "$TAG" ] && continue; case "$TAG" in \#*) continue;; esac
  [ -f "runs/$TAG/results.json" ] && continue
  echo "$(date '+%F %T') start $TAG" | tee -a logs/queue.log
  if [ "${SCRIPT#train_2b}" != "$SCRIPT" ]; then ENVSCRIPT="${EEG_TASK2_ENV:-venv/bin/activate}"; else ENVSCRIPT="${EEG_TASK1_ENV:-./env.sh}"; fi
  ( source "$ENVSCRIPT"; python -u "scripts/$SCRIPT" --out "runs/$TAG" $ARGS < /dev/null ) > "logs/c_${TAG}.out" 2>&1
  echo "$(date '+%F %T') end $TAG rc=$? $([ -f runs/$TAG/results.json ] && echo OK || echo NO_RESULTS)" | tee -a logs/queue.log
done < "${1:?usage: sbatch scripts/run_chain.sh experiments/queueN.txt}"
echo "$(date '+%F %T') chain finished" | tee -a logs/queue.log
