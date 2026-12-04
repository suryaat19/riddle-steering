#!/usr/bin/env bash
#SBATCH --job-name=rs-steer
#SBATCH --partition=gpu
#SBATCH --gres=gpu:p100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#
# Stage 4, the longest GPU stage: with target: all it is ~5x the single-behaviour run
# (one shared control plus every behaviour at every non-zero alpha). Resumable: if it
# hits the walltime, or your partition caps it lower, submit again.
#   sbatch slurm/steer.sbatch configs/telugu.yaml

set -euo pipefail
CONFIG="${1:-configs/default.yaml}"
mkdir -p slurm_logs

module load cuda 2>/dev/null || true
source "${VENV_PATH:-.venv}/bin/activate"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$PWD/.hf}"
export TOKENIZERS_PARALLELISM=false

srun python scripts/04_steer.py --config "$CONFIG"
