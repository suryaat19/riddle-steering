#!/usr/bin/env bash
#SBATCH --job-name=rs-generate
#SBATCH --partition=gpu
#SBATCH --gres=gpu:p100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#
# Stage 1 for one language.
#   sbatch slurm/generate.sbatch configs/telugu.yaml
#
# Partition and gres names differ per cluster; check with `sinfo -o "%P %G"`.

set -euo pipefail
CONFIG="${1:-configs/default.yaml}"
mkdir -p slurm_logs

module load cuda 2>/dev/null || true
source "${VENV_PATH:-.venv}/bin/activate"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$PWD/.hf}"
export TOKENIZERS_PARALLELISM=false

nvidia-smi
srun python scripts/01_generate.py --config "$CONFIG"
