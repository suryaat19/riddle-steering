#!/usr/bin/env bash
#SBATCH --job-name=rs-extract
#SBATCH --partition=gpu
#SBATCH --gres=gpu:p100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#
# Stage 3. Needs more host RAM than the other stages because hidden states are
# reduced on the CPU.
#   sbatch slurm/extract.sbatch configs/telugu.yaml

set -euo pipefail
CONFIG="${1:-configs/default.yaml}"
mkdir -p slurm_logs

module load cuda 2>/dev/null || true
source "${VENV_PATH:-.venv}/bin/activate"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$PWD/.hf}"
export TOKENIZERS_PARALLELISM=false

srun python scripts/03_extract.py --config "$CONFIG"
