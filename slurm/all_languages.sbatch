#!/usr/bin/env bash
#SBATCH --job-name=rs-gen-array
#SBATCH --partition=gpu
#SBATCH --gres=gpu:p100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --array=0-6
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err
#
# Stage 1 for all seven languages in parallel, one P100 each.
#   sbatch slurm/all_languages.sbatch
#
# Add %2 to the array spec (--array=0-6%2) to cap how many run at once.

set -euo pipefail
mkdir -p slurm_logs

LANGS=(bengali gujarati hindi kannada malayalam tamil telugu)
LANG="${LANGS[$SLURM_ARRAY_TASK_ID]}"

module load cuda 2>/dev/null || true
source "${VENV_PATH:-.venv}/bin/activate"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$PWD/.hf}"
export TOKENIZERS_PARALLELISM=false

echo "language: $LANG"
srun python scripts/01_generate.py --config "configs/$LANG.yaml"
