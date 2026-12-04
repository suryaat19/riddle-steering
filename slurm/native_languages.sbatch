#!/usr/bin/env bash
#SBATCH --job-name=rs-native-array
#SBATCH --partition=gpu
#SBATCH --gres=gpu:p100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --array=0-6
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err
#
# Native-reasoning traces (stage 1) for all seven languages, one P100 each. Run once
# the main experiment is finished; later stages: STAGES="2 3 4 5" scripts/run_native.sh
#   sbatch slurm/native_languages.sbatch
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
STAGES=1 srun ./scripts/run_native.sh "$LANG"
