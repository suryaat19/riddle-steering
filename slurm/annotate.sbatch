#!/usr/bin/env bash
#SBATCH --job-name=rs-annotate
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#
# Stages 2 and 5 run the annotator (google/gemma-4-31B-it) locally, in 4-bit across the
# GPUs unless it fits in fp16. Set annot_backend=openrouter to go back to the API instead,
# in which case no GPU is needed and OPENROUTER_API_KEY must be set.
#   sbatch slurm/annotate.sbatch configs/telugu.yaml 2
#   sbatch slurm/annotate.sbatch configs/telugu.yaml 5

set -euo pipefail
CONFIG="${1:-configs/default.yaml}"
STAGE="${2:-2}"
mkdir -p slurm_logs

source "${VENV_PATH:-.venv}/bin/activate"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

case "$STAGE" in
  2) srun python scripts/02_annotate.py --config "$CONFIG" ;;
  5) srun python scripts/05_analyze.py --config "$CONFIG" ;;
  *) echo "stage must be 2 or 5" >&2; exit 1 ;;
esac
