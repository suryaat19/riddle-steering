#!/usr/bin/env bash
# Run every stage for one config, in order. Each stage is resumable, so re-running
# after an interruption picks up where it stopped.
#
#   ./scripts/run_all.sh configs/telugu.yaml
#   ./scripts/run_all.sh configs/telugu.yaml --config configs/kaggle/gpu_t4x2.yaml
#
# Anything after the first config is passed to every stage (more --config files, --set k=v).
set -euo pipefail

CONFIG="${1:-configs/default.yaml}"
shift || true
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"

echo "=== stage 1: generate traces"
python scripts/01_generate.py --config "$CONFIG" "$@"
echo "=== stage 2: annotate"
python scripts/02_annotate.py --config "$CONFIG" "$@"
echo "=== stage 3: extract vectors"
python scripts/03_extract.py --config "$CONFIG" "$@"
echo "=== stage 4: steer"
python scripts/04_steer.py --config "$CONFIG" "$@"
echo "=== stage 5: analyse"
python scripts/05_analyze.py --config "$CONFIG" "$@"
echo "=== done; results under runs/"
