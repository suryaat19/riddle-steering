#!/usr/bin/env bash
# Run the pipeline over many languages, and optionally both reasoning variants.
#
# By default it goes stage by stage: every reasoning trace is generated first (stage 1
# for every language), then everything is annotated, then extraction, steering and
# analysis. Pass --order language to finish one language before starting the next,
# as run_all.sh does for a single config.
#
#   ./scripts/run_batch.sh                                  all 7 languages, default, all stages
#   ./scripts/run_batch.sh --stages 1                       just the traces, all languages
#   ./scripts/run_batch.sh --stages 1 --variant both        default and native traces
#   ./scripts/run_batch.sh --stages "2 3 4 5" telugu hindi  the rest, later, for two languages
#   ./scripts/run_batch.sh --order language tamil           one language end to end
#
# Options:
#   --variant default|native|both   which configs: configs/<lang>.yaml, configs/native/<lang>.yaml
#                                   (default: default; both runs every default config first)
#   --stages "1 2 3 4 5"            stages to run, in this order (default: all five)
#   --order stage|language          stage-major (default) or language-major
#   --profile FILE                  extra config layered over each language config (repeatable);
#                                   e.g. configs/kaggle/tpu_v5e8.yaml
#   --set KEY=VALUE                 config override passed to every stage (repeatable)
#   --dry-run                       print the commands in order without running them
#
# Every stage resumes from what is on disk, so re-running the same command after an
# interruption picks up where it stopped. Stages 2 and 5 run the annotator model locally
# (annot_backend: local), so they need the accelerator too. Before a native run, the riddle sample is
# copied from runs/<lang>_default/ when that exists, so both variants answer the same
# riddles. Both variants use the same annotator: the native configs do not override it.
set -euo pipefail

ALL_LANGS=(bengali gujarati hindi kannada malayalam tamil telugu)
VARIANT=default
STAGES="1 2 3 4 5"
ORDER=stage
DRY_RUN=0
PROFILES=()
OVERRIDES=()
OUT_DIR="${OUT_DIR:-runs}"     # must match out_dir in the configs
LANGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant) VARIANT="$2"; shift 2 ;;
    --stages)  STAGES="$2";  shift 2 ;;
    --order)   ORDER="$2";   shift 2 ;;
    --profile) PROFILES+=("$2"); shift 2 ;;
    --set)     OVERRIDES+=(--set "$2"); shift 2 ;;
    --dry-run) DRY_RUN=1;    shift ;;
    -h|--help) sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*)        echo "unknown option $1 (see --help)" >&2; exit 1 ;;
    *)         LANGS+=("$1"); shift ;;
  esac
done
[[ ${#LANGS[@]} -gt 0 ]] || LANGS=("${ALL_LANGS[@]}")

case "$VARIANT" in
  default) VARIANTS=(default) ;;
  native)  VARIANTS=(native) ;;
  both)    VARIANTS=(default native) ;;
  *) echo "--variant must be default, native or both" >&2; exit 1 ;;
esac
[[ "$ORDER" == stage || "$ORDER" == language ]] || {
  echo "--order must be stage or language" >&2; exit 1; }

declare -A SCRIPT=([1]=01_generate [2]=02_annotate [3]=03_extract [4]=04_steer [5]=05_analyze)
for stage in $STAGES; do
  [[ -n "${SCRIPT[$stage]:-}" ]] || { echo "unknown stage '$stage' (use 1-5)" >&2; exit 1; }
done
for profile in "${PROFILES[@]}"; do
  [[ -f "$profile" ]] || { echo "no profile at $profile" >&2; exit 1; }
done

config_for() {  # variant lang
  if [[ "$1" == native ]]; then echo "configs/native/$2.yaml"; else echo "configs/$2.yaml"; fi
}
for variant in "${VARIANTS[@]}"; do
  for lang in "${LANGS[@]}"; do
    config="$(config_for "$variant" "$lang")"
    [[ -f "$config" ]] || { echo "no config at $config" >&2; exit 1; }
  done
done

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"

run() {  # stage variant lang
  local stage="$1" variant="$2" lang="$3"
  local cmd=(python "scripts/${SCRIPT[$stage]}.py" --config "$(config_for "$variant" "$lang")")
  for profile in "${PROFILES[@]}"; do cmd+=(--config "$profile"); done
  cmd+=("${OVERRIDES[@]}")
  if [[ $DRY_RUN == 1 ]]; then echo "${cmd[*]}"; return; fi
  if [[ "$variant" == native ]]; then
    local src="$OUT_DIR/${lang}_default/sample_${lang}.jsonl"
    local dst="$OUT_DIR/${lang}_native/sample_${lang}.jsonl"
    if [[ -f "$src" && ! -f "$dst" ]]; then
      mkdir -p "$(dirname "$dst")"
      cp "$src" "$dst"
      echo "reusing the default run's riddle sample for $lang"
    fi
  fi
  echo "=== $lang $variant, stage $stage: ${SCRIPT[$stage]}"
  "${cmd[@]}"
}

if [[ "$ORDER" == stage ]]; then
  for stage in $STAGES; do
    for variant in "${VARIANTS[@]}"; do
      for lang in "${LANGS[@]}"; do run "$stage" "$variant" "$lang"; done
    done
  done
else
  for variant in "${VARIANTS[@]}"; do
    for lang in "${LANGS[@]}"; do
      for stage in $STAGES; do run "$stage" "$variant" "$lang"; done
    done
  done
fi
[[ $DRY_RUN == 1 ]] || echo "=== done; results under $OUT_DIR/<language>_<variant>/"
