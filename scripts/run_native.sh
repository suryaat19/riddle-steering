#!/usr/bin/env bash
# Native-reasoning experiment: the same pipeline, with the model told to reason in
# the riddle's language (configs/native/<language>.yaml). Kept apart from the main
# runs so it can be started once those are finished. Outputs go to
# runs/<language>_native/, next to runs/<language>_default/.
#
#   ./scripts/run_native.sh                      every language, every stage
#   ./scripts/run_native.sh telugu hindi         just these languages
#   STAGES="1" ./scripts/run_native.sh           native traces only (inference)
#   STAGES="2 3 4 5" ./scripts/run_native.sh     the experiments on those traces, later
#
# Shorthand for run_batch.sh --variant native, which also accepts --order language.
set -euo pipefail
exec "$(dirname "$0")/run_batch.sh" --variant native --stages "${STAGES:-1 2 3 4 5}" "$@"
