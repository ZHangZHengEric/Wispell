#!/usr/bin/env bash
set -eu
# Run from the workspace root. The server can provide its existing env.sh.
if [[ -f ./env.sh ]]; then source ./env.sh; fi
data=${PACKED:-${data:?set PACKED to the token cache}}
init=${INIT:-$PWD/init}
export WISPELL_REPORT_TO=none PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MICRO_LOG_STEPS=1 WISPELL_MICRO_BENCH=1
for trial in "$@"; do
  IFS=- read -r stage batch recompute name <<< "$trial"
  test ! -e "$trial.log"
  if [[ $name == update* ]]; then
    export MICRO_ACCUM=$(( (200000 + 4*batch*8192 - 1) / (4*batch*8192) ))
  else
    unset MICRO_ACCUM
  fi
  if [[ $name == *CE ]]; then export MICRO_ROW_CE=1; else export MICRO_ROW_CE=0; fi
  export MICRO_ZERO=$stage MICRO_BATCH=$batch MICRO_RECOMPUTE=$recompute
  echo "$trial start $(date -Iseconds)"
  if bash scripts/pretrain_micro.sh "$data" "$init" "$PWD/test-$trial" "${BENCH_STEPS:-8}" > "$trial.log" 2>&1; then
     echo "$trial passed"
  else
     echo "$trial failed"
  fi
done
