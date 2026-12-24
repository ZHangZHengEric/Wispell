#!/usr/bin/env bash
set -e
source ../codec-standalone-v1/env.sh
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$here:$PWD/causal20:$PWD/../codec-standalone-v1/experiments:$PWD/../../audio-sft-v1/deps:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=${1:?GPU UUID} WISPELL_REPLAY_BATCH=2 OMP_NUM_THREADS=1
root=$here/AudioFlow304M-W16-EncoderMel
pid=$(cat "$root.pid")
mkdir -p "$here/diagnostics"
exec 9>"$here/diagnostics/monitor.lock"
flock -n 9 || exit 1
while ! test -d "$root"; do
  kill -0 "$pid" 2>/dev/null || exit 1
  sleep 2
done
test -L "$root/diagnostics.jsonl" || ln -s "$here/diagnostics/diag.jsonl" "$root/diagnostics.jsonl"
while kill -0 "$pid" 2>/dev/null; do
  if test -s "$root/metrics.jsonl" && grep -q '"step": 990,' "$root/metrics.jsonl"; then
    nice -n 10 python3 -Bu "$here/audio_flow_diagnostics.py" --refs causal20/listen10 \
        --codec ../music-sft-4l-frozen19968-v3/codec.pt "$here/diagnostics=$root" && break
  fi
  sleep 30
done
