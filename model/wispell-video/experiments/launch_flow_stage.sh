#!/usr/bin/env bash
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source ../codec-standalone-v1/env.sh
export CUDA_VISIBLE_DEVICES=${1:?GPU UUIDs}
parent=${2:?Direct checkpoint}
dataset=${3:?snapshot}
root=$here/../${RUN_NAME:-Flow304-Direct128-1kh}
extra=()
shape=(1024 24)
if [[ ${FLOW_A:-0} == 1 || ${FLOW_B:-0} == 1 ]]; then
  shape=(512 10)
  extra+=(--flow-adaln --flow-ema 0.999)
fi
if [[ ${FLOW_B:-0} == 1 ]]; then
  : "${RUN_NAME:?use an independent B run}"
  # Run all ten epochs unless a short comparison explicitly sets an absolute cap.
  extra+=(--rollout-two --flow-grad-clip "${FLOW_CLIP:-1.5}" --max-steps "${STOP_STEP:-0}")
fi
log=$root
if [[ ${4:-} == --resume ]]; then
  test -s "$root/latest.pt" && test -s "$root.parent.pt" || exit 1
  if test -s "$root.pid" && kill -0 "$(cat "$root.pid")" 2>/dev/null; then
    echo "Flow job still running" >&2
    exit 1
  fi
  extra+=(--resume-epoch "$root/latest.pt")
  log=$root.resume-$(date +%s)
else
  test ! -e "$root"
  test -s "$parent"
  cp "$parent" "$root.parent.pt"
fi
export PYTHONPATH="$here/..:$here:$PWD/causal20:$PWD/../codec-standalone-v1/experiments:$PWD/../../audio-sft-v1/deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
python3 -c 'import torch; assert torch.cuda.device_count()==2 and all(torch.cuda.mem_get_info(i)[0]>29*1024**3 for i in range(2))'
torchrun --standalone --nproc-per-node=2 "$here/train_audio_flow.py" \
 --codec ../music-sft-4l-frozen19968-v3/codec.pt --manifests "$dataset/args.json" \
 --audio-set "$dataset" --out "$root" --epochs 10 --log-every 10 --monitor-gpu \
 --fresh-flow-from "$root.parent.pt" --span 65 --sequence 128 --batch 128 --accum 8 --large120 \
 --isolate-flow --flow-shape "${shape[@]}" --flow-qk-norm --history-blocks 16 --warmup 3000 --peak-lr 5e-5 \
 --residual64 --rates 1 2 4 8 16 32 64 128 --seed 41 --workers 5 --save 500 \
 --tokenizer ../qwen-enc3/methodB/grouped_b/tokenizer --monitor-fsq --archive-epochs 1 \
 --mel-weight 0.05 --prefix-mix --schedule det --reset-prob 0.08333333333333333 --direct-slots 128 "${extra[@]}" > "$log.log" 2>&1 &
pid=$!
echo "$pid" > "$root.pid"
(
 export CUDA_VISIBLE_DEVICES=""
 while ! test -s "$root/metrics.jsonl"; do kill -0 "$pid" || exit 1; sleep 2; done
 until python3 -Bu "$here/sync_audio_dual.py" "$root" "$pid"; do
   kill -0 "$pid" || exit 1
   sleep 30
 done
) > "$log.sync.log" 2>&1 &
wait "$pid"
wait
