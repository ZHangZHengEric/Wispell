#!/usr/bin/env bash
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
parent=${1:?Direct checkpoint}
dataset=${2:?snapshot}
source ../codec-standalone-v1/env.sh
export CUDA_VISIBLE_DEVICES=${3:?four GPU UUIDs}
test -s "$dataset/report.json"
export PYTHONPATH="$here/..:$here:$PWD/causal20:$PWD/../codec-standalone-v1/experiments:$PWD/../../audio-sft-v1/deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
root=$here/../${RUN_NAME:-Direct128-1kh-10ep}
test -s "$parent"
extra=()
log=$root
if [[ -n "${4:-}" ]];then
  test -s "$root/latest.pt"
  extra=(--resume-epoch "$root/latest.pt" --direct-lr-scale "$4")
  log=$root.resume-$(date +%s)
else
  test ! -e "$root"
  extra=(--direct-lr-scale "${DIRECT_LR_SCALE:-1}")
fi
torchrun --standalone --nproc-per-node=4 "$here/train_audio_flow.py" \
  --codec ../music-sft-4l-frozen19968-v3/codec.pt --manifests "$dataset/args.json" \
  --audio-set "$dataset" --out "$root" --epochs 10 --log-every 10 --monitor-gpu \
  --direct-from "$parent" --span 65 --sequence 128 --batch 256 --accum 2 --large120 \
  --history-blocks 16 --warmup 500 --peak-lr 1e-4 --direct-grad-clip "${DIRECT_GRAD_CLIP:-1}" \
  --residual64 --rates 1 2 4 8 16 32 64 128 --seed 41 --workers 8 \
  --save 500 --tokenizer ../qwen-enc3/methodB/grouped_b/tokenizer --det-weight 2 --monitor-fsq \
  --archive-epochs 1 --mel-weight 0.2 --prefix-mix --schedule det --reset-prob 0.08333333333333333 --direct-slots 128 "${extra[@]}" > "$log.log" 2>&1 &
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
