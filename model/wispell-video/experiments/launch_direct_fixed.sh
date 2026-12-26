#!/usr/bin/env bash
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
parent=${1:?Direct checkpoint}
arm=${2:?mel or mse}
source ../codec-standalone-v1/env.sh
export CUDA_VISIBLE_DEVICES=${3:?two GPU UUIDs}
[[ $arm == mel || $arm == mse ]]
export PYTHONPATH="$here/..:$here:$PWD/causal20:$PWD/../codec-standalone-v1/experiments:$PWD/../../audio-sft-v1/deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
root=$here/../Fixed14365-$arm
test -s "$parent" && test ! -e "$root" || exit 1
torchrun --standalone --nproc-per-node=2 "$here/train_audio_flow.py" \
  --codec ../music-sft-4l-frozen19968-v3/codec.pt --manifests ../codec-standalone-v1/args.json \
  --audio-set ../../audio-sft-v1/mixed-v1 --out "$root" --epochs 79 --log-every 10 --monitor-gpu \
  --direct-from "$parent" --span 257 --sequence 128 --batch 256 --accum 4 --large120 \
  --history-blocks 16 --warmup 1 --residual64 --rates 1 2 4 8 16 32 64 --seed 41 --workers 8 \
  --save 500 --tokenizer ../qwen-enc3/methodB/grouped_b/tokenizer --det-weight 2 --monitor-fsq \
  --archive-epochs 5 --mel-weight 0.2 --prefix-mix --schedule det --reset-prob 0.08333333333333333 --resume-epoch "$parent" --fixed-id-objective "$arm" --direct-resume-lr 1e-4 --max-steps 19365 > "$root.log" 2>&1 &
pid=$!
echo "$pid" > "$root.pid"
(
  export CUDA_VISIBLE_DEVICES=""
  while ! test -s "$root/metrics.jsonl"; do kill -0 "$pid" || exit 1; sleep 2; done
  until python3 -Bu "$here/sync_audio_dual.py" "$root" "$pid"; do
    kill -0 "$pid" || exit 1
    sleep 30
  done
) > "$root.sync.log" 2>&1 &
wait "$pid"
wait
