#!/usr/bin/env bash
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source ../codec-standalone-v1/env.sh
export CUDA_VISIBLE_DEVICES=${1:?GPU UUIDs}
parent=${2:?Direct checkpoint}
dataset=${3:?snapshot}
root=$here/../${RUN_NAME:?G1 run name}
shape=(512 15)
ranks=4
batch=512
accum=1
extra=(--flow-time-sampling uniform --direct-tokens --full-latent-flow --flow-ema 0.999 --continuous-flow --flow-grad-clip 1.5 --max-steps 50000)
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
python3 -c 'import sys, torch; n=int(sys.argv[1]); assert torch.cuda.device_count()==n and all(torch.cuda.mem_get_info(i)[0]>29*1024**3 for i in range(n))' "$ranks"
torchrun --standalone --nproc-per-node="$ranks" "$here/train_audio_flow.py" \
 --codec ../music-sft-4l-frozen19968-v3/codec.pt --manifests "$dataset/args.json" \
 --audio-set "$dataset" --out "$root" --epochs 8334 --log-every 6 --monitor-gpu \
 --fresh-flow-from "$root.parent.pt" --span 65 --sequence 128 --batch "$batch" --accum "$accum" --large120 \
 --isolate-flow --flow-shape "${shape[@]}" --flow-qk-norm --history-blocks 16 --warmup 1000 --peak-lr 5e-5 \
 --residual64 --rates 1 2 4 8 16 32 64 128 --seed 41 --workers 5 --save 500 \
 --tokenizer ../qwen-enc3/methodB/grouped_b/tokenizer --monitor-fsq --archive-epochs 0 \
 --f6b-reference "$here/../../overfit30m-F6B-200ep/source.pt" --period-weight 0.04 --wave-mse-weight 40 --mrstft-weight 1 --mel-weight 0.05 --prefix-mix --schedule det --reset-prob 0.08333333333333333 --direct-slots 128 "${extra[@]}" > "$log.log" 2>&1 &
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
