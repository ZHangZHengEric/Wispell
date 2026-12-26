#!/usr/bin/env bash
# Run from wispell-audio-fsq. The working snapshot has experiments/ and wispell_video/.
set -eo pipefail
source ../codec-standalone-v1/env.sh
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$here/..:$here:$PWD/causal20:$PWD/../codec-standalone-v1/experiments:$PWD/../../audio-sft-v1/deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=${1:?two GPU UUIDs}
root=$here/../Direct40K-Stage1
extra=()
log=$root.log
sync_log=$root.trends.log
if [[ -n "${3:-}" ]]; then
  checkpoint=$root/epoch-$3.pt
  test "$checkpoint" -ef "$root/latest.pt"
  test -s "$root/trends.id"
  test -s "$root/trends.step"
  step=$(python3 -c 'import torch,sys; print(torch.load(sys.argv[1],map_location="cpu",mmap=True,weights_only=True)["step"])' "$checkpoint")
  [[ $(cat "$root/trends.step") == "$step" ]]
  extra=(--resume-epoch "$checkpoint" --direct-resume-lr "${4:?LR}" --max-steps "$((step+${5:?additional steps}))")
  log=$root.resume-$step.log
  sync_log=$root.resume-$step.trends.log
  test ! -e "$log"
else
  test ! -e "$root"
fi
test -s "$HOME/.config/shiyan/swanlab.token" || test -n "${SWANLAB_API_KEY:-}"
torchrun --standalone --nproc-per-node=2 "$here/train_audio_flow.py" \
  --codec ../music-sft-4l-frozen19968-v3/codec.pt --manifests ../codec-standalone-v1/args.json \
  --audio-set ../../audio-sft-v1/mixed-v1 --out "$root" --epochs 79 --log-every 10 --monitor-gpu \
  --direct-from "${2:?parent checkpoint}" --span 257 --sequence 128 --batch 256 --accum 4 --large120 \
  --history-blocks 16 --warmup 1 --residual64 --rates 1 2 4 8 16 32 64 --seed 41 --workers 8 \
  --save 500 --tokenizer ../qwen-enc3/methodB/grouped_b/tokenizer --det-weight 2 --monitor-fsq \
  --archive-epochs 5 --mel-weight 0.2 --prefix-mix --schedule det --reset-prob 0.08333333333333333 "${extra[@]}" > "$log" 2>&1 &
pid=$!
echo "$pid" > "$root.pid"
(
  export CUDA_VISIBLE_DEVICES=""
  while ! test -s "$root/metrics.jsonl"; do kill -0 "$pid" || exit 1; sleep 2; done
  until python3 -Bu "$here/sync_audio_dual.py" "$root" "$pid"; do
    kill -0 "$pid" || exit 1
    sleep 30
  done
) > "$sync_log" 2>&1 &
wait "$pid"
wait
