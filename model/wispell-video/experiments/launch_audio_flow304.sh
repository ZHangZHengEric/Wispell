#!/usr/bin/env bash
# Run in wispell-audio-fsq, with this snapshot and wispell_video/ next to the launcher.
set -eo pipefail
source ../codec-standalone-v1/env.sh
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$here:$PWD/causal20:$PWD/../codec-standalone-v1/experiments:$PWD/../../audio-sft-v1/deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${1:?four GPU UUIDs}
root=$here/AudioFlow304M-W16-QKNorm
test ! -e "$root"
python3 - <<'PY'
import sys
sys.path.pop(0)
import torch
from test_causal_audio import test_decoder_only_mel, test_history_window
torch.set_num_threads(3)
test_decoder_only_mel()
test_decoder_only_mel(decoder_only=False)
test_history_window()
print("gradient and history checks passed")
assert torch.cuda.device_count()==4
for i in range(4):
    assert torch.cuda.mem_get_info(i)[0] > 29*1024**3
from wispell_video.causal_audio import CausalAudioTokenizer
with torch.device("meta"):
    m = CausalAudioTokenizer(128, mode_marker=True, slots=64, residual=True, large120=True, isolate_flow=True, flow_shape=(1024,24), history_blocks=16, flow_qk_norm=True)
print("flow params",sum(p.numel() for n,p in m.named_parameters() if n.startswith(("flow.", "dec_read.", "base_condition."))))
PY
torchrun --standalone --nproc-per-node=4 "$here/train_audio_flow.py" \
  --codec ../music-sft-4l-frozen19968-v3/codec.pt --manifests ../codec-standalone-v1/args.json \
  --audio-set ../../audio-sft-v1/mixed-v1 --out "$root" --epochs 100 --log-every 10 --monitor-gpu \
  --sweep-refs compare20/final --span 257 --sequence 128 --batch 128 --accum 4 --large120 \
  --isolate-flow --flow-shape 1024 24 --history-blocks 16 --flow-mel-weight 0.05 \
  --flow-qk-norm --flow-peak-lr 0.0001 --peak-lr 0.0003 --warmup 3000 --residual64 --rates 1 2 4 8 16 32 64 --seed 41 --workers 8 \
  --save 500 --tokenizer ../qwen-enc3/methodB/grouped_b/tokenizer --det-weight 2 --monitor-fsq \
  --archive-epochs 5 --mel-weight 0.2 --prefix-mix --schedule det --reset-prob 0.08333333333333333 > "$root.log" 2>&1 &
pid=$!
echo "$pid" > "$root.pid"
bash "$here/audio_standard_monitor.sh" "$root" "$pid" &
bash "$here/monitor_audio_flow304.sh" "${CUDA_VISIBLE_DEVICES##*,}" >"$here/diagnostics.log" 2>&1 &
wait "$pid"
wait
