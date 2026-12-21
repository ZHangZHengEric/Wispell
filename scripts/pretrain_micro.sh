#!/usr/bin/env bash
# Start only when the four GPUs have been released. No scheduler or automatic handoff.
set -euo pipefail
if [[ $# -ne 4 || ! $4 =~ ^([1-9][0-9]*|20epochs)$ ]]; then
  echo "Usage: bash scripts/pretrain_micro.sh PACKED_ROOT WIDENED_CHECKPOINT OUTPUT_DIR OPTIMIZER_STEPS|20epochs" >&2
  exit 2
fi
data=$1
init=$2
out=$3
if [[ $4 == 20epochs ]]; then
  budget=(--num_train_epochs 20 --warmup_steps 1000)
  MICRO_BATCH=${MICRO_BATCH:-6}
else
  budget=(--max_steps "$4" --warmup_ratio 0.03)
fi
initial=(--init_from "$init")
if [[ -n ${MICRO_RESUME:-} ]]; then
  initial=(--resume_from_checkpoint "$MICRO_RESUME")
fi
root=$(cd "$(dirname "$0")/.." && pwd)
case ${MICRO_ZERO:-3} in
  2) ds_config="$root/configs/zero2.json" ;;
  3) ds_config="$root/configs/zero3-micro.json" ;;
  *) exit 2 ;;
esac
case ${MICRO_BATCH:-1} in
  1) batch=1; accum=2 ;;
  2|3|4|5|6|7|8) batch=$MICRO_BATCH; accum=1 ;;
  *) exit 2 ;;
esac
if [[ -n ${MICRO_ACCUM:-} ]]; then
  [[ $MICRO_ACCUM =~ ^[1-9][0-9]*$ ]] || exit 2
  accum=$MICRO_ACCUM
elif [[ $4 == 20epochs ]]; then
  accum=$(( (200000 + 4*batch*8192 - 1) / (4*batch*8192) ))
fi
tokens=$((4 * batch * accum * 8192))
if [[ $4 == 20epochs && $tokens -lt 200000 ]]; then
  echo "Require at least 200000 tokens per optimizer update" >&2
  exit 2
fi
echo "Micro batch=$batch accumulation=$accum tokens_per_update=$tokens"
export PYTHONPATH="$root/model${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,3,4,7}
export WISPELL_REPORT_TO=${WISPELL_REPORT_TO:-swanlab}
export NPROC_PER_NODE=4
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
python - "$init" "$data" <<'PY'
import hashlib, json, sys
from pathlib import Path
init, data = map(Path, sys.argv[1:])
cfg = json.loads((init / "config.json").read_text())
if cfg["model_type"] != "wispell_moe" or cfg["hidden_size"] not in (3072, 4096):
    raise SystemExit("Expected Micro 4096 or fallback 3072 checkpoint")
if cfg["hidden_size"] == 4096 and cfg.get("dense_prefix_layers", 0) != 1:
    raise SystemExit("Micro 4096 requires a converted dense-first checkpoint")
if cfg.get("max_position_embeddings", 0) < 8192:
    raise SystemExit("Micro requires at least 8192 positions")
checksum = hashlib.sha256((init / "tokenizer.json").read_bytes()).hexdigest()
for split in ("train", "validation"):
    manifest = json.loads((data / split / "manifest.json").read_text())
    if manifest["positions"] < 8192:
        raise SystemExit(f"Insufficient tokens in {split} cache")
    if manifest["tokenizer_sha256"] != checksum:
        raise SystemExit(f"Tokenizer differs from {split} cache")
PY
save=(--save_strategy steps --save_steps 500)
if [[ ${WISPELL_MICRO_BENCH:-0} == 1 ]]; then
  [[ $4 != 20epochs && $4 -le 30 && -z ${MICRO_RESUME:-} ]] || exit 2
  save=(--save_strategy no)
  if [[ -n ${MICRO_BENCH_WARMUP:-} ]]; then
    budget=(--max_steps "$4" --warmup_steps "$MICRO_BENCH_WARMUP")
  fi
fi
exec torchrun --standalone --nproc-per-node=4 --no-python bash -c '
  export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$HOME/.triton/cache}/micro-rank-$LOCAL_RANK"
  export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor}/micro-rank-$LOCAL_RANK"
  exec python -m wispell.train "$@"
' micro \
  --stage pretrain --train_file "$data/train" --validation_file "$data/validation" \
  --tokenizer_dir "$init" "${initial[@]}" --output_dir "$out" \
  --deepspeed "$ds_config" --bf16 true --optim adamw_torch_fused \
  --attention_backend packed_sliding_flex --max_seq_length 8192 \
  --moe_expert_backend grouped --gradient_checkpointing "${MICRO_RECOMPUTE:-true}" \
  --per_device_train_batch_size "$batch" --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps "$accum" "${budget[@]}" \
  --learning_rate 0.00005 --lr_scheduler_type cosine \
  --dataloader_num_workers 2 --dataloader_persistent_workers true \
  --eval_strategy steps --eval_steps 500 "${save[@]}" \
  --save_total_limit 2 --logging_first_step true --logging_steps "${MICRO_LOG_STEPS:-10}" \
  --include_num_input_tokens_seen true --disable_tqdm true --seed 44 \
  --report_to "$WISPELL_REPORT_TO" --run_name "${WISPELL_RUN_NAME:-$(basename "$out")}"
