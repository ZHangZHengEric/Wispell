#!/bin/bash
set -euo pipefail
base=$(cd "$(dirname "$0")/../.." && pwd)
data=${PACKED:?Set PACKED to the pretraining cache root}
export PYTHONPATH="$base/model:${PYTHONPATH:-}" MICRO_ROW_CE=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,4,7
run_name=wispell-4L-random-4096-dense1-q32
batch=6 accum=5 lr=0.0002 seed=44
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HOLDOUT="$base/configs/wispell-micro-4l-reserve.json"
case ${1:-} in
  100B) budget=(--max_steps 101726 --eval_steps 500 --save_steps 500) ;;
  20epochs) budget=(--num_train_epochs 20 --eval_steps 64 --save_steps 256) ;;
  grow89500)
    test -s init/expansion.json
    python -c 'import json; assert json.load(open("init/expansion.json"))["source"] == "checkpoint-89500" and json.load(open("init/config.json"))["num_hidden_layers"] == 12'
    budget=(--max_steps 12226 --eval_steps 500 --save_steps 500)
    run_name=wispell-micro-12L-q32-grow89500-8k-983k-1221
    batch=3 accum=10 lr=0.00005 seed=45
    ;;
  *) echo 'Choose 100B, 20epochs or grow89500'  >&2; exit 2 ;;
esac
export WISPELL_RUN_NAME=${WISPELL_RUN_NAME:-$run_name}
test -s init.ready
test ! -e formal.pid
test ! -e formal-out
python - <<'PY'
import os,subprocess,torch
from types import SimpleNamespace
from pathlib import Path
from wispell.holdout import split_blocks, PackedTokenDataset
ds=PackedTokenDataset(Path(os.environ['PACKED'])/'train',SimpleNamespace(name_or_path='init'),8192)
train,val=split_blocks(ds,os.environ['HOLDOUT'])
assert len(train)+len(val)==len(ds) and set(train.remap.values()).isdisjoint(val.indices)
assert set(train.remap)=={i for i in val.indices if i<len(train)}
assert len(set(train.remap.values()))==len(train.remap)
for j,r in enumerate(val.__getitems__([0,95])):
 assert (r['input_ids']==ds._sample(val.indices[[0,95][j]])['input_ids']).all()
print('validated holdout split',len(train),len(val), flush=True)
used=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
assert os.environ['CUDA_VISIBLE_DEVICES']=='0,3,4,7'
assert all(int(used[i])<128 for i in (0,3,4,7)),used
PY
echo $$ > formal.pid
exec torchrun --standalone --nproc-per-node=4 --no-python bash -c '
 export TRITON_CACHE_DIR="$1/triton/micro-rank-$LOCAL_RANK" TORCHINDUCTOR_CACHE_DIR="$1/inductor/micro-rank-$LOCAL_RANK"
 shift
 exec python -u -m wispell.train "$@"' micro "$PWD" \
 --stage pretrain --mix_holdout_file "$HOLDOUT" --train_file "$data/train" --validation_file "$data/validation" \
 --tokenizer_dir "$PWD/init" --init_from "$PWD/init" --output_dir "$PWD/formal-out" \
 --deepspeed "$base/configs/zero3-micro.json" --bf16 true --optim adamw_torch_fused \
 --attention_backend packed_sliding_flex --max_seq_length 8192 --moe_expert_backend grouped --gradient_checkpointing true \
 --per_device_train_batch_size "$batch" --per_device_eval_batch_size 1 --gradient_accumulation_steps "$accum" \
 "${budget[@]}" --warmup_steps 500 --learning_rate "$lr" --lr_scheduler_type cosine_with_min_lr --lr_scheduler_kwargs '{"min_lr_rate":0.1}' --max_grad_norm 1.0 --adam_beta2 0.95 --weight_decay 0.1 \
 --dataloader_num_workers 2 --dataloader_persistent_workers true \
 --eval_strategy steps --eval_on_start true \
 --save_strategy steps --save_total_limit 4 \
 --logging_nan_inf_filter false --logging_first_step true --logging_steps 1 --include_num_input_tokens_seen true --disable_tqdm true \
 --seed "$seed" --report_to none --run_name "$WISPELL_RUN_NAME"
