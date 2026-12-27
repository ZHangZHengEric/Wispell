#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
unset FLOW_A FLOW_B FLOW_C FLOW_F2 FLOW_F3 FORK_FROM FLOW_CLIP STOP_STEP
export RUN_NAME=FlowG1-NoTime-15L-30min-50k
export WISPELL_BOUNDED_CACHE=0
parent="$PWD/causal20/direct128kh/Direct128-1kh-10ep-halfLR-clip3/latest.pt"
test "$parent" -ef "$(dirname "$parent")/epoch-10.pt"
gpus=$(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '($1<3 || $1==4) && $3<100 && $4==0 {g[$1]=$2} END{if(!g[0]||!g[1]||!g[2]||!g[4])exit 1;print g[0] "," g[1] "," g[2] "," g[4]}')
echo "$gpus"
exec taskset -c 0-39,80-119 bash causal20/flowG1-30m-15L-noTime-50k/experiments/launch_g1_stage.sh "$gpus" "$parent" "$PWD/causal20/overfit30m-F6B-200ep/data" "$@"
