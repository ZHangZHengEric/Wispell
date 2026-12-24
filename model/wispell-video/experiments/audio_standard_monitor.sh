#!/usr/bin/env bash
# Run alongside a single residual64 torchrun from the trainer's working directory.
set -eu
root=${1:?training directory}
pid=${2:?torchrun pid}
here=$(cd "$(dirname "$0")" && pwd)
while ! test -s "$root/metrics.jsonl"; do
    kill -0 "$pid" || exit 1
    sleep 2
done
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
exec 9>"$root/trends.lock"
flock -n 9 || exit 1
(
    until nice -n 10 python3 -Bu "$here/audio_dual_probe.py" "$root" "$pid"; do
        kill -0 "$pid" || exit 1
        sleep 30
    done
) >>"$root.probe.log" 2>&1 &
probe=$!
until python3 -Bu "$here/sync_audio_dual.py" "$root" "$pid" >>"$root.trends.log" 2>&1; do
    kill -0 "$pid" || exit 1
    sleep 30
done
wait "$probe"
