#!/usr/bin/env bash
# Run from the data root under one lock. Never publish an unchecked build.
set -euo pipefail
exec 9>pipeline.lock
flock -n 9
export PYTHONPATH="$PWD/model:$PWD/deps${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
: "${TOKENIZER:?Set TOKENIZER to a local Wispell tokenizer folder}"
test ! -e mixed-v1
echo "Waiting for existing downloads, then verifying the manifest"
flock download.lock python3 -u scripts/audio_sft/download.py
echo "Preparing audio conversations"
stage="candidate-$(date +%Y%m%d-%H%M%S)"
python3 -u scripts/audio_sft/build.py --tokenizer "$TOKENIZER" --output "$stage"
python3 -u scripts/audio_sft/check.py --tokenizer "$TOKENIZER" "$stage"
mv -T "$stage" mixed-v1
echo "Published mixed-v1"
