#!/usr/bin/env bash
# Speech: a CTC encoder and an encoder-decoder, each pruned with seven importance scores.
#
#   bash examples/speech_models/run_importance.sh
#   MODELS=openai/whisper-small SCORES="activation-taylor random-1" bash examples/speech_models/run_importance.sh
#
# DEVICE, OUTPUT and PYTHON change where it runs. Further options go to compare_importance.py.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

MODELS=${MODELS:-"facebook/wav2vec2-base-960h openai/whisper-small"}
SCORES=${SCORES:-"trial-per-parameter activation-taylor activation-taylor-per-parameter
  weight-taylor weight-magnitude last-layer random-1 random-2 random-3"}

for model in $MODELS; do
  "${PYTHON:-python}" examples/speech_models/compare_importance.py "$model" --scores $SCORES \
    --device "${DEVICE:-auto}" --output "${OUTPUT:-outputs/benchmarks}" "$@"
done

"${PYTHON:-python}" examples/common/results.py --runs "${OUTPUT:-outputs/benchmarks}" --section speech
