#!/usr/bin/env bash
# Language models: three of them, each pruned with eight importance scores.
#
#   bash examples/llms/run_importance.sh
#   MODELS=Qwen/Qwen2.5-0.5B SCORES="activation-taylor angular" bash examples/llms/run_importance.sh
#
# DEVICE, OUTPUT and PYTHON change where it runs. Further options go to compare_importance.py.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

MODELS=${MODELS:-"Qwen/Qwen3-0.6B Qwen/Qwen2.5-0.5B NousResearch/Llama-3.2-1B"}
SCORES=${SCORES:-"trial-per-parameter activation-taylor activation-taylor-per-parameter angular
  weight-taylor weight-magnitude last-layer random-1 random-2 random-3"}

for model in $MODELS; do
  "${PYTHON:-python}" examples/llms/compare_importance.py "$model" --scores $SCORES \
    --device "${DEVICE:-auto}" --output "${OUTPUT:-outputs/benchmarks}" "$@"
done

"${PYTHON:-python}" examples/common/results.py --runs "${OUTPUT:-outputs/benchmarks}" --section llms
