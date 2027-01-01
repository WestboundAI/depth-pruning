#!/usr/bin/env bash
# CNNs: four ImageNet classifiers, each pruned with eight importance scores.
#
#   bash examples/cnns/run_importance.sh
#   MODELS=resnet50 SCORES="activation-taylor random-1" bash examples/cnns/run_importance.sh
#
# DEVICE, OUTPUT and PYTHON change where it runs. Further options go to compare_importance.py,
# such as --images DIR for your own ImageNet folder.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

MODELS=${MODELS:-"resnet50 mobilenet_v2 mobilenet_v3_small mobilenet_v3_large"}
SCORES=${SCORES:-"trial-per-parameter trial-per-mac activation-taylor activation-taylor-per-parameter
  weight-taylor weight-magnitude last-layer random-1 random-2 random-3"}

for model in $MODELS; do
  "${PYTHON:-python}" examples/cnns/compare_importance.py "$model" --scores $SCORES \
    --device "${DEVICE:-auto}" --output "${OUTPUT:-outputs/benchmarks}" "$@"
done

"${PYTHON:-python}" examples/common/results.py --runs "${OUTPUT:-outputs/benchmarks}" --section cnns
