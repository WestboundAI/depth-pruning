#!/usr/bin/env bash
# Which channels go: the width scorers, on three MobileNets whose removals can also drop channels.
# Each removal that must drop channels is tried alone on the untouched model.
#
#   bash examples/cnns/run_channels.sh
#   MODELS=mobilenet_v2 WIDTHS="aligned random-1" bash examples/cnns/run_channels.sh
#
# DEVICE, OUTPUT and PYTHON change where it runs. Further options go to compare_importance.py.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

MODELS=${MODELS:-"mobilenet_v2 mobilenet_v3_small mobilenet_v3_large"}
WIDTHS=${WIDTHS:-"aligned one-by-one weight-taylor weight-magnitude random-1 random-2 random-3"}

for model in $MODELS; do
  "${PYTHON:-python}" examples/cnns/compare_importance.py "$model" --channels $WIDTHS \
    --device "${DEVICE:-auto}" --output "${OUTPUT:-outputs/benchmarks}" "$@"
done

"${PYTHON:-python}" examples/common/results.py --runs "${OUTPUT:-outputs/benchmarks}" --section channels
