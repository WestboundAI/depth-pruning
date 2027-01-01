#!/usr/bin/env bash
# Which channels go: the width scorers, on four detectors whose removals can also drop channels.
#
#   1. Each removal that must drop channels, tried alone on the untouched model.
#   2. Whole runs ranked by trial removal, where only the width scorer differs.
#
#   bash examples/Yolov/run_channels.sh
#   MODELS=yolov8n RUN_MODELS="" bash examples/Yolov/run_channels.sh
#
# DEVICE, OUTPUT and PYTHON change where it runs. Further options go to compare_importance.py.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

MODELS=${MODELS-"yolov5nu yolov8n yolo11n yolo26n"}
RUN_MODELS=${RUN_MODELS-"yolov5nu yolov8n"}
WIDTHS=${WIDTHS:-"aligned one-by-one weight-taylor weight-magnitude random-1 random-2 random-3"}

for model in $MODELS; do
  "${PYTHON:-python}" examples/Yolov/compare_importance.py "$model" --channels $WIDTHS \
    --device "${DEVICE:-auto}" --output "${OUTPUT:-outputs/benchmarks}" "$@"
done
for model in $RUN_MODELS; do
  for width in $WIDTHS; do
    "${PYTHON:-python}" examples/Yolov/compare_importance.py "$model" --scores trial-per-parameter --width "$width" \
      --device "${DEVICE:-auto}" --output "${OUTPUT:-outputs/benchmarks}" "$@"
  done
done

"${PYTHON:-python}" examples/common/results.py --runs "${OUTPUT:-outputs/benchmarks}" --section channels
