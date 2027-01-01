#!/usr/bin/env bash
# YOLO: six COCO detectors, each pruned with eight importance scores.
#
#   bash examples/Yolov/run_importance.sh
#   MODELS=yolov8n SCORES="activation-taylor random-1" bash examples/Yolov/run_importance.sh
#
# DEVICE, OUTPUT and PYTHON change where it runs. Further options go to compare_importance.py.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

MODELS=${MODELS:-"yolov5nu yolov8n yolo11n yolo26n yolo11l yolo26l"}
SCORES=${SCORES:-"trial-per-parameter trial-per-mac activation-taylor activation-taylor-per-parameter
  weight-taylor weight-magnitude last-layer random-1 random-2 random-3"}

for model in $MODELS; do
  "${PYTHON:-python}" examples/Yolov/compare_importance.py "$model" --scores $SCORES \
    --device "${DEVICE:-auto}" --output "${OUTPUT:-outputs/benchmarks}" "$@"
done

"${PYTHON:-python}" examples/common/results.py --runs "${OUTPUT:-outputs/benchmarks}" --section yolo
