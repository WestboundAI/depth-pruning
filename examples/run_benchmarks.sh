#!/usr/bin/env bash
# Run the importance and channel comparisons for all four model families.
# Completed runs are reused. llms/whole_branch_vs_parts.py compares addition and transform groups.
#
#   bash examples/run_benchmarks.sh
#
# Set DEVICE, OUTPUT and PYTHON to choose the device, results directory and interpreter.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

for script in cnns/run_importance Yolov/run_importance llms/run_importance speech_models/run_importance \
              Yolov/run_channels cnns/run_channels; do
  bash "examples/$script.sh" "$@"
done

"${PYTHON:-python}" examples/common/results.py --runs "${OUTPUT:-outputs/benchmarks}"
