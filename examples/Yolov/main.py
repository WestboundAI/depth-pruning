"""Prune a YOLO detector by choosing the trial with the highest mAP.

    python examples/Yolov/main.py
    python examples/Yolov/main.py --model yolo26n --steps 8
    python examples/Yolov/main.py --data coco128.yaml --calib-size 32   # a quick check on 128 images

``compare_importance.py`` compares this score with others.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import depth_pruning as dp
from common.task import example_parser
from depth_pruning.pruning.importance.depth_scorers.trial import TrialRemovalImportance
from Yolov.runner import Detector


def main(argv=None):
    """Prune a detector by mAP, report each step and return the traced model."""
    args = example_parser(Detector, __doc__, model="yolov8n").parse_args(argv)
    detector = Detector(args.model, args.device, args.calib_size, args.eval_size, args.data)
    # Rank by calibration quality without dividing by the parameter savings.
    depth = TrialRemovalImportance(detector.quality, cost=None)
    width = dp.WidthActivationImportance()
    pruner = detector.pruner(depth, width)
    print(f"untouched: {detector.report(pruner)}", flush=True)
    for step in range(1, args.steps + 1):
        # Each removal invalidates the previous channel measurements.
        pruner.calibrate_width(detector.backward_pass(pruner))
        best = pruner.get_pruning_groups()[0]
        print(f"{step}. {best.group.label}", end=": ", flush=True)
        pruner.step(groups=[best])
        print(detector.report(pruner), flush=True)
    return pruner.model


if __name__ == "__main__":
    main()
