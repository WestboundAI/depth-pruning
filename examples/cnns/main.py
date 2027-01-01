"""Prune an ImageNet classifier by choosing the trial with the highest top-1 accuracy.

    python examples/cnns/main.py
    python examples/cnns/main.py --model mobilenet_v2 --steps 5
    python examples/cnns/main.py --images /path/to/imagenet

``compare_importance.py`` compares this score with others.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import depth_pruning as dp
from cnns.runner import Classifier
from common.task import example_parser
from depth_pruning.pruning.importance.depth_scorers.trial import TrialRemovalImportance


def main(argv=None):
    """Prune a classifier by top-1 accuracy, report each step and return the traced model."""
    args = example_parser(Classifier, __doc__, model="resnet50").parse_args(argv)
    classifier = Classifier(args.model, args.device, args.calib_size, args.eval_size, args.data)
    # Rank by calibration quality without dividing by the parameter savings.
    depth = TrialRemovalImportance(classifier.quality, cost=None)
    width = dp.WidthActivationImportance()
    pruner = classifier.pruner(depth, width)
    print(f"untouched: {classifier.report(pruner)}", flush=True)
    for step in range(1, args.steps + 1):
        # Each removal invalidates the previous channel measurements.
        pruner.calibrate_width(classifier.backward_pass(pruner))
        best = pruner.get_pruning_groups()[0]
        print(f"{step}. {best.group.label}", end=": ", flush=True)
        pruner.step(groups=[best])
        print(classifier.report(pruner), flush=True)
    return pruner.model


if __name__ == "__main__":
    main()
