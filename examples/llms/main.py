"""Prune a language model by choosing the attention or MLP removal with the lowest loss.

    python examples/llms/main.py
    python examples/llms/main.py --model Qwen/Qwen2.5-0.5B --steps 8

``compare_importance.py`` compares this score with others.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import depth_pruning as dp
from common.task import example_parser
from depth_pruning.pruning.importance.depth_scorers.trial import TrialRemovalImportance
from llms.runner import LanguageModel


def main(argv=None):
    """Prune a language model by next-token loss, report each step and return the traced model."""
    args = example_parser(LanguageModel, __doc__, model="Qwen/Qwen3-0.6B").parse_args(argv)
    language_model = LanguageModel(args.model, args.device, args.calib_size, args.eval_size)
    # Rank by calibration quality without dividing by the parameter savings.
    depth = TrialRemovalImportance(language_model.quality, cost=None)
    # These addition groups keep the width, so no channels need calibration.
    width = dp.WidthActivationImportance()
    pruner = language_model.pruner(depth, width)
    print(f"untouched: {language_model.report(pruner)}", flush=True)
    for step in range(1, args.steps + 1):
        best = language_model.rank(pruner)[0]
        print(f"{step}. {best.group.label}", end=": ", flush=True)
        pruner.step(groups=[best])
        print(language_model.report(pruner), flush=True)
    return pruner.model


if __name__ == "__main__":
    main()
