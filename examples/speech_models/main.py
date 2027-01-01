"""Prune a speech recognizer by choosing the trial with the lowest word error rate.

    python examples/speech_models/main.py
    python examples/speech_models/main.py --model openai/whisper-small --steps 2

``compare_importance.py`` compares this score with others.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import depth_pruning as dp
from common.task import example_parser
from depth_pruning.pruning.importance.depth_scorers.trial import TrialRemovalImportance
from speech_models.runner import SpeechRecognizer


def main(argv=None):
    """Prune a speech recognizer by word error rate, report each step and return the traced model."""
    args = example_parser(SpeechRecognizer, __doc__, model="facebook/wav2vec2-base-960h").parse_args(argv)
    recognizer = SpeechRecognizer(args.model, args.device, args.calib_size, args.eval_size)
    # Rank by calibration quality without dividing by the parameter savings.
    depth = TrialRemovalImportance(recognizer.quality, cost=None)
    # These addition groups keep the width, so no channels need calibration.
    width = dp.WidthActivationImportance()
    pruner = recognizer.pruner(depth, width)
    print(f"untouched: {recognizer.report(pruner)}", flush=True)
    for step in range(1, args.steps + 1):
        best = recognizer.rank(pruner)[0]
        print(f"{step}. {best.group.label}", end=": ", flush=True)
        pruner.step(groups=[best])
        print(recognizer.report(pruner), flush=True)
    return pruner.model


if __name__ == "__main__":
    main()
