"""Compare importance scores on one speech recognizer: prune it with each, and measure what every removal leaves::

    python examples/speech_models/compare_importance.py openai/whisper-small --scores trial-per-parameter weight-magnitude

``run_importance.sh`` makes every run of the results page.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.comparison import main
from speech_models.runner import SpeechRecognizer

if __name__ == "__main__":
    main(SpeechRecognizer, __doc__)
