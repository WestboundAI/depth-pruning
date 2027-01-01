"""Compare importance scores on one language model: prune it with each, and measure what every removal leaves::

    python examples/llms/compare_importance.py Qwen/Qwen3-0.6B --scores trial-per-parameter weight-magnitude

``run_importance.sh`` makes every run of the results page.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.comparison import main
from llms.runner import LanguageModel

if __name__ == "__main__":
    main(LanguageModel, __doc__)
