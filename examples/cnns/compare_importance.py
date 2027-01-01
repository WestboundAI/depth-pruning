"""Compare importance scores on one classifier: prune it with each, and measure what every removal leaves::

    python examples/cnns/compare_importance.py resnet50 --scores trial-per-parameter weight-magnitude
    python examples/cnns/compare_importance.py mobilenet_v2 --channels aligned weight-taylor

``run_importance.sh`` and ``run_channels.sh`` make every run of the results page.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cnns.runner import Classifier
from common.comparison import main

if __name__ == "__main__":
    main(Classifier, __doc__)
