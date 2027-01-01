"""Compare importance scores on one detector: prune it with each, and measure what every removal leaves::

    python examples/Yolov/compare_importance.py yolov8n --scores trial-per-parameter weight-magnitude
    python examples/Yolov/compare_importance.py yolov8n --channels aligned weight-taylor

``run_importance.sh`` and ``run_channels.sh`` make every run of the results page.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.comparison import main
from Yolov.runner import Detector

if __name__ == "__main__":
    main(Detector, __doc__)
