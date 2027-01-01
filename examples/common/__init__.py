"""What every example family shares: runtime setup, reports, the task behind each ``main.py``, and the comparisons.

Each family keeps its own loading, data, evaluation and model adapters.
Scripts written against the former ``common.py`` module still import its
two names from here.
"""
from .runtime import RAND_SEED, set_global_seeds

__all__ = ["RAND_SEED", "set_global_seeds"]
