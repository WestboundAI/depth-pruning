"""Fixtures shared by several test modules."""
import copy
import gc

import pytest
import torch

import depth_pruning as dp
from tests.helpers.qwen import tiny_qwen3_5


@pytest.fixture(autouse=True, scope="module")
def _older_objects_set_aside():
    """Keep what earlier test modules left alive out of this module's garbage collections.

    A calibration and a trial each end with a full collection. Late in the
    suite it would scan two million older objects every time.
    """
    gc.collect()
    gc.freeze()
    yield
    gc.unfreeze()


@pytest.fixture
def qwen3_5():
    """Exported :func:`~tests.helpers.qwen.tiny_qwen3_5`, its reference copy and token ids."""
    model = tiny_qwen3_5()
    ref = copy.deepcopy(model)
    ids = torch.randint(0, 128, (1, 8))
    pruner = dp.DepthPruner(
        model=model,
        example_inputs=ids,
        output_transform=lambda out: out.logits,
        graph_builder_cls=dp.DynamoGraphBuilder,
        excluded={"lm_head", "embed_tokens"},
        depth_importance=dp.DepthActivationImportance(),
    )
    return ref, ids, pruner
