"""The language model example's runner on small random models: moving a traced model, and the gradients of weight Taylor."""
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("depth_pruning.custom")
import depth_pruning as dp  # noqa: E402
from common.report import parameter_count  # noqa: E402
from llms import runner  # noqa: E402
from llms.utils.dataset_utils import as_batches  # noqa: E402
from tests.helpers.qwen import tiny_language_model  # noqa: E402


def _batches() -> list:
    return as_batches([torch.randint(0, 64, (1, 16), generator=torch.Generator().manual_seed(i)) for i in range(2)], "cpu")


@pytest.mark.parametrize("family", ["Qwen2", "Qwen3", "Qwen3_5", "Llama"])
def test_a_traced_model_moves_with_the_devices_that_export_wrote_into_it(family):
    """The meta device runs shapes only, yet it refuses a tensor that a literal left on the CPU."""
    model, batches = tiny_language_model(family), _batches()
    size = parameter_count(model)
    graph = runner.build_pruner(model, batches).model
    runner.move_traced(graph, "meta")
    assert graph(batches[0]["input_ids"].to("meta")).device.type == "meta"
    assert parameter_count(graph) == size  # tied weights stay tied


def test_weight_taylor_needs_gradients_only_for_the_weights_of_the_groups():
    batches = _batches()
    pruner = runner.build_pruner(tiny_language_model("Llama"), batches)
    groups = runner.residual_groups(pruner)
    members = [parameter for group in groups for parameter in group.root_spec.member_parameters()]

    def scores():
        ranked = dp.score_pruning_groups(groups, dp.AggregateDepthImportance())
        return {item.group.label: item.importance for item in ranked}

    runner.accumulate_weight_grads(pruner.model, batches, pruner.model.parameters())
    assert all(parameter.grad is not None for parameter in pruner.model.parameters())
    expected = scores()
    runner.accumulate_weight_grads(pruner.model, batches, members)
    with_gradient = {id(parameter) for parameter in pruner.model.parameters() if parameter.grad is not None}
    assert with_gradient == set(map(id, members)) and id(pruner.model.get_parameter("model.embed_tokens.weight")) not in with_gradient
    assert len(expected) == 4 and scores() == expected
