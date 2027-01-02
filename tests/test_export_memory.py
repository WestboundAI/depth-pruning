"""What a trace keeps in memory: the weights once, and no large tensors to compare the outputs."""
from __future__ import annotations

import itertools

import pytest
import torch
from torch import nn

import depth_pruning as dp
from depth_pruning.graph.export import parity


class Tagger(nn.Module):
    """An embedding tied to the output layer, a frozen weight, a buffer and a constant."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(16, 8)
        self.a, self.b = nn.Linear(8, 8), nn.Linear(8, 8)
        self.head = nn.Linear(8, 16, bias=False)
        self.head.weight = self.embed.weight
        self.scale = nn.Parameter(torch.randn(8), requires_grad=False)
        self.register_buffer("shift", torch.randn(8))
        self.constant = torch.randn(8)

    def forward(self, ids):
        h = self.embed(ids)
        return self.head(h + self.b(torch.relu(self.a(h))) * self.scale + self.shift + self.constant)


def _ids():
    return torch.randint(0, 16, (2, 4))


def _places(*tensors):
    return {tensor.untyped_storage().data_ptr() for tensor in tensors}


def test_an_export_shares_the_weights_and_copies_the_rest(monkeypatch):
    """PyTorch's ``unflatten`` copies every weight. A release that does so in another way fails here."""
    model, ids = Tagger().eval(), _ids()
    with torch.no_grad():
        expected = model(ids)
    unflatten, made = torch.export.unflatten, []

    def kept(program):
        made.append(unflatten(program))
        return made[-1]

    monkeypatch.setattr(torch.export, "unflatten", kept)
    pruner = dp.DepthPruner(model, ids, graph_builder_cls=dp.DynamoGraphBuilder)

    [unflattened] = made
    assert _places(*unflattened.parameters()) == _places(*model.parameters())
    assert not _places(unflattened.shift, unflattened.constant) & _places(model.shift, model.constant)
    assert unflattened.head.weight is unflattened.embed.weight
    assert [name for name, weight in unflattened.named_parameters() if not weight.requires_grad] == ["scale"]

    own = dict(model.named_parameters(remove_duplicate=False))
    assert all(weight is own[name] for name, weight in pruner.model.named_parameters(remove_duplicate=False))
    with torch.no_grad():
        assert torch.equal(pruner.model(ids), expected)
    assert not _places(model.scale.clone()) & _places(model.scale)  # After the trace, a clone is a copy again.


@pytest.mark.parametrize("builder", [dp.GraphBuilder, dp.DynamoGraphBuilder])
def test_a_trace_compares_its_output_a_part_at_a_time(builder, monkeypatch):
    sizes, compare = [], torch.testing.assert_close

    def counted(a, e, **options):
        sizes.append(a.numel())
        compare(a, e, **options)

    monkeypatch.setattr(parity, "_PART", 10)
    monkeypatch.setattr(torch.testing, "assert_close", counted)
    dp.DepthPruner(Tagger().eval(), _ids(), graph_builder_cls=builder)
    assert max(sizes) <= 10 and sum(sizes) == 2 * 4 * 16


OUTPUTS = {
    "one axis": torch.arange(30.0),
    "three axes": torch.arange(30.0).reshape(2, 3, 5),
    "one row": torch.arange(30.0).reshape(1, 1, 30),
    "transposed": torch.arange(30.0).reshape(5, 6).t(),
    "channels last": torch.arange(120.0).reshape(2, 3, 4, 5).contiguous(memory_format=torch.channels_last),
    "bfloat16": torch.arange(30.0).reshape(5, 6).bfloat16(),
    "integers": torch.arange(30).reshape(5, 6),
}


@pytest.mark.parametrize("name", OUTPUTS)
def test_a_difference_is_found_in_every_part_and_told_of_the_whole(name, monkeypatch):
    monkeypatch.setattr(parity, "_PART", 4)
    expected = OUTPUTS[name]
    tolerance = parity._tolerance(expected.dtype)
    assert parity._difference(expected.clone(), expected, *tolerance) is None
    for place in itertools.product(*map(range, expected.shape)):
        actual = expected.clone()
        actual[place] += 1
        said = parity._difference(actual, expected, *tolerance)
        assert f"Mismatched elements: 1 / {expected.numel()} " in said and f"at index {place}" in said


def test_nan_and_infinity_have_to_be_at_the_same_place(monkeypatch):
    monkeypatch.setattr(parity, "_PART", 4)
    expected = torch.arange(12.0).reshape(3, 4)
    expected[0, 1], expected[2, 3] = float("nan"), float("inf")
    assert parity._difference(expected.clone(), expected, 1e-3, 1e-3) is None
    for place, value in [((0, 1), 1.0), ((1, 2), "nan"), ((1, 2), "inf"), ((2, 3), "nan"), ((2, 3), "-inf")]:
        actual = expected.clone()
        actual[place] = float(value)
        assert parity._difference(actual, expected, 1e-3, 1e-3) is not None


@pytest.mark.parametrize("output", [torch.tensor(3.0), torch.empty(0, 5), torch.eye(4).to_sparse()],
                         ids=["one number", "empty", "sparse"])
def test_an_output_that_cannot_be_cut_is_compared_whole(output, monkeypatch):
    monkeypatch.setattr(parity, "_PART", 1)
    assert parity._difference(output.clone(), output, 1e-3, 1e-3) is None
    if output.numel():
        assert parity._difference(output * 2, output, 1e-3, 1e-3) is not None
