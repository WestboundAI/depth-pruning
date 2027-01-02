"""What a trace keeps in memory: the weights once."""
from __future__ import annotations

import torch
from torch import nn

import depth_pruning as dp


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
