"""Tests for DepthPruner infrastructure methods."""

import pytest
import torch
from torch import nn
from unittest.mock import patch, MagicMock

from depth_pruning.pruner import DepthPruner
from depth_pruning.utils.metrics import compute_sparsity, get_param_count


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(10, 20)
        self.layer2 = nn.Linear(20, 10)

    def forward(self, x):
        return self.layer2(self.layer1(x))


def make_pruner(model=None):
    """Create a DepthPruner with the DependencyGraph build stubbed out."""
    model = model or SimpleModel()
    with patch('depth_pruning.graph.dependency.DependencyGraph') as MockDG:
        MockDG.return_value.build_dependency.return_value = MagicMock()
        return DepthPruner(
            model=model,
            example_inputs=torch.randn(1, 10),
        )


class TestDepthPruner:
    def test_module_name_mappings(self):
        pruner = make_pruner()
        assert 'layer1' in pruner.name_to_module
        assert 'layer2' in pruner.name_to_module
        assert pruner.module_to_name[pruner.model.layer1] == 'layer1'

    def test_param_count(self):
        model = SimpleModel()
        pruner = make_pruner(model)
        expected = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert get_param_count(pruner.model) == expected

    def test_sparsity_initially_zero(self):
        pruner = make_pruner()
        baseline = get_param_count(pruner.model)
        assert compute_sparsity(get_param_count(pruner.model), baseline) == pytest.approx(0.0)

    def test_replace_module_by_name(self):
        pruner = make_pruner()
        pruner.replace_module_by_name('layer1', nn.Identity())
        assert isinstance(pruner.model.layer1, nn.Identity)

    def test_model_modules(self):
        pruner = make_pruner()
        assert pruner.model.layer1 in pruner.model_modules
        assert pruner.model.layer2 in pruner.model_modules

    def test_sparsity_after_removing_params(self):
        pruner = make_pruner()
        baseline = get_param_count(pruner.model)
        pruner.replace_module_by_name('layer1', nn.Identity())
        assert compute_sparsity(get_param_count(pruner.model), baseline) > 0

    def test_default_type_registries(self):
        pruner = make_pruner()
        assert nn.Linear in pruner.transform_types
        assert nn.ReLU in pruner.act_types
        assert nn.BatchNorm2d in pruner.norm_types

    def test_excluded_modules(self):
        model = SimpleModel()
        with patch('depth_pruning.graph.dependency.DependencyGraph') as MockDG:
            MockDG.return_value.build_dependency.return_value = MagicMock()
            pruner = DepthPruner(
                model=model,
                example_inputs=torch.randn(1, 10),
                excluded={model.layer1},
            )
        assert model.layer1 in pruner.excluded_modules

    def test_excluded_keywords(self):
        model = SimpleModel()
        with patch('depth_pruning.graph.dependency.DependencyGraph') as MockDG:
            MockDG.return_value.build_dependency.return_value = MagicMock()
            pruner = DepthPruner(
                model=model,
                example_inputs=torch.randn(1, 10),
                excluded={"layer1"},
            )
        assert "layer1" in pruner.excluded_keywords

    def test_no_custom_roots_by_default(self):
        pruner = make_pruner()
        assert pruner.custom_root_bindings == () and pruner.unit_scorers() == {}
