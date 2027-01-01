"""Tests for type registry and public API types."""

import os
import subprocess
import sys

import pytest
from torch import nn

from depth_pruning._types import (
    TORCH_ACTIVATIONS,
    TORCH_NORMS,
    TORCH_TRANSFORM,
    discover_activation_types,
    discover_rmsnorm_types,
    is_rmsnorm_type,
    resolve_type_registries,
)
from depth_pruning.utils.filters import parse_excluded
from depth_pruning.graph.dependency import DependencyDirection


class TestResolveTypeRegistries:
    def test_defaults_and_customized_act(self):
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.act = nn.SiLU()

        reg = resolve_type_registries(Block(), customized_act={nn.Tanh})
        assert reg.transform_types == TORCH_TRANSFORM
        assert nn.SiLU in reg.act_types
        assert nn.Tanh in reg.act_types

    def test_registries_are_copies(self):
        class Probe(nn.Module):
            pass

        reg = resolve_type_registries(nn.Linear(2, 2))
        for registry in (reg.transform_types, reg.act_types, reg.norm_types):
            registry.add(Probe)
        assert Probe not in TORCH_TRANSFORM | TORCH_ACTIVATIONS | TORCH_NORMS

        mine = {nn.Linear}
        resolve_type_registries(nn.Linear(2, 2), transform_types=mine).transform_types.add(Probe)
        assert mine == {nn.Linear}

    def test_parse_excluded_splits_keywords_and_modules(self):
        mod = nn.Linear(4, 4)
        spec = parse_excluded({"head", mod})
        assert spec.keywords == {"head"}
        assert spec.modules == {mod}


class TestTypeRegistry:
    def test_act_types_contains_common_activations(self):
        for act_type in [nn.ReLU, nn.GELU, nn.SiLU, nn.Sigmoid, nn.Tanh]:
            assert act_type in TORCH_ACTIVATIONS

    def test_norm_types_contains_common_norms(self):
        for norm_type in [nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm]:
            assert norm_type in TORCH_NORMS

    def test_transform_types_contains_linear(self):
        assert nn.Linear in TORCH_TRANSFORM

    def test_no_overlap_act_and_norm(self):
        assert len(TORCH_ACTIVATIONS & TORCH_NORMS) == 0

    def test_no_overlap_act_and_transform(self):
        assert len(TORCH_ACTIVATIONS & TORCH_TRANSFORM) == 0


class TestActivationDiscovery:
    def test_discover_activation_types_from_model(self):
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.act = nn.SiLU()

        found = discover_activation_types(Block(), {nn.SiLU, nn.GELU})
        assert found == {nn.SiLU}


class TestRmsNormDiscovery:
    def test_is_rmsnorm_type_torch_and_hf_name(self):
        assert is_rmsnorm_type(nn.RMSNorm)
        try:
            from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

            assert is_rmsnorm_type(Qwen3RMSNorm)
        except ImportError:
            pass
        assert not is_rmsnorm_type(nn.LayerNorm)

    def test_discover_rmsnorm_types_from_model(self):
        try:
            from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
        except ImportError:
            return

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = Qwen3RMSNorm(128)

        assert discover_rmsnorm_types(Block()) == {Qwen3RMSNorm}


class TestDependencyDirection:
    def test_values(self):
        assert DependencyDirection.FORWARD.value == 'forward'
        assert DependencyDirection.BACKWARD.value == 'backward'
        assert DependencyDirection.NOT_APPLICABLE.value == 'not_needed'


class TestHuggingFaceActivations:
    def test_importing_the_library_leaves_transformers_unloaded(self):
        code = "import sys, torch, depth_pruning; print('transformers' in sys.modules)"
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
        result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        assert result.stdout.strip() == "False"

    def test_hf_activations_join_the_registry_once_transformers_is_loaded(self):
        activations = pytest.importorskip("transformers.activations")
        registries = resolve_type_registries(nn.Linear(2, 2))
        assert activations.GELUActivation in registries.act_types
        assert activations.GELUActivation in TORCH_ACTIVATIONS
