"""Tests for module filtering utilities."""

import pytest
import torch
import torch_pruning as tp
from torch import nn
from unittest.mock import MagicMock

import depth_pruning as dp
from depth_pruning.pruning.eligibility import (
    contains_excluded_keyword, is_declared_member, is_transform_type, meets_exclusion_criteria,
)
from depth_pruning.utils.filters import (
    get_num_conv_dims, get_conv_params_per_dim, changes_feature_map_dims,
    is_feature_map_transforming_conv, preserves_spatial_size,
)


_ATTENTION = "model.layers.0.self_attn"
_DECLARED = frozenset(f"{_ATTENTION}.{name}" for name in ("q_proj", "k_proj", "v_proj"))
"""The members a custom-root declaration groups: one attention block's Q/K/V."""


def make_pruner(**overrides):
    """Create a mock pruner with sensible defaults for testing."""
    pruner = MagicMock()
    pruner.transform_types = overrides.get('transform_types', {nn.Linear, nn.modules.conv._ConvNd})
    pruner.excluded_keywords = overrides.get('excluded_keywords', {'lm_head', 'classifier'})
    pruner.excluded_modules = overrides.get('excluded_modules', set())
    pruner.declared_members = overrides.get('declared_members', _DECLARED)
    return pruner


class TestIsTransformType:
    def test_linear_is_transform(self):
        assert is_transform_type(make_pruner(), nn.Linear) is True

    def test_conv2d_is_transform(self):
        assert is_transform_type(make_pruner(), nn.Conv2d) is True

    def test_relu_is_not_transform(self):
        assert is_transform_type(make_pruner(), nn.ReLU) is False

    def test_batchnorm_is_not_transform(self):
        assert is_transform_type(make_pruner(), nn.BatchNorm2d) is False


class TestContainsExcludedKeyword:
    def test_excluded_keyword_present(self):
        assert contains_excluded_keyword(make_pruner(), 'model.lm_head') is True

    def test_excluded_keyword_absent(self):
        assert contains_excluded_keyword(make_pruner(), 'model.layers.0.mlp') is False

    def test_keyword_does_not_match_partial_segment(self):
        pruner = make_pruner(excluded_keywords={'head', 'conv1'})
        assert contains_excluded_keyword(pruner, 'model.ahead') is False
        assert contains_excluded_keyword(pruner, 'header') is False
        assert contains_excluded_keyword(pruner, 'block.conv10') is False

    def test_keyword_matches_segment_anywhere(self):
        pruner = make_pruner(excluded_keywords={'head', 'downsample'})
        assert contains_excluded_keyword(pruner, 'head') is True
        assert contains_excluded_keyword(pruner, 'model.head.fc') is True
        assert contains_excluded_keyword(pruner, 'layer1.0.downsample.0') is True

    def test_dotted_keyword_matches_contiguous_segments(self):
        pruner = make_pruner(excluded_keywords={'model.22'})
        assert contains_excluded_keyword(pruner, 'model.22.cv2.0.conv') is True
        assert contains_excluded_keyword(pruner, 'model.220.conv') is False
        assert contains_excluded_keyword(pruner, 'model.2.conv') is False

    def test_surrounding_dots_in_keyword_are_ignored(self):
        pruner = make_pruner(excluded_keywords={'model.22.'})
        assert contains_excluded_keyword(pruner, 'model.22.cv2') is True


class TestIsDeclaredMember:
    def test_q_proj_detected(self):
        assert is_declared_member(make_pruner(), f"{_ATTENTION}.q_proj") is True

    def test_k_proj_detected(self):
        assert is_declared_member(make_pruner(), f"{_ATTENTION}.k_proj") is True

    def test_undeclared_module(self):
        assert is_declared_member(make_pruner(), "model.layers.0.mlp.up_proj") is False

    def test_o_proj_not_excluded(self):
        # The declaration leaves o_proj out, so it stays a transform root.
        assert is_declared_member(make_pruner(), f"{_ATTENTION}.o_proj") is False

    def test_no_declarations(self):
        pruner = make_pruner(declared_members=frozenset())
        assert is_declared_member(pruner, f"{_ATTENTION}.q_proj") is False


class TestGetNumConvDims:
    def test_conv1d(self):
        assert get_num_conv_dims(nn.Conv1d(3, 16, 3)) == 1

    def test_conv2d(self):
        assert get_num_conv_dims(nn.Conv2d(3, 16, 3)) == 2

    def test_conv3d(self):
        assert get_num_conv_dims(nn.Conv3d(3, 16, 3)) == 3

    @pytest.mark.parametrize("conv,dims", [
        (nn.ConvTranspose1d(3, 16, 3), 1),
        (nn.ConvTranspose2d(3, 16, 3, stride=1), 2),
        (nn.ConvTranspose3d(3, 16, 3), 3),
        (nn.LazyConv1d(16, 3), 1),
        (nn.LazyConvTranspose2d(16, 3), 2),
    ])
    def test_transposed_and_lazy(self, conv, dims):
        assert get_num_conv_dims(conv) == dims

    def test_unsupported_raises(self):
        with pytest.raises(TypeError):
            get_num_conv_dims(nn.Linear(10, 10))


class TestGetConvParamsPerDim:
    def test_conv2d_int_params(self):
        conv = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, dilation=1)
        padding, dilation, kernel, stride = get_conv_params_per_dim(conv, 2)
        assert padding == (1, 1)
        assert dilation == (1, 1)
        assert kernel == (3, 3)
        assert stride == (1, 1)

    def test_conv2d_tuple_params(self):
        conv = nn.Conv2d(3, 16, kernel_size=(3, 5), stride=(1, 2), padding=(1, 2), dilation=(1, 1))
        padding, dilation, kernel, stride = get_conv_params_per_dim(conv, 2)
        assert padding == (1, 2)
        assert dilation == (1, 1)
        assert kernel == (3, 5)
        assert stride == (1, 2)

    def test_string_padding(self):
        valid = get_conv_params_per_dim(nn.Conv2d(3, 16, 3, padding="valid"), 2)
        same = get_conv_params_per_dim(nn.Conv2d(3, 16, 3, padding="same"), 2)
        assert valid[0] == (0, 0)
        assert same[0] == "same"


class TestChangesFeatureMapDims:
    def test_preserving_conv(self):
        assert changes_feature_map_dims(2, (1, 1), (1, 1), (3, 3), (1, 1)) is False

    def test_stride_changes_dims(self):
        assert changes_feature_map_dims(2, (0, 0), (1, 1), (3, 3), (2, 2)) is True

    def test_no_padding_changes_dims(self):
        assert changes_feature_map_dims(2, (0, 0), (1, 1), (3, 3), (1, 1)) is True

    def test_same_padding_preserves_dims(self):
        assert changes_feature_map_dims(2, "same", (1, 1), (3, 3), (1, 1)) is False


# Each conv, and whether its output keeps the input's spatial size.
_SPATIAL_CASES = {
    "same": (lambda: nn.Conv2d(8, 8, 3, padding="same"), True),
    "valid 1x1": (lambda: nn.Conv2d(8, 8, 1, padding="valid"), True),
    "valid 3x3": (lambda: nn.Conv2d(8, 8, 3, padding="valid"), False),
    "stride 2": (lambda: nn.Conv2d(8, 8, 3, stride=2, padding=1), False),
    "anisotropic": (lambda: nn.Conv2d(8, 8, (3, 5), padding=(1, 2)), True),
    "dilated": (lambda: nn.Conv2d(8, 8, 3, padding=2, dilation=2), True),
    "conv1d": (lambda: nn.Conv1d(4, 4, 5, padding=2), True),
    "transposed k3 s1 p1": (lambda: nn.ConvTranspose2d(8, 8, 3, padding=1), True),
    "transposed k4 s2 p1": (lambda: nn.ConvTranspose2d(8, 8, 4, stride=2, padding=1), False),
    "transposed anisotropic": (lambda: nn.ConvTranspose2d(8, 8, (3, 1), padding=(1, 0)), True),
    "transposed output_padding": (
        lambda: nn.ConvTranspose2d(8, 8, 2, padding=2, output_padding=1, dilation=3), True),
    "transposed k3 p0": (lambda: nn.ConvTranspose2d(8, 8, 3), False),
    "transposed 3d": (lambda: nn.ConvTranspose3d(2, 2, 3, padding=1), True),
}


class TestPreservesSpatialSize:
    @pytest.mark.parametrize("case", list(_SPATIAL_CASES))
    def test_matches_the_forward_shape(self, case):
        make, preserves = _SPATIAL_CASES[case]
        conv = make()
        x = torch.randn(1, conv.in_channels, *([9] * len(conv.kernel_size)))
        assert preserves_spatial_size(conv) is preserves
        assert (conv(x).shape[2:] == x.shape[2:]) is preserves
        assert is_feature_map_transforming_conv(conv) is (not preserves)


class TestMeetsExclusionCriteria:
    def test_excluded_keyword(self):
        assert meets_exclusion_criteria(make_pruner(), nn.Linear(10, 10), 'model.lm_head') is True

    def test_declared_member(self):
        # A declared member is pruned only with its declaration's group.
        assert meets_exclusion_criteria(make_pruner(), nn.Linear(64, 128), f"{_ATTENTION}.q_proj") is True

    def test_no_exclusion(self):
        assert meets_exclusion_criteria(make_pruner(), nn.Linear(64, 256), 'model.layers.0.mlp.up_proj') is False

    def test_excluded_module(self):
        layer = nn.Linear(10, 10)
        pruner = make_pruner(excluded_modules={layer})
        assert meets_exclusion_criteria(pruner, layer, 'model.layers.0.mlp.up_proj') is True

    @pytest.mark.parametrize("conv,excluded", [
        (nn.Conv2d(8, 8, 3, padding="same"), False),
        (nn.Conv2d(8, 8, 3, padding="valid"), True),
        (nn.ConvTranspose2d(8, 8, 3, padding=1), False),
        (nn.ConvTranspose2d(8, 8, 4, stride=2, padding=1), True),
        (nn.ConvTranspose2d(8, 8, 3, padding=1, groups=2), True),
    ])
    def test_conv_geometry(self, conv, excluded):
        assert meets_exclusion_criteria(make_pruner(), conv, 'conv') is excluded


class ConvGeometries(nn.Module):
    """Size-preserving convs written with string padding and as transposed
    convs, beside a grouped and an upsampling transposed conv."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 8, 1)
        self.same = nn.Conv2d(8, 8, 3, padding="same")
        self.tr = nn.ConvTranspose2d(8, 8, 3, padding=1)
        self.trg = nn.ConvTranspose2d(8, 8, 3, padding=1, groups=2)
        self.up = nn.ConvTranspose2d(8, 8, 4, stride=2, padding=1)
        self.head = nn.Conv2d(8, 2, 1)

    def forward(self, x):
        return self.head(self.up(self.trg(self.tr(self.same(self.stem(x))))))


def _geometry_pruner():
    torch.manual_seed(0)
    magnitude = lambda: tp.importance.GroupMagnitudeImportance(
        group_reduction="sum", normalizer=None)
    return dp.DepthPruner(ConvGeometries().eval(), torch.randn(1, 3, 8, 8),
                          excluded={"stem", "head"}, residual_groups=False,
                          depth_importance=dp.AggregateDepthImportance(magnitude()),
                          width_importance=magnitude())


def test_conv_geometries_rank_and_prune():
    ranked = _geometry_pruner().get_pruning_groups()
    assert sorted(g.group.label for g in ranked) == ["same", "tr"]
    for label in ("same", "tr"):
        p = _geometry_pruner()
        p.step(groups=[g for g in p.get_pruning_groups() if g.group.label == label])
        assert label not in dict(p.model.named_modules())
        with torch.no_grad():
            assert p.model(torch.randn(1, 3, 8, 8)).shape == (1, 2, 16, 16)


class ChannelRatioBranches(nn.Module):
    """Two roots with identical dimensions but different pruning paths."""

    def __init__(self, in_channels, out_channels, layer_type=nn.Conv2d):
        super().__init__()
        args = () if layer_type is nn.Linear else (1,)
        self.stem = layer_type(2, in_channels, *args)
        self.partial = layer_type(in_channels, out_channels, *args)
        self.tail = layer_type(out_channels, out_channels, *args)
        self.branch = layer_type(in_channels, out_channels, *args)
        self.act = nn.ReLU()
        self.head = layer_type(2 * out_channels, 2, *args)

    def forward(self, x):
        x = self.stem(x)
        main = self.tail(self.partial(x))
        branch = self.act(self.branch(x))
        return self.head(torch.cat((main, branch), dim=1))


def make_ratio_pruner(in_channels=12, out_channels=3, *, layer_type=nn.Conv2d):
    x = torch.randn(1, 2) if layer_type is nn.Linear else torch.randn(1, 2, 4, 4)
    return dp.DepthPruner(
        ChannelRatioBranches(in_channels, out_channels, layer_type), x,
        excluded={'stem', 'tail', 'head'}, residual_groups=False,
    )


def discovered_regimes(pruner):
    return {g.label: dp.detect_regime(g) for g in dp.discover_pruning_groups(pruner)}


@pytest.mark.parametrize('layer_type,in_channels,out_channels', [
    (nn.Conv2d, 12, 3), (nn.Conv2d, 3, 12), (nn.Linear, 12, 3), (nn.Linear, 3, 12),
])
def test_channel_ratio_does_not_exclude_full_branch_roots(layer_type, in_channels, out_channels):
    """A 4x width change leaves both pruning paths to the scorer."""
    pruner = make_ratio_pruner(in_channels, out_channels, layer_type=layer_type)
    assert discovered_regimes(pruner) == {
        'partial': dp.PruneRegime.WIDTH_PARTIAL,
        'branch': dp.PruneRegime.FULL_BRANCH,
    }
