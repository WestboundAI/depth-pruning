# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Remove layers and branches from a traced PyTorch model.

With the default weight Taylor scorers, backpropagate the task loss
through the traced model before ranking::

    import depth_pruning as dp

    pruner = dp.DepthPruner(model, inputs, excluded={"head"})
    pruner.model.zero_grad(set_to_none=True)
    loss_fn(pruner.model(inputs), targets).backward()
    pruner.step()
    smaller = pruner.model

Use the name of your output layer in ``excluded``. Other scorers may
need calibration or no measurements at all.
"""

from depth_pruning.errors import InvalidWidthPlan, PruningBatchError, StalePruningDecision, TracingError
from depth_pruning.pruner import DepthPruner
from depth_pruning.custom_pruners import (
    OperationPruner,
    RMSNormPruner,
    build_dep_graph_args,
    build_merged_custom_pruners,
)
from depth_pruning._types import discover_activation_types, discover_rmsnorm_types, is_rmsnorm_type
from depth_pruning.graph.graph_builder import GraphBuilder
from depth_pruning.graph.export.builder import DynamoGraphBuilder
from depth_pruning.graph.dependency import DependencyDirection, DepGraphHelper
from depth_pruning.pruning.regime import PruneRegime
from depth_pruning.pruning.roots.base import CustomRootBinding, CustomRootRejection, RootSpec, detect_regime
from depth_pruning.pruning.roots.transform import TransformRootSpec
from depth_pruning.pruning.decision import PruningDecision
from depth_pruning.pruning.group import PruningGroup
from depth_pruning.pruning.width.plans import UnitWidthPlan
from depth_pruning.pruning.width.units import ChannelUnit, WidthUnit
from depth_pruning.pruning.importance.width_scorers.unit_scorers import ChannelScorer, UnitScorer
from depth_pruning.pruning.collection import (
    ScoredGroup,
    discover_pruning_groups,
    score_pruning_groups,
    collect_pruning_groups,
)
from depth_pruning.pruning.importance import (
    WidthActivationImportance, DepthActivationImportance,
    BaseActivationDepthImportance, DepthAngularImportance,
    AggregateDepthImportance,
    CalibratedWidthImportance,
    DepthImportance,
    MeasurementRequirements,
    WidthImportance,
    make_pruning_aware_importance,
    unscorable,
    score_cascade_per_channel,
    score_d,
)
from depth_pruning._types import (
    TORCH_CONV, TORCH_LINEAR, TORCH_BATCHNORM, TORCH_LAYERNORM,
    TORCH_GROUPNORM, TORCH_INSTANCENORM, TORCH_RMSNORM, TORCH_EMBED,
    TORCH_PRELU, TORCH_LSTM, TORCH_MHA,
    TORCH_TRANSFORM, TORCH_ACTIVATIONS, TORCH_NORMS,
    TORCH_POOLING, TORCH_DROPOUT, TORCH_RESHAPE,
)

__version__ = "0.7.0"

__all__ = [
    # Main API
    "DepthPruner",
    "PruningBatchError",
    "TracingError",
    "StalePruningDecision",
    "InvalidWidthPlan",
    # Root specs
    "RootSpec",
    "TransformRootSpec",
    "CustomRootBinding",
    "CustomRootRejection",
    "PruningGroup",
    "PruningDecision",
    # Width units
    "WidthUnit",
    "ChannelUnit",
    "UnitWidthPlan",
    "UnitScorer",
    "ChannelScorer",
    # Collection (two-phase API)
    "ScoredGroup",
    "discover_pruning_groups",
    "score_pruning_groups",
    "collect_pruning_groups",
    # Importance scoring
    "DepthImportance",
    "WidthImportance",
    "MeasurementRequirements",
    "CalibratedWidthImportance",
    "unscorable",
    "WidthActivationImportance", "DepthActivationImportance",
    "BaseActivationDepthImportance", "DepthAngularImportance",
    "AggregateDepthImportance",
    "PruneRegime",
    "detect_regime",
    "score_cascade_per_channel",
    "score_d",
    # Pruning-aware TP scorer factory
    "make_pruning_aware_importance",
    # Custom pruner helpers
    "OperationPruner",
    "RMSNormPruner",
    "build_dep_graph_args",
    "build_merged_custom_pruners",
    "discover_activation_types",
    "discover_rmsnorm_types",
    "is_rmsnorm_type",
    # Type references (individual)
    "TORCH_CONV", "TORCH_LINEAR", "TORCH_BATCHNORM", "TORCH_LAYERNORM",
    "TORCH_GROUPNORM", "TORCH_INSTANCENORM", "TORCH_RMSNORM", "TORCH_EMBED",
    "TORCH_PRELU", "TORCH_LSTM", "TORCH_MHA",
    # Type sets (composite defaults)
    "TORCH_TRANSFORM", "TORCH_ACTIVATIONS", "TORCH_NORMS",
    "TORCH_POOLING", "TORCH_DROPOUT", "TORCH_RESHAPE",
    # Graph builders
    "GraphBuilder",
    "DynamoGraphBuilder",
    # Graph helpers
    "DependencyDirection", "DepGraphHelper",
]

from depth_pruning.graph.addition import AdditionPolicy, AdditionGroupSpec
from depth_pruning.pruning.roots.addition import AdditionRootSpec
__all__ += ["AdditionPolicy", "AdditionGroupSpec", "AdditionRootSpec"]
