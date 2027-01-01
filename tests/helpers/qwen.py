"""Offline language models, most of them Qwen3, and pruners shared by the tests."""
from __future__ import annotations

import pytest
import torch
import torch_pruning as tp
from torch import nn

import depth_pruning as dp

QWEN3 = dict(vocab_size=100, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
             num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64)
"""One layer with four query heads in two KV groups."""

QWEN3_5 = dict(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
               num_attention_heads=4, num_key_value_heads=2, head_dim=8,
               linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=8,
               linear_value_head_dim=8, linear_conv_kernel_dim=4,
               layer_types=["linear_attention"] * 3 + ["full_attention"],
               max_position_embeddings=64, use_cache=False)
"""Three linear-attention layers (in-place delta rule) and one full-attention layer."""


def qwen3_config(**overrides):
    """The :data:`QWEN3` config with *overrides*; skips without Transformers."""
    transformers = pytest.importorskip("transformers")
    return transformers.Qwen3Config(**{**QWEN3, **overrides})


def tiny_qwen3(num_kv_heads: int = 2, **overrides) -> nn.Module:
    """Seeded Qwen3 causal LM in eval mode."""
    transformers = pytest.importorskip("transformers")
    config = qwen3_config(**{"num_key_value_heads": num_kv_heads, **overrides})
    torch.manual_seed(0)
    return transformers.Qwen3ForCausalLM(config).eval()


def tiny_qwen3_5(**overrides) -> nn.Module:
    """Seeded Qwen3.5 causal LM in eval mode; skips without Qwen3.5 support."""
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3_5ForCausalLM"):
        pytest.skip("this transformers has no Qwen3.5")
    config = transformers.Qwen3_5TextConfig(**{**QWEN3_5, **overrides})
    torch.manual_seed(0)
    return transformers.Qwen3_5ForCausalLM(config).eval()


def tiny_language_model(family: str) -> nn.Module:
    """Seeded causal LM with two layers: ``Llama``, ``Qwen2``, ``Qwen3`` or ``Qwen3_5``."""
    options = dict(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
                   num_key_value_heads=1, head_dim=8, max_position_embeddings=128, use_cache=False)
    if family == "Qwen3_5":
        return tiny_qwen3_5(**options, linear_num_value_heads=2, linear_num_key_heads=1,
                            layer_types=["linear_attention", "full_attention"])
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    return getattr(transformers, f"{family}ForCausalLM")(getattr(transformers, f"{family}Config")(**options)).eval()


QKV = ("q_proj", "k_proj", "v_proj")
"""The projections of an attention block that are removed together."""


def qwen3_attention(**kwargs):
    """The custom root of every attention block's Q/K/V projections, cut in whole heads.

    The head widths come from the graph. *kwargs* go to ``CustomRoot``.
    Skips without the custom package.
    """
    custom = pytest.importorskip("depth_pruning.custom")
    return custom.CustomRoot("attention", QKV, width_unit=custom.HeadUnit(), **kwargs)


def make_qwen3_pruner(model: nn.Module, ids: torch.Tensor | None = None, *, heads: bool = True,
                      **overrides) -> dp.DepthPruner:
    """Exported Qwen3 pruner; magnitude scoring without addition groups unless overridden.

    With *heads*, the attention blocks are declared as :func:`qwen3_attention`
    custom roots, so the test skips without the custom package;
    ``custom_roots=`` replaces that declaration.
    """
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    ids = torch.randint(0, 100, (1, 8)) if ids is None else ids
    magnitude = tp.importance.GroupMagnitudeImportance()
    kwargs = dict(
        output_transform=lambda output: output.logits,
        graph_builder_cls=dp.DynamoGraphBuilder,
        customized_pruners={nn.SiLU: dp.OperationPruner(), Qwen3RMSNorm: dp.RMSNormPruner()},
        norm_types=dp.TORCH_NORMS | {Qwen3RMSNorm},
        excluded={"lm_head", "embed_tokens"},
        width_importance=magnitude,
        depth_importance=dp.AggregateDepthImportance(scorer=magnitude),
        residual_groups=False,
    )
    if heads and "custom_roots" not in overrides:
        kwargs["custom_roots"] = [qwen3_attention()]
    return dp.DepthPruner(model=model, example_inputs=ids, **{**kwargs, **overrides})
