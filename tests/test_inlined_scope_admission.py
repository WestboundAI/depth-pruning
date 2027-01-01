"""Tests for inlined ``nn_module_stack`` scope admission.

When ``torch.export`` flattens a coupled submodule (e.g. an
``RMSNorm``-like module) into primitive aten ops, the module no longer
appears as a single ``call_module`` in the FX graph -- only its scope
FQN survives as ``nn_module_stack`` metadata.  The unified chain-walk
predicate in :mod:`depth_pruning.graph.chain_walk` treats every aten
node in such a scope as a member of the coupled chain (provided all
external uses are chain-internal), and the backward full-branch walk
records the admitted scope FQN so the orphan ``nn.Module`` is
``delattr``'d from the model hierarchy alongside explicit module
deletions.

These tests exercise that admission path on a tiny Qwen3 fixture -- the
same topology the user hit in production (MLP branch removal in a
decoder layer with an inlined ``Qwen3RMSNorm``).
"""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("transformers")
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm  # noqa: E402

import depth_pruning as dp  # noqa: E402
from depth_pruning.graph.chain_walk import innermost_stack_fqn  # noqa: E402
from depth_pruning.pruning.group import PruningGroup  # noqa: E402
from depth_pruning.pruning.roots import TransformRootSpec  # noqa: E402
from tests.helpers.qwen import qwen3_config  # noqa: E402


def _tiny_qwen3_config() -> Qwen3Config:
    return qwen3_config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                        max_position_embeddings=256, tie_word_embeddings=False, use_cache=False)


def _populate_grads(model, example_inputs) -> None:
    """Seed ``.grad`` on every ``requires_grad`` parameter.

    The default ``tp.importance.GroupTaylorImportance`` width scorer multiplies
    ``weight.grad`` by ``weight``; without a prior backward pass the
    grads are ``None`` and pruning hard-fails.  A single dummy forward
    + backward is enough to put finite values into every gradient
    tensor -- we never read the actual loss value.
    """
    for p in model.parameters():
        p.requires_grad_(True)
    model.train()
    out = model(example_inputs).logits
    out.sum().backward()
    model.eval()


@pytest.fixture()
def pruner():
    torch.manual_seed(0)
    cfg = _tiny_qwen3_config()
    model = Qwen3ForCausalLM(cfg)
    example_inputs = torch.randint(0, cfg.vocab_size, (2, 8))
    _populate_grads(model, example_inputs)
    pruner = dp.DepthPruner(
        model=model,
        example_inputs=example_inputs,
        output_transform=lambda out: out.logits,
        graph_builder_cls=dp.DynamoGraphBuilder,
        norm_types={Qwen3RMSNorm},
        residual_groups=False,
    )
    return pruner


class TestInlinedScopeDetection:
    """The dynamo builder inlines ``Qwen3RMSNorm`` into aten ops."""

    def test_rmsnorm_scope_has_multiple_aten_nodes(self, pruner):
        graph = pruner._fx_graph.graph
        target_fqn = "model.layers.0.post_attention_layernorm"
        scope_nodes = [
            n for n in graph.nodes if innermost_stack_fqn(n) == target_fqn
        ]
        assert len(scope_nodes) > 1, (
            "expected post_attention_layernorm to be inlined into "
            "multiple aten nodes"
        )
        assert all(n.op in ("call_function", "get_attr") for n in scope_nodes)

    def test_classifier_marks_scope_nodes_as_inlined_coupled(self, pruner):
        from depth_pruning.graph.chain_walk import NodeKind

        graph = pruner._fx_graph.graph
        target_fqn = "model.layers.0.post_attention_layernorm"
        gb = pruner.group_builder
        classifier = gb.classifier

        scope_nodes = [
            n for n in graph.nodes
            if innermost_stack_fqn(n) == target_fqn
            and n.op == "call_function"
        ]
        kinds = {classifier.classify(n) for n in scope_nodes}
        assert NodeKind.INLINED_COUPLED_SCOPE in kinds


class TestMLPFullBranchRemoval:
    """Pruning the full MLP branch should delattr the post-attention LN."""

    def _root_name(self, pruner, layer_idx: int, sub: str) -> str:
        return f"model.layers.{layer_idx}.mlp.{sub}"

    def _hierarchy_has(self, pruner, fqn: str) -> bool:
        mod = pruner.model
        for part in fqn.split("."):
            if not hasattr(mod, part):
                return False
            mod = getattr(mod, part)
        return True

    def _build_transform_group(
        self, pruner, root_name: str,
    ) -> PruningGroup:
        """Construct a :class:`PruningGroup` for *root_name* directly.

        We bypass the importance-scored discovery path
        (:meth:`DepthPruner.get_pruning_groups`) because the default
        Taylor-based ``width_importance`` requires populated gradients.
        ``prune_payload`` itself only consumes the root spec and never
        looks at importance scores, so constructing the group manually
        is both faster and deterministic.
        """
        root_module = pruner.name_to_module[root_name]
        gb = pruner.group_builder
        coupled_op_names, coupled_scope_fqns = gb.get_coupled_ops(root_name)
        spec = TransformRootSpec(
            pruner,
            root_module=root_module,
            coupled_op_names=coupled_op_names,
            coupled_scope_fqns=coupled_scope_fqns,
        )
        return PruningGroup(pruner=pruner, root_spec=spec)

    def test_admits_layernorm_when_branch_fully_removed(self, pruner):
        layer_idx = 0
        target_fqn = f"model.layers.{layer_idx}.post_attention_layernorm"

        # Sanity: the inlined LN module is present in the hierarchy
        # before any pruning happens.
        assert self._hierarchy_has(pruner, target_fqn)

        # Prune the three MLP sub-layers in order: up_proj, gate_proj,
        # then down_proj.  After step 3 the whole MLP branch should be
        # structurally empty and the inlined RMSNorm becomes an orphan
        # that the delattr pass removes from the hierarchy.
        order = ["up_proj", "gate_proj", "down_proj"]
        for sub in order:
            root_name = self._root_name(pruner, layer_idx, sub)
            if pruner.name_to_module.get(root_name) is None:
                pytest.skip(f"{root_name} not found in model hierarchy")
            group = self._build_transform_group(pruner, root_name)
            group.prune()

        assert not self._hierarchy_has(pruner, target_fqn), (
            "post_attention_layernorm should be delattr'd once the "
            "MLP branch becomes an isolated full-branch removal"
        )
