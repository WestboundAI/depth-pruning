"""A causal language model with packed text: the pruner, the passes that the scorers read, and its loss."""
from __future__ import annotations

import torch
from torch import nn
from torch.utils._pytree import tree_map_only
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import depth_pruning as dp
from common.runtime import release_memory
from common.task import CATEGORIES, Task
from depth_pruning.custom import CustomRoot, HeadUnit
from llms.utils.dataset_utils import as_batches, pack_sequences
from llms.utils.metric_utils import causal_lm_batch_loss, mean_nll

LENGTH = 512
"""The tokens of a sequence. The traced model keeps the shape guards of export, so every sequence has this length."""


def _plain_query(name: str, module: torch.nn.Module) -> bool:
    """Whether the block's query projection holds its heads alone.

    Qwen3.5's full attention packs a gate beside each query head, so its
    query projection is twice as wide as the heads its output projection
    reads, and the head unit cannot cut it in whole heads.
    """
    o_proj = getattr(module, "o_proj", None)
    return o_proj is None or module.q_proj.out_features == getattr(o_proj, "in_features", None)


ATTENTION = CustomRoot("attention", ("q_proj", "k_proj", "v_proj"), width_unit=HeadUnit(), where=_plain_query)
"""Each attention block's Q/K/V projections, removed together in whole heads read from the graph."""


def move_traced(model: torch.fx.GraphModule, device) -> None:
    """Move a traced model, with the devices that export wrote into its graph.

    Export keeps the device it ran on as a literal where the model creates tensors, such as the
    causal mask and the rotary positions, also in the subgraphs it keeps. ``Module.to`` moves
    the weights only, and the model would then stop with a device mismatch.
    """
    before = next(model.parameters()).device
    model.to(device)
    after = next(model.parameters()).device

    def moved(value):
        return after if isinstance(value, torch.device) and value.type == before.type else value

    for module in model.modules():
        if after == before or not isinstance(module, torch.fx.GraphModule):
            continue
        for node in module.graph.nodes:
            if any(isinstance(value, torch.device) for value in (*node.args, *node.kwargs.values())):
                node.args = tuple(map(moved, node.args))
                node.kwargs = {name: moved(value) for name, value in node.kwargs.items()}
        module.recompile()


class ExportBesideWeights(dp.DynamoGraphBuilder):
    """Export on the device of the weights, then move the graph to the device of the example inputs."""

    def try_build_fx_graph(self) -> None:
        """Export beside the weights, then move the traced graph to the example input device."""
        call, weights = self.example_call, next(self.model.parameters()).device
        self.example_call = tree_map_only(torch.Tensor, lambda tensor: tensor.to(weights), call)
        try:
            super().try_build_fx_graph()
        finally:
            self.example_call = call
        if self.fx_graph is not None:
            move_traced(self.fx_graph, call[0][0].device)


def build_pruner(model, calib: list[dict[str, torch.Tensor]], custom_roots=(ATTENTION,), *,
                 depth_scorer=None, width_scorer=None) -> dp.DepthPruner:
    """Trace two rows of *calib* at their full length, on the device of *model*. The pruner works on that of *calib*."""
    return dp.DepthPruner(
        model, example_inputs=torch.cat([batch["input_ids"] for batch in (calib * 2)[:2]]),
        output_transform=lambda output: output.logits,
        excluded={"lm_head", "embed_tokens"}, custom_roots=custom_roots,
        graph_builder_cls=ExportBesideWeights,
        depth_importance=depth_scorer, width_importance=width_scorer,
    )


def residual_groups(pruner: dp.DepthPruner) -> list[dp.PruningGroup]:
    """The attention and MLP blocks. Each goes whole, so no other layer changes its width."""
    return [group for group in dp.discover_pruning_groups(pruner) if isinstance(group.root_spec, dp.AdditionRootSpec)]


def _loss(model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return causal_lm_batch_loss(model, batch["input_ids"], batch["attention_mask"], batch["labels"], left_padded=False)


def make_activation_calib_fn(batches):
    """A repeatable backward pass for activation scorers, which freeze the parameters. Gradients start at the embedding."""
    def forward_fn(model: nn.Module) -> None:
        model.get_submodule("model.embed_tokens").requires_grad_(True)
        for batch in batches:
            model.zero_grad(set_to_none=True)
            _loss(model, batch).backward()
        model.zero_grad(set_to_none=True)
    return forward_fn


def accumulate_weight_grads(model: nn.Module, batches, parameters) -> None:
    """Fill ``param.grad`` of *parameters* in eval mode, so that weight Taylor reads ``|w ⊙ ∇w|``.

    The embedding is in no residual group, and its gradient alone takes 1 GB for Llama-3.2-1B.
    """
    model.eval().requires_grad_(False)
    for parameter in parameters:
        parameter.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    for index, batch in enumerate(batches, 1):
        _loss(model, batch).backward()
        print(f"  gradient sequence {index} done", flush=True)


class LanguageModel(Task):
    """A causal language model on C4 text, measured by its loss per token (NLL). Its residual blocks compete."""

    category = CATEGORIES["llms"]
    model_help = "A causal language model from the Hub or a local folder, loaded without remote code"

    def __init__(self, name: str, device: str, calib_size: int, eval_size: int, custom_roots=(ATTENTION,)):
        super().__init__(name, device)
        self.custom_roots = custom_roots
        tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=False)
        batches = as_batches(pack_sequences(tokenizer, calib_size + eval_size, LENGTH), device)
        self.calibration, self.evaluation = batches[:calib_size], batches[calib_size:]
        revision = AutoConfig.from_pretrained(name, trust_remote_code=False)._commit_hash
        self.checkpoint = f"{name}, revision {(revision or 'local')[:12]}"
        self.data = f"C4, sequences of {LENGTH} tokens"

    def pruner(self, depth, width):
        """Trace a fresh checkpoint on CPU and verify its loss on a held-out batch."""
        # Export holds the weights twice, so it runs on the CPU, and the graph then moves to the device.
        model = AutoModelForCausalLM.from_pretrained(self.name, dtype=torch.float32, trust_remote_code=False)
        probe = self.evaluation[:1]
        native = mean_nll(model, as_batches([batch["input_ids"] for batch in probe], "cpu"))
        pruner = build_pruner(model, self.calibration, self.custom_roots, depth_scorer=depth, width_scorer=width)
        del model
        release_memory(self.device)
        traced = mean_nll(pruner.model, probe)
        if abs(traced - native) > 1e-2:
            raise RuntimeError(f"The traced model has a loss of {traced:.4f}, and the model itself {native:.4f}")
        return pruner

    def rank(self, pruner):
        """Rank only the addition groups. Each removes one attention or feed-forward branch."""
        return dp.score_pruning_groups(residual_groups(pruner), pruner.depth_importance)

    def backward_pass(self, pruner):
        """Return the token-loss callback used to calibrate activation Taylor."""
        return make_activation_calib_fn(self.calibration)

    def forward_pass(self, pruner):
        """Return a calibration callback for scorers that only need forward passes."""
        return lambda model: mean_nll(model, self.calibration)

    def weight_gradients(self, pruner):
        """Compute weight gradients for the parameters owned by the candidate branches."""
        # A residual block goes without a change of width, so its own weights are all that a score reads.
        accumulate_weight_grads(pruner.model, self.calibration, [
            parameter for group in residual_groups(pruner) for parameter in group.root_spec.member_parameters()])

    def measure(self, model, data):
        """Return the mean next-token negative log-likelihood on the supplied batches."""
        return mean_nll(model, data)

    def macs(self, model):
        """Return ``None`` because the language benchmark omits MAC estimates."""
        return None
