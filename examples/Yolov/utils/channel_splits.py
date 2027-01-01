"""YOLO-specific tracing preparation and addition-group policy."""
from __future__ import annotations

import copy
from collections import Counter
from itertools import accumulate
from typing import NamedTuple

import torch
from torch import nn

from depth_pruning.graph.addition import AdditionPolicy, Operation
from depth_pruning.graph.addition.adapters import bind_add


def _positional_attention_add(node, ctx):
    """Treat proj(attended + pe(value)) in native YOLO Attention as internal."""
    addition = bind_add(node)
    if addition is None:
        return None
    from ultralytics.nn.modules import block

    attention = getattr(block, "Attention", None)
    if attention is None:
        return None
    for user in node.users:
        if user.op != "call_module":
            continue
        # The trace can keep the Conv wrapper or expose its first leaf, proj.conv.
        scope, _, child = user.target.removesuffix(".conv").rpartition(".")
        if child != "proj":
            continue
        owner = ctx.provenance.modules.get(scope)
        if not isinstance(owner, attention) or getattr(owner.forward, "__func__", None) is not attention.forward:
            continue
        pe = f"{scope}.pe" if scope else "pe"
        if any(n.op == "call_module" and (n.target == pe or n.target.startswith(pe + "."))
               for n in addition.operands):
            return Operation(atomic=True)
    return None


YOLO_ADDITION_POLICY = AdditionPolicy.standard().with_operation(_positional_attention_add)


class _ChannelParts(NamedTuple):
    """The block's native split/chunk selects tensors already computed by its branches."""

    values: tuple[torch.Tensor, ...]
    widths: tuple[int, ...]
    axis: int

    def split(self, sections, dim=0):
        if isinstance(sections, int):
            width = sum(self.widths)
            sections = tuple(min(sections, width - i) for i in range(0, width, sections))
        if dim != self.axis or tuple(sections) != self.widths:
            raise ValueError(f"Expected a channel split of {self.widths} on dimension {self.axis}")
        return self.values

    def chunk(self, chunks, dim=0):
        width = sum(self.widths)
        return self.split((width + chunks - 1) // chunks, dim)


def _slice_outputs(layer, start, stop):
    for name, param in list(layer.named_parameters(recurse=False)):
        part = param.detach()[start:stop].clone()
        setattr(layer, name, nn.Parameter(part, requires_grad=param.requires_grad))
    for name, buffer in list(layer.named_buffers(recurse=False)):
        if buffer.ndim:  # Keep each BatchNorm's scalar num_batches_tracked.
            setattr(layer, name, buffer[start:stop].clone())


class SplitProjection(nn.Module):
    """Compute each channel range with its own Conv/Linear and optional BatchNorm."""

    def __init__(self, source: nn.Module, widths: tuple[int, ...] | None = None):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv

        wrapped = type(source) is Conv
        layer = source.conv if wrapped else source
        if type(layer) is nn.Conv2d and layer.groups == 1:
            self.axis, output_attr = 1, "out_channels"
        elif type(layer) is nn.Linear:
            self.axis, output_attr = -1, "out_features"
        else:
            raise ValueError("Channel projection requires an ungrouped Conv2d or a Linear")
        channels = getattr(layer, output_attr)
        if widths is None:  # The two pieces returned by chunk(2), including odd widths.
            widths = ((channels + 1) // 2, channels // 2)
        if not widths or min(widths) <= 0 or sum(widths) != channels:
            raise ValueError(f"Invalid partition {widths} for {channels} outputs")
        if wrapped:
            pointwise = (nn.Identity, nn.SiLU, nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.GELU,
                         nn.Hardswish, nn.Hardsigmoid, nn.Sigmoid, nn.Tanh, nn.Mish)
            if type(source.act) not in pointwise:
                raise ValueError(f"Cannot partition activation {type(source.act).__name__}")
            bn = getattr(source, "bn", None)
            expected_forward = Conv.forward_fuse if bn is None else Conv.forward
            if getattr(source.forward, "__func__", None) is not expected_forward or (
                bn is not None and (type(bn) is not nn.BatchNorm2d or bn.num_features != channels)
            ):
                raise ValueError("Expected a standard or fused Ultralytics Conv")
        if any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
               for m in source.modules()):
            raise ValueError("Cannot duplicate hooks on a split projection")

        self.widths = tuple(widths)
        self.branches = nn.ModuleList()
        self.training = self.branches.training = source.training
        for start, width in zip(accumulate(widths, initial=0), widths):
            branch = copy.deepcopy(source)
            affine = branch.conv if wrapped else branch
            _slice_outputs(affine, start, start + width)
            setattr(affine, output_attr, width)
            if wrapped and getattr(branch, "bn", None) is not None:
                _slice_outputs(branch.bn, start, start + width)
                branch.bn.num_features = width
            self.branches.append(branch)

    def forward(self, x):
        """Run the independent projections and retain the original split widths and axis."""
        return _ChannelParts(tuple(branch(x) for branch in self.branches), self.widths, self.axis)


def replace_yolo_channel_splits(model: nn.Module) -> list[str]:
    """Replace direct split producers in place, preserving the enclosing YOLO forwards.

    Match the actual forward implementation so e.g. C3k2 inherits C2f's rule,
    while a subclass that implements a different operation keeps its own behavior.
    """
    from ultralytics.nn.modules import block

    producers = {}
    for name, attr, sections in (
        ("C2", "cv1", None), ("C2f", "cv1", None), ("C2fAttn", "cv1", None),
        ("PSA", "cv1", None), ("C2PSA", "cv1", None), ("RepNCSPELAN4", "cv1", None),
        ("CBLinear", "conv", "c2s"), ("SwiGLUFFN", "w12", None),
    ):
        cls = getattr(block, name, None)
        for method in ("forward", "forward_split"):
            fn = getattr(cls, method, None)
            if fn is not None:
                producers[fn] = (attr, sections)

    uses = Counter(id(t) for _, t in model.named_parameters(remove_duplicate=False))
    uses.update(id(t) for _, t in model.named_buffers(remove_duplicate=False))
    replacements = []
    for path, owner in model.named_modules():
        rule = producers.get(getattr(owner.forward, "__func__", None))
        if rule is None:
            continue
        attr, sections = rule
        source = getattr(owner, attr)
        if isinstance(source, SplitProjection):
            continue
        target = f"{path}.{attr}" if path else attr
        if any(uses[id(t)] > 1 for t in (*source.parameters(), *source.buffers())):
            raise ValueError(f"{target}: cannot separate shared projection weights or buffers")
        widths = tuple(getattr(owner, sections)) if sections else None
        try:
            replacement = SplitProjection(source, widths)
        except ValueError as exc:
            raise ValueError(f"{target}: {exc}") from exc
        replacements.append((owner, attr, target, replacement))

    for owner, attr, _, replacement in replacements:
        setattr(owner, attr, replacement)
    return [target for _, _, target, _ in replacements]


@torch.no_grad()
def prepare_yolo_for_pruning(model, inputs):
    """Return an independent eval-mode detector with its channel splits replaced.

    The same replacement on a float64 copy on the CPU must keep the predictions.
    Rounding is far below the tolerance there; in float32 it exceeds it on an
    Apple GPU and with some numbers of CPU threads.

    Ultralytics shares one SiLU between all ``Conv`` modules. Tracing gives
    each call its own copy, so no YOLO-specific step is needed for that.
    """
    model = copy.deepcopy(model).to(inputs).eval()
    check, images = copy.deepcopy(model).cpu().double(), inputs.cpu().double()
    reference = check(images)
    replace_yolo_channel_splits(check)
    torch.testing.assert_close(check(images), reference)
    replace_yolo_channel_splits(model)
    return model
