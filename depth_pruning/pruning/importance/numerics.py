# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Compute activation importance from tensors collected during calibration."""
from __future__ import annotations

from typing import Any
import torch
from torch import nn

from depth_pruning._types import is_conv, is_linear
from depth_pruning.graph.ops import MULTIPLICATION_TARGETS


def channel_dim(t: torch.Tensor) -> int:
    """Channel axis for activation Taylor reduction and bypass alignment.

    Convention (matches TP / HF linear layouts):

    * rank 1 -- ``(C,)``
    * rank 2 -- ``(N, C)``
    * rank 3 -- ``(batch, *, C)`` e.g. ``(B, S, hidden)``; sum batch + middle
    * rank >= 4 -- ``(N, C, …)`` NCHW-style; channel axis is dim 1
    """
    if t.dim() == 3:
        return 2
    if t.dim() >= 4:
        return 1
    if t.dim() == 2:
        return 1
    return 0


def _index_select(tensor: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
    """``index_select`` with *index* on *tensor*'s device.

    Planner indices are CPU longs. MPS rejects a CPU index into an MPS
    activation (``Placeholder storage has not been allocated on MPS device``).
    """
    if index.device != tensor.device:
        index = index.to(device=tensor.device)
    return tensor.index_select(dim, index)


def align_bypass(
    x: torch.Tensor,
    y: torch.Tensor,
    y_grad: torch.Tensor,
    remove_indices: torch.Tensor,
    *,
    low: int,
    high: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Align the bypass input, output and output gradient on the channels that survive a width edit.

    The three have one shape afterwards. ``None`` when they do not fit the
    edit, for example because their channels are not on :func:`channel_dim`:
    a Linear on channels-last images has them on the last axis.
    """
    if remove_indices.numel() == 0:
        return (x, y, y_grad) if x.shape == y.shape == y_grad.shape else None
    if x.dim() != y.dim() or y.dim() == 0:
        return None
    cd = channel_dim(y)
    n_x, n_y = x.shape[cd], y.shape[cd]
    if (n_x, n_y) not in ((low, high), (high, low)) or not has_channels(y if n_y == high else x, remove_indices):
        return None
    keep = complement_indices(high, remove_indices)
    if n_y == high:
        # Expanding root (in < out): width prune removes ``remove_indices``
        # from Y (kept channels preserve relative order), then rewiring
        # feeds X positionally into the kept slots.  Consumer slot k goes
        # from Y[keep[k]] to X[k], so bypass pairs X[k] with Y[keep[k]].
        y, y_grad = _index_select(y, cd, keep), _index_select(y_grad, cd, keep)
    else:
        x = _index_select(x, cd, keep)
    return (x, y, y_grad) if x.shape == y.shape == y_grad.shape else None


def has_channels(tensor: torch.Tensor, indices: torch.Tensor | list[int]) -> bool:
    """Whether *tensor* has all the channels in *indices*, at least one, along :func:`channel_dim`."""
    indices = torch.as_tensor(indices)
    return tensor.dim() > 0 and 0 <= int(indices.min()) <= int(indices.max()) < tensor.shape[channel_dim(tensor)]


def complement_indices(n: int, remove: torch.Tensor) -> torch.Tensor:
    """Return the indices in ``range(n)`` outside *remove*, in ascending order."""
    if remove.numel() == 0:
        return torch.arange(n, dtype=torch.long)
    mask = torch.ones(n, dtype=torch.bool)
    mask[remove.to(torch.long)] = False
    return mask.nonzero(as_tuple=False).reshape(-1)


def without_channels(tensor: torch.Tensor, remove: list[int]) -> torch.Tensor:
    """Return a tensor with the specified channels removed along :func:`channel_dim`."""
    axis = channel_dim(tensor)
    return _index_select(tensor, axis, complement_indices(int(tensor.shape[axis]), torch.tensor(remove)))


def full_branch_bypass_constant(merge_target: Any | None) -> float:
    """Merge identity for a fully removed branch (importance scoring only).

    Add/sub merges replace the pruned operand with ``0``; mul merges use
    ``1`` (e.g. gated MLP ``SiLU(gate) * up`` → ``1 * up``).
    """
    if merge_target in MULTIPLICATION_TARGETS:
        return 1.0
    return 0.0


def reduce_taylor(
    terms: torch.Tensor,
    dims: tuple[int, ...] | None = None,
    *,
    multivariable: bool = False,
    batch_dim: int | None = 0,
) -> torch.Tensor:
    """Sum local Taylor terms with batch outside the multivariable absolute.

    Vectors are unbatched. For higher-rank unbatched layouts (e.g. CHW
    convolution inputs), callers explicitly pass ``batch_dim=None``.
    """
    if not multivariable:
        values = terms.abs()
        return values if dims == () else values.sum(dim=dims)

    reduce_dims = tuple(range(terms.ndim)) if dims is None else dims
    batch_dim = batch_dim if terms.ndim > 1 else None
    inner_dims = tuple(d for d in reduce_dims if d != batch_dim)
    reduced = (terms.sum(dim=inner_dims) if inner_dims else terms).abs()
    if batch_dim is not None and batch_dim in reduce_dims:
        # Inner reductions can shift the batch axis in the resulting tensor.
        batch_axis = batch_dim - sum(d < batch_dim for d in inner_dims)
        reduced = reduced.sum(dim=batch_axis)
    return reduced


def reduce_depth_taylor(
    terms: torch.Tensor,
    *,
    multivariable: bool = False,
) -> torch.Tensor:
    """Reduce spatial/token terms per channel, then sum channel scores.

    Use the same channel layout as bypass alignment. Batch and channel
    reductions both stay outside the multivariable absolute value.
    """
    axis = channel_dim(terms)
    dims = tuple(d for d in range(terms.ndim) if d != axis)
    return reduce_taylor(
        terms, dims, multivariable=multivariable,
        batch_dim=None if axis == 0 else 0,
    ).sum()


def bypass_taylor(
    x: torch.Tensor,
    y: torch.Tensor,
    y_grad: torch.Tensor,
    *,
    full_branch: bool,
    merge_target: Any | None = None,
    remove_indices: torch.Tensor | None,
    low: int,
    high: int,
    multivariable: bool = False,
) -> float | None:
    """Estimate the loss change when a bypass replaces *y* with *x*.

    Whole branches use the merge identity. Partial bypasses compare
    aligned channels, and give ``None`` when the shapes do not fit: a zero
    would say that the removal preserves the loss.
    """
    if full_branch:
        bypass_c = full_branch_bypass_constant(merge_target)
        delta = (y.detach().float() - bypass_c) * y_grad.detach().float()
        return float(reduce_depth_taylor(delta, multivariable=multivariable).item())

    remove = (
        remove_indices
        if remove_indices is not None
        else torch.tensor([], dtype=torch.long)
    )
    aligned = align_bypass(x, y, y_grad, remove, low=low, high=high)
    return None if aligned is None else residual_taylor(*aligned, multivariable=multivariable)


#: Most numbers in one ``[samples, C_x, C_y]`` block of :func:`pair_taylor`; larger batches go in parts.
_PAIR_BLOCK = 1 << 24


def pair_taylor(x: torch.Tensor, y: torch.Tensor, y_grad: torch.Tensor) -> torch.Tensor | None:
    """``[C_x, C_y]`` first-order costs of reading channel ``i`` of *x* where channel ``j`` of *y* was expected.

    ``cost[i, j] = Σ_samples |Σ_positions (y_j − x_i) · ∂L/∂y_j|``. This is
    the signed kernel of :func:`bypass_taylor`: when the channels ``K`` of
    a wider *x* stand in the places of *y* in order, ``Σ_j cost[K_j, j]``
    is that function's value with ``multivariable=True``. Channels lie on
    :func:`channel_dim`, and a tensor of rank 1 is one sample. ``None``
    when *x* and *y* differ outside the channel axis.
    """
    if x.dim() != y.dim() or y.dim() == 0 or y.shape != y_grad.shape:
        return None
    axis = channel_dim(y)
    if x.shape[:axis] + x.shape[axis + 1:] != y.shape[:axis] + y.shape[axis + 1:]:
        return None

    def rows(tensor: torch.Tensor) -> torch.Tensor:
        """*tensor* as ``[samples, channels, positions]``."""
        tensor = tensor.detach().float()
        if axis == 0:
            return tensor.reshape(1, -1, 1)
        return tensor.movedim(axis, 1).flatten(2) if tensor.dim() > 2 else tensor.unsqueeze(2)

    xs, ys, gs = rows(x), rows(y), rows(y_grad)
    expected = (ys * gs).sum(2)                                  # [N, C_y]: Σ_positions y_j · g_j
    cost = torch.zeros(xs.shape[1], ys.shape[1], dtype=xs.dtype, device=xs.device)
    step = max(1, _PAIR_BLOCK // max(1, xs.shape[1] * ys.shape[1]))
    for start in range(0, xs.shape[0], step):
        part = slice(start, start + step)
        read = torch.bmm(xs[part], gs[part].transpose(1, 2))    # [n, C_x, C_y]: Σ_positions x_i · g_j
        cost += (expected[part, None, :] - read).abs().sum(0)
    return cost


def last_token(tensor: torch.Tensor) -> torch.Tensor:
    """Rows of vectors compared by the angular score.

    Rank ``(batch, tokens, hidden)`` keeps the last token (the real token
    under left padding). Rank ``(batch, hidden)`` keeps every row. A
    feature map ``(batch, channels, *spatial)`` keeps the channel vector at
    every position, on the axis :func:`default_channel_axis` gives it.
    """
    if tensor.dim() >= 4:
        return tensor.movedim(default_channel_axis(tensor), -1).flatten(0, -2)
    if tensor.dim() == 3:
        return tensor[:, -1, :]
    if tensor.dim() == 1:
        return tensor.unsqueeze(0)
    return tensor


def angular_distance(x: torch.Tensor, z: torch.Tensor) -> float:
    """Mean ``arccos(cosine) / π`` of the last-token vectors in one batch."""
    left = last_token(x).detach().float()
    right = last_token(z).detach().float()
    left = left / left.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    right = right / right.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cosine = (left * right).sum(dim=-1).clamp(-1.0, 1.0)
    return float((torch.acos(cosine) / torch.pi).mean())


def activation_channel_axis(module: nn.Module, tensor: torch.Tensor) -> int:
    """Channel axis for supported material module boundaries."""
    if is_linear(module):
        return tensor.ndim - 1
    if is_conv(module):
        return 0 if tensor.ndim == len(module.kernel_size) + 1 else 1
    if isinstance(module, (nn.modules.batchnorm._BatchNorm, nn.GroupNorm)):
        return 1
    if isinstance(module, nn.LayerNorm) or "RMSNorm" in type(module).__name__:
        return tensor.ndim - 1
    return default_channel_axis(tensor)


def default_channel_axis(tensor: torch.Tensor) -> int:
    """Channel axis of a tensor from an unknown producer: 1 for feature maps, else the last."""
    return 1 if tensor.ndim >= 4 else max(0, tensor.ndim - 1)


def channel_taylor(activation, grad, channel_axis, *, multivariable=False):
    """One Taylor value per channel; only spatial/token positions can cancel."""
    terms = activation.detach().float() * grad.detach().float()
    axis = channel_axis % terms.ndim
    dims = tuple(d for d in range(terms.ndim) if d != axis)
    return reduce_taylor(terms, dims, multivariable=multivariable,
                         batch_dim=None if axis == 0 else 0).reshape(-1)


def residual_taylor(x, z, grad, *, multivariable=False):
    """Reduce the product of the residual difference and its output gradient to a scalar."""
    terms = (z.detach().float() - x.detach().float()) * grad.detach().float()
    return float(reduce_depth_taylor(terms, multivariable=multivariable).item())
