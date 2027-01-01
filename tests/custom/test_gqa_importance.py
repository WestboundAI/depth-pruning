"""Tests for GQA-aware width / depth importance wrappers.

Background
----------
For Grouped-Query-Attention (GQA), Torch-Pruning's
``_GQAIndexMapping(reverse=True)`` clears ``root_idx`` on every output
hybrid at the ``repeat_kv -> expand`` edge.  Stock
``Group*Importance._reduce`` then skips any cascade row whose
``root_idxs`` contains ``None``, so K/V projection mass never enters
the aggregated per-Q-channel score tensor -- biasing both width and
depth-aggregate rankings.

These tests cover:

* :class:`TestRootIdxsRepro` -- locks in the symptom: at least one K/V
  cascade item has ``None`` in ``root_idxs`` for a Q-seeded full
  cascade on a tiny GQA model.
* :class:`TestKvChannelGeometry` -- pure-function unit tests for
  :func:`_kv_channel_to_q_channels` using the worked example from the
  plan (4 query heads, 2 KV heads, head width 8).
* :class:`TestGqaWrapperPatch` -- after wrapping, K/V cascade items
  on a copy of the group expose non-``None`` root_idxs of length
  ``L*repeat``; the original group is untouched.
* :class:`TestMhaParity` -- on an MHA cascade (``repeat == 1``) the
  wrapper short-circuits to the stock TP scorer and returns a
  bitwise-equal tensor.
* :class:`TestFactoryWiring` -- :func:`make_pruning_aware_importance`
  refreshes the binding of an already-wrapped scorer, survives
  ``copy.copy`` (the coercion done by ``AggregateDepthImportance``),
  and reads head counts live so head-prune drift is reflected.
"""

from __future__ import annotations

import copy
from dataclasses import replace

import pytest
import torch
import torch_pruning as tp
from torch import nn

import depth_pruning as dp
from depth_pruning.graph.dependency import summing_scorer
from depth_pruning.custom.head_scorer import (
    _build_block_max_heads,
    _kv_channel_to_q_channels,
    _kv_geometry,
    _KvScatter,
    _scatter_kv,
)
from depth_pruning.pruning.importance.width_scorers.tp_adapter import (
    HandlerRegistry,
    PruningAwareGroupMagnitudeImportance,
    PruningAwareGroupTaylorImportance,
    make_pruning_aware_importance,
)
from depth_pruning.pruning.importance.width_scorers.tp_adapter.reduce import _needs_custom_path
from depth_pruning.pruning.importance.width_scorers.tp_adapter.wrap import (
    adapter_binding,
    base_scorer_class,
    scores_rows_itself,
)
from tests.helpers.qwen import make_qwen3_pruner, tiny_qwen3


def _q_seeded_full_cascade(pruner: dp.DepthPruner, q_proj: nn.Module):
    """Return a fresh Q-seeded full cascade Group for *q_proj*."""
    vdg = pruner.dep_graph
    pruner_fn = vdg.get_pruner_of_module(q_proj)
    out_ch = pruner_fn.get_out_channels(q_proj)
    return vdg.get_pruning_group(q_proj, pruner_fn.prune_out_channels, list(range(out_ch)))


# ---------------------------------------------------------------------------
# §1: Repro -- K/V cascade items expose None in root_idxs (GQA only)
# ---------------------------------------------------------------------------


class TestRootIdxsRepro:
    """Locks in the symptom on the tiny GQA model."""

    def test_kv_cascade_has_none_root_idxs(self):
        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        attn = model.model.layers[0].self_attn
        group = _q_seeded_full_cascade(pruner, attn.q_proj)

        kv_modules = {attn.k_proj, attn.v_proj}
        kv_rows_with_none = [
            i
            for i, (dep, _) in enumerate(group)
            if dep.target.module in kv_modules
            and any(r is None for r in group[i].root_idxs)
        ]
        assert kv_rows_with_none, (
            "expected at least one K/V cascade row with None in root_idxs; "
            "the GQA expand edge no longer installs _GQAIndexMapping(reverse=True)"
        )

    def test_mha_cascade_has_no_none_root_idxs(self):
        """Sanity: MHA (no expand) keeps full lineage on every cascade row."""
        model = tiny_qwen3(num_kv_heads=4)
        pruner = make_qwen3_pruner(model)
        attn = model.model.layers[0].self_attn
        group = _q_seeded_full_cascade(pruner, attn.q_proj)

        for i in range(len(group)):
            assert not any(r is None for r in group[i].root_idxs), (
                "MHA cascade should have no None root_idxs; "
                "got None at item {}".format(i)
            )


# ---------------------------------------------------------------------------
# §2: Pure-function tests for _kv_channel_to_q_channels
# ---------------------------------------------------------------------------


class TestKvChannelGeometry:
    """Worked-example fixture: 4 query heads, 2 KV heads, head width 8."""

    HEAD_DIM = 8
    REPEAT = 2

    def test_kv_head_0_lower_band(self):
        # KV channel 5 -> Q channels {5, 13}: Q-head 0 ch 5 and Q-head 1 ch 5
        # both read from KV-head 0.
        assert _kv_channel_to_q_channels(5, self.HEAD_DIM, self.REPEAT) == [5, 13]

    def test_kv_head_1_upper_band(self):
        # KV channel 12 -> Q channels {20, 28}: KV-head 1 ch 4 maps to
        # Q-head 2 ch 4 (= 20) and Q-head 3 ch 4 (= 28).
        assert _kv_channel_to_q_channels(12, self.HEAD_DIM, self.REPEAT) == [20, 28]

    def test_boundary_channels(self):
        # First channel of first KV head.
        assert _kv_channel_to_q_channels(0, self.HEAD_DIM, self.REPEAT) == [0, 8]
        # Last channel of first KV head.
        assert _kv_channel_to_q_channels(7, self.HEAD_DIM, self.REPEAT) == [7, 15]
        # First channel of second KV head.
        assert _kv_channel_to_q_channels(8, self.HEAD_DIM, self.REPEAT) == [16, 24]
        # Last channel of second KV head.
        assert _kv_channel_to_q_channels(15, self.HEAD_DIM, self.REPEAT) == [23, 31]

    def test_mha_repeat_one_is_identity(self):
        # MHA: each KV channel maps to itself only.
        for c_kv in range(0, 32):
            assert _kv_channel_to_q_channels(c_kv, self.HEAD_DIM, 1) == [c_kv]

    def test_returns_ascending_q_head_order(self):
        # The list must be sorted ascending so the GroupTaylorImportance
        # ``idxs.sort()`` stays aligned with stored root_idxs.
        out = _kv_channel_to_q_channels(3, self.HEAD_DIM, self.REPEAT)
        assert out == sorted(out)

    def test_scatter_kv_dedupes_duplicate_c_kv(self):
        """Duplicate ``phys_idxs`` for the same ``c_kv`` must not double-count."""
        imp = torch.tensor([3.0, 99.0], dtype=torch.float32)
        kv = _KvScatter([0, 0], head_dim=2, repeat=2, q_axis_direct=False)
        reduced = torch.zeros(8)
        _scatter_kv(reduced, imp, kv)
        assert reduced[0] == pytest.approx(1.5)
        assert reduced[2] == pytest.approx(1.5)
        assert reduced.sum() == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# §3: Wrapper patch + scoring behaviour
# ---------------------------------------------------------------------------


class TestGqaWrapperPatch:
    """Wrapped scorer accumulates K/V mass via custom reduce; group unchanged."""

    def _setup(self):
        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        attn = model.model.layers[0].self_attn
        group = _q_seeded_full_cascade(pruner, attn.q_proj)
        wrapped = make_pruning_aware_importance(
            tp.importance.GroupMagnitudeImportance(), pruner,
        )
        return model, pruner, attn, group, wrapped

    def test_custom_path_active_on_gqa_full_cascade(self):
        _, _, _, group, wrapped = self._setup()
        assert _needs_custom_path(group, adapter_binding(wrapped))

    def test_original_group_not_mutated(self):
        _, pruner, attn, group, wrapped = self._setup()
        kv_modules = {attn.k_proj, attn.v_proj}
        # Snapshot K/V state before patch.
        before = {}
        for i in range(len(group)):
            dep, idxs = group[i]
            if dep.target.module in kv_modules:
                before[i] = (list(idxs), list(group[i].root_idxs))

        wrapped(group)

        # K/V rows on the original group still have the same idxs and
        # the same root_idxs (with None lineage intact).
        for i, (orig_idxs, orig_root) in before.items():
            dep, idxs = group[i]
            assert list(idxs) == orig_idxs
            assert list(group[i].root_idxs) == orig_root
            assert any(r is None for r in group[i].root_idxs), (
                "regression: patch leaked back into the original Group"
            )

    def test_score_includes_kv_mass_at_correct_q_positions(self):
        """Wrapped score - stock score should equal the K/V channel
        magnitudes scattered into their corresponding Q channels.

        For magnitude p=2 the per-channel local_imp at a K/V row is
        ``sum(w_row**2)``.  Split across ``repeat`` Q readers, each Q channel
        ``q`` gains ``(K[c_kv(q)] + V[c_kv(q)]) / repeat`` over stock.
        """
        model, pruner, attn, group, wrapped = self._setup()
        stock = tp.importance.GroupMagnitudeImportance()
        wrapped.group_reduction = "sum"
        wrapped.normalizer = None
        stock.group_reduction = "sum"
        stock.normalizer = None
        # Isolate K/V delta: disable RMSNorm handler branch (stock TP also
        # skips norms via target_types).
        wrapped._adapter_binding = replace(adapter_binding(wrapped), handlers=HandlerRegistry(rmsnorm_out=None))

        # Build a separate group for stock scorer to avoid any
        # interference from the wrapped path (the wrapper copies, but
        # be defensive).
        group_stock = _q_seeded_full_cascade(pruner, attn.q_proj)
        group_wrapped = _q_seeded_full_cascade(pruner, attn.q_proj)

        score_stock = stock(group_stock)
        score_wrapped = wrapped(group_wrapped)
        delta = score_wrapped - score_stock

        head_dim = 8
        repeat = 2

        # Expected contribution to delta at Q channel q from K and V.
        # local_imp for prune_linear_out_channels with p=2 is
        # sum(weight[c_kv]**2 over input dim) for c_kv = c_kv_of(q).
        K = attn.k_proj.weight.data
        V = attn.v_proj.weight.data
        expected = torch.zeros_like(delta)
        for q in range(score_stock.numel()):
            c_kv = (q // (head_dim * repeat)) * head_dim + (q % head_dim)
            expected[q] = (
                K[c_kv].pow(2).sum() + V[c_kv].pow(2).sum()
            ) / repeat

        assert torch.allclose(delta, expected, atol=1e-5), (
            f"max diff = {(delta - expected).abs().max().item():.3e}\n"
            f"delta[:8] = {delta[:8].tolist()}\n"
            f"expected[:8] = {expected[:8].tolist()}"
        )


# ---------------------------------------------------------------------------
# §4: MHA parity
# ---------------------------------------------------------------------------


class TestMhaParity:
    """On MHA Groups the wrapper short-circuits and returns a tensor
    bitwise-equal to the stock scorer.  Same for any Group with no
    ``None`` in root_idxs (e.g. a transform cascade outside attention).
    """

    def test_mha_full_cascade_bitwise_parity(self):
        model = tiny_qwen3(num_kv_heads=4)
        pruner = make_qwen3_pruner(model)
        attn = model.model.layers[0].self_attn
        group_a = _q_seeded_full_cascade(pruner, attn.q_proj)
        group_b = _q_seeded_full_cascade(pruner, attn.q_proj)

        stock = tp.importance.GroupMagnitudeImportance()
        wrapped = make_pruning_aware_importance(
            tp.importance.GroupMagnitudeImportance(),
            pruner,
            enable_units=False,
            enable_handlers=False,
        )
        score_stock = stock(group_a)
        score_wrapped = wrapped(group_b)
        assert torch.equal(score_stock, score_wrapped)

    def test_wrapper_short_circuits_when_no_none_in_root_idxs(self):
        """Root-only slice (no K/V rows) uses stock ``__call__``."""
        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        attn = model.model.layers[0].self_attn
        wrapped = make_pruning_aware_importance(
            tp.importance.GroupMagnitudeImportance(), pruner,
        )
        group = _q_seeded_full_cascade(pruner, attn.q_proj)
        root_only = type(group)()
        root_only._DG = group._DG
        root_only._group = [group._group[0]]
        assert not _needs_custom_path(root_only, adapter_binding(wrapped))


# ---------------------------------------------------------------------------
# §4b: Regression -- o_proj-rooted cascade (root not a declared member)
# ---------------------------------------------------------------------------


def _o_proj_in_cascade(pruner: dp.DepthPruner, o_proj: nn.Module):
    """Return a fresh ``o_proj.prune_in_channels``-rooted cascade.

    This is the cascade variant where the root module (``o_proj``) is
    not a member of the head unit.  The root-dependent
    ``_kv_geometry`` would return ``None`` for every row in this
    cascade -- the bug §1 fixes by switching to a root-independent
    classifier built on a per-block-max-heads map.
    """
    vdg = pruner.dep_graph
    pruner_fn = vdg.get_pruner_of_module(o_proj)
    in_ch = pruner_fn.get_in_channels(o_proj)
    return vdg.get_pruning_group(
        o_proj, pruner_fn.prune_in_channels, list(range(in_ch)),
    )


class TestOprojRootedCascade:
    """Regression for §1: when the cascade root is ``o_proj`` (not a
    member of the head unit), the patch must still fire on K/V projection
    rows because their head count is strictly less than the per-block
    max.
    """

    def _setup(self):
        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        attn = model.model.layers[0].self_attn
        group = _o_proj_in_cascade(pruner, attn.o_proj)
        wrapped = make_pruning_aware_importance(
            tp.importance.GroupMagnitudeImportance(), pruner,
        )
        return model, pruner, attn, group, wrapped

    def test_oproj_cascade_actually_has_kv_rows_with_none(self):
        """Locks in the symptom: o_proj-in-channels-rooted cascades
        include K/V rows with ``None`` in ``root_idxs``.
        """
        _, _, attn, group, _ = self._setup()
        kv_modules = {attn.k_proj, attn.v_proj}
        kv_rows_with_none = [
            i
            for i in range(len(group))
            if group[i].dep.target.module in kv_modules
            and any(r is None for r in group[i].root_idxs)
        ]
        assert kv_rows_with_none, (
            "expected at least one K/V cascade row with None root_idxs "
            "in an o_proj-rooted cascade; the GQA expand edge may have "
            "moved"
        )

    def test_oproj_cascade_custom_path_fires(self):
        """``_kv_geometry`` is root-independent: o_proj cascades still
        use the custom GQA reduce path when K/V rows have ``None`` roots.
        """
        _, _, _, group, wrapped = self._setup()
        assert _needs_custom_path(group, adapter_binding(wrapped))

    def test_oproj_cascade_score_includes_kv_mass(self):
        """The wrapped magnitude score on an o_proj-rooted cascade
        must include K/V mass.  Compared to the stock scorer it should
        gain at least the K + V channel magnitudes summed into the
        Q-channel positions that read from each K/V channel.
        """
        _, pruner, attn, group, wrapped = self._setup()
        stock = tp.importance.GroupMagnitudeImportance()
        wrapped.group_reduction = "sum"
        wrapped.normalizer = None
        stock.group_reduction = "sum"
        stock.normalizer = None

        group_stock = _o_proj_in_cascade(pruner, attn.o_proj)
        group_wrapped = _o_proj_in_cascade(pruner, attn.o_proj)

        score_stock = stock(group_stock)
        score_wrapped = wrapped(group_wrapped)
        delta = score_wrapped - score_stock

        # Every Q-channel position must gain non-zero K/V mass; if the
        # patch never fired, delta would be all zeros.
        assert delta.abs().sum().item() > 0, (
            "wrapped score == stock score on o_proj cascade -- K/V "
            "patch did not fire"
        )
        # K/V mass is nonnegative (sum of squares) and must add (not
        # subtract) to every Q channel.
        assert (delta >= -1e-6).all(), (
            f"unexpected negative delta on K/V patch: min={delta.min().item():.3e}"
        )


# ---------------------------------------------------------------------------
# §4c: Regression -- GroupTaylorImportance sort-stable pairing
# ---------------------------------------------------------------------------


class TestTaylorSortStable:
    """Regression for §1.3: ``GroupTaylorImportance.__call__`` does an
    in-place ``idxs.sort()`` before reading ``root_idxs``.  Our patch
    must stable-sort ``(c_kv, q_root)`` pairs by ``c_kv`` so the sort
    is a no-op vs. the stored ``root_idxs``.
    """

    def _setup_with_grads(self):
        """Build a tiny GQA pruner and populate ``.grad`` on every
        parameter so Taylor's per-row ``w * grad`` is well-defined.
        """
        model = tiny_qwen3()
        # Populate .grad with deterministic non-trivial values so
        # GroupTaylorImportance's local_imp != 0 on every row.
        torch.manual_seed(1)
        for p in model.parameters():
            p.grad = torch.randn_like(p)
        pruner = make_qwen3_pruner(model)
        attn = model.model.layers[0].self_attn
        return model, pruner, attn

    def test_taylor_wrapper_scores_finite_on_gqa_cascade(self):
        model, pruner, attn = self._setup_with_grads()
        wrapped = make_pruning_aware_importance(
            tp.importance.GroupTaylorImportance(
                group_reduction="sum", normalizer=None,
            ),
            pruner,
        )
        group = _q_seeded_full_cascade(pruner, attn.q_proj)
        score = wrapped(group)
        assert score is not None
        assert score.numel() == attn.q_proj.out_features
        assert torch.isfinite(score).all()

    def test_taylor_wrapped_call_does_not_raise(self):
        """Calling the wrapped Taylor scorer on a GQA cascade with
        populated grads must run end-to-end without raising and
        produce a finite score tensor of the expected length.
        """
        model, pruner, attn = self._setup_with_grads()
        wrapped = make_pruning_aware_importance(
            tp.importance.GroupTaylorImportance(
                group_reduction="sum", normalizer=None,
            ),
            pruner,
        )
        group = _q_seeded_full_cascade(pruner, attn.q_proj)
        score = wrapped(group)
        assert score.numel() == attn.q_proj.out_features
        assert torch.isfinite(score).all(), (
            f"Taylor wrapper produced non-finite scores; "
            f"first few = {score[:4].tolist()}"
        )

    def test_taylor_score_increases_vs_stock_on_kv_rows(self):
        """The wrapped Taylor score should differ from the stock score
        on at least some Q channels (K/V mass enters the sum).  We
        cannot assert ``>= stock`` everywhere because ``w * grad`` can
        be negative; only that the wrap actually fired (delta != 0).
        """
        model, pruner, attn = self._setup_with_grads()
        stock = tp.importance.GroupTaylorImportance(
            group_reduction="sum", normalizer=None,
        )
        wrapped = make_pruning_aware_importance(
            tp.importance.GroupTaylorImportance(
                group_reduction="sum", normalizer=None,
            ),
            pruner,
        )
        group_a = _q_seeded_full_cascade(pruner, attn.q_proj)
        group_b = _q_seeded_full_cascade(pruner, attn.q_proj)
        s_stock = stock(group_a)
        s_wrapped = wrapped(group_b)
        delta = s_wrapped - s_stock
        assert delta.abs().sum().item() > 0, (
            "Taylor wrapper produced bitwise-identical score; "
            "K/V patch did not fire"
        )


# ---------------------------------------------------------------------------
# §5: Factory wiring + head-count drift + sum-coercion compatibility
# ---------------------------------------------------------------------------


class TestFactoryWiring:
    """Behaviour of :func:`make_pruning_aware_importance` and the
    auto-wrap done inside :class:`DepthPruner.__init__` /
    :class:`AggregateDepthImportance.__init__`.
    """

    def test_factory_rebinds_class_and_preserves_init_attrs(self):
        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        # Custom init params on the base scorer.
        base = tp.importance.GroupMagnitudeImportance(
            p=4, group_reduction="sum", normalizer=None, bias=True,
        )
        wrapped = make_pruning_aware_importance(base, pruner)

        assert type(wrapped) is PruningAwareGroupMagnitudeImportance
        # Base __init__ attrs survive the shallow copy.
        assert wrapped.p == 4
        assert wrapped.group_reduction == "sum"
        assert wrapped.normalizer is None
        assert wrapped.bias is True
        # The binding asks the pruner itself (object identity, not a copy).
        assert adapter_binding(wrapped).units is pruner

    def test_factory_is_idempotent_on_already_wrapped(self):
        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        base = tp.importance.GroupTaylorImportance(group_reduction="sum", normalizer=None)
        once = make_pruning_aware_importance(base, pruner)
        twice = make_pruning_aware_importance(once, pruner)
        # Refresh-in-place: same instance returned.
        assert twice is once
        assert adapter_binding(twice).units is pruner

    def test_factory_wraps_any_importance_subclass(self):
        """The lazy class cache builds a wrapper for ANY TP scorer
        subclass (not just Magnitude / Taylor) so the GQA fix scales
        to BNScale, Hessian, LAMP, and user-defined scorers.
        """

        class _FakeScorer(tp.importance.GroupMagnitudeImportance):
            """Trivial subclass; the factory must wrap it on demand."""

        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        out = make_pruning_aware_importance(_FakeScorer(), pruner)

        # The wrap subclasses the user's scorer, not the canonical
        # TP base, so isinstance / subclass checks against _FakeScorer
        # still hold.
        assert isinstance(out, _FakeScorer)
        assert type(out) is not _FakeScorer  # __class__-rebound to wrapper
        assert type(out).__bases__ == (_FakeScorer,)
        assert adapter_binding(out).units is pruner

    def test_factory_falls_through_on_layout_typeerror(self):
        """If ``__class__`` rebinding raises ``TypeError`` (incompatible
        object layout from ``__slots__`` / C-extension scorer) the
        unwrapped instance is returned rather than crashing the pruner
        build.

        We trigger this by passing a slots-only class whose layout
        differs from the auto-generated subclass (which gains
        ``__dict__``).  The factory's ``except TypeError`` then takes
        over and returns the original scorer untouched.
        """

        class _SlotsOnlyScorer:
            __slots__ = ()

            def __call__(self, group):
                return torch.zeros(1)

        scorer = _SlotsOnlyScorer()
        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        out = make_pruning_aware_importance(scorer, pruner)

        assert out is scorer
        assert adapter_binding(scorer) is None
        assert type(scorer) is _SlotsOnlyScorer

    def test_factory_does_not_mutate_original_scorer(self):
        """The user's base scorer keeps its stock TP class identity."""
        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        base = tp.importance.GroupMagnitudeImportance()
        _ = make_pruning_aware_importance(base, pruner)
        assert type(base) is tp.importance.GroupMagnitudeImportance
        assert adapter_binding(base) is None

    def test_coerce_to_sum_preserves_gqa_wrap(self):
        """``summing_scorer`` does ``copy.copy`` -- the wrapper's class
        identity and binding must survive.
        """
        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        wrapped = make_pruning_aware_importance(
            tp.importance.GroupMagnitudeImportance(group_reduction="mean"),
            pruner,
        )
        with pytest.warns(UserWarning, match="coercing"):
            coerced = summing_scorer(wrapped, warn_as="AggregateDepthImportance")
        assert type(coerced) is PruningAwareGroupMagnitudeImportance
        assert adapter_binding(coerced).units is adapter_binding(wrapped).units
        assert coerced.group_reduction == "sum"

    def test_pruner_auto_wraps_width_importance(self):
        """``DepthPruner.__init__`` must wrap a stock TP scorer in place."""
        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        assert type(pruner.width_importance) in (
            PruningAwareGroupMagnitudeImportance,
            PruningAwareGroupTaylorImportance,
        ), (
            f"expected pruner.width_importance to be GQA-wrapped, "
            f"got {type(pruner.width_importance).__name__}"
        )
        assert adapter_binding(pruner.width_importance).units is pruner

    def test_pruner_auto_binds_aggregate_depth_importance(self):
        """``DepthPruner.__init__`` must call ``bind_pruner`` on an
        AggregateDepthImportance so its inner scorer is GQA-wrapped.
        """
        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        inner = pruner.depth_importance._scorer
        assert type(inner) in (
            PruningAwareGroupMagnitudeImportance,
            PruningAwareGroupTaylorImportance,
        ), (
            f"expected AggregateDepthImportance inner scorer to be "
            f"GQA-wrapped, got {type(inner).__name__}"
        )
        assert adapter_binding(inner).units is pruner


class TestRowPlacementGate:
    """Row placement is enabled only when a declared unit's scorer places rows.

    Uniform head counts (MHA) leave every row to Torch-Pruning, while the
    handler wrap still scores RMSNorm.
    """

    def test_pruner_mha_no_gqa_machinery(self):
        model = tiny_qwen3(num_kv_heads=4)
        pruner = make_qwen3_pruner(model)
        wi = pruner.width_importance
        assert adapter_binding(wi).units is None
        assert adapter_binding(wi).rmsnorm is True


class TestHeadCountDrift:
    """After a head prune narrows the projections, the wrapper -- which
    asks the pruner it is bound to -- must see the new head counts
    without rebinding.
    """

    def test_wrapper_sees_updated_head_counts_after_head_prune(self):
        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        attn = model.model.layers[0].self_attn
        match, unit = pruner.member_unit(pruner.module_to_name[attn.q_proj])

        # Pre-prune: 4 Q heads, 2 K/V heads.
        assert unit.head_counts(pruner, match) == {attn.q_proj: 4, attn.k_proj: 2, attn.v_proj: 2}

        # The wrapper holds the pruner, not a copy of its head counts.
        live_ref = adapter_binding(pruner.width_importance).units
        assert live_ref is pruner

        # Bypassing o_proj removes one KV group: two Q heads and one K/V head.
        next(g for g in dp.discover_pruning_groups(pruner) if g.get_root_module() is attn.o_proj).prune()

        # Wrapper now sees the post-prune values WITHOUT rebinding.
        counts = unit.head_counts(adapter_binding(pruner.width_importance).units, match)
        assert counts == {attn.q_proj: 2, attn.k_proj: 1, attn.v_proj: 1}
        # repeat stays 2 here (q=2, k=1), so the wrap is still active:
        # two query heads share each key/value head.
        block_max_heads = _build_block_max_heads(counts, pruner.module_to_name)
        head_dim_repeat = _kv_geometry(attn.k_proj, counts, block_max_heads)
        assert head_dim_repeat is not None
        assert head_dim_repeat[1] == 2, (
            f"expected repeat=2 with q=2/kv=1, got {head_dim_repeat}"
        )

    def test_wrapper_deactivates_when_repeat_drops_to_one(self):
        """With as many key/value heads as query heads (MHA), the wrapper short-circuits."""
        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        attn = model.model.layers[0].self_attn

        # MHA-equivalent head counts.
        counts = {attn.q_proj: 2, attn.k_proj: 2, attn.v_proj: 2}
        block_max_heads = _build_block_max_heads(counts, pruner.module_to_name)
        geo = _kv_geometry(attn.k_proj, counts, block_max_heads)
        assert geo is None, (
            f"expected wrapper to deactivate (no repeat>1); got {geo}"
        )


class TestAdapterContracts:
    """What the adapter keeps for custom scorers, rebinding and shared stores."""

    def test_custom_scorer_class_is_wrapped_once_and_maps_back(self):
        class Custom(tp.importance.GroupMagnitudeImportance):
            pass

        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        first = make_pruning_aware_importance(Custom(), pruner)
        second = make_pruning_aware_importance(Custom(group_reduction="sum"), pruner)
        assert type(first) is type(second) and type(first).__name__ == "PruningAwareCustom"
        assert base_scorer_class(first) is Custom and base_scorer_class(Custom()) is Custom
        # A subclass that changes nothing scores the cascade as its base class does.
        stock = make_pruning_aware_importance(tp.importance.GroupMagnitudeImportance(), pruner)
        group = _q_seeded_full_cascade(pruner, model.model.layers[0].self_attn.q_proj)
        torch.testing.assert_close(first(group), stock(group), rtol=0, atol=0)

    def test_rebinding_refreshes_in_place_and_copies_keep_their_binding(self):
        gqa, mha = tiny_qwen3(), tiny_qwen3(num_kv_heads=4)
        gqa_pruner, mha_pruner = make_qwen3_pruner(gqa), make_qwen3_pruner(mha)
        k_proj = gqa.model.layers[0].self_attn.k_proj
        q_norm = gqa.model.layers[0].self_attn.q_norm

        def rows_itself(scorer, layer):
            return scores_rows_itself(scorer, layer, gqa_pruner.dep_graph.get_pruner_of_module)

        wrapped = make_pruning_aware_importance(tp.importance.GroupMagnitudeImportance(), gqa_pruner)
        snapshot = copy.copy(wrapped)
        assert rows_itself(wrapped, k_proj) and rows_itself(wrapped, q_norm)
        assert make_pruning_aware_importance(wrapped, mha_pruner) is wrapped
        # The MHA pruner has no GQA block, so K/V rows go back to the base class.
        assert not rows_itself(wrapped, k_proj) and rows_itself(wrapped, q_norm)
        assert rows_itself(snapshot, k_proj)
        # Declared units stay a live view of the pruner the scorer is bound to.
        assert make_pruning_aware_importance(wrapped, gqa_pruner) is wrapped
        gqa_pruner._member_units.pop(gqa_pruner.module_to_name[k_proj])
        assert not rows_itself(wrapped, k_proj)

    def test_activation_width_scorer_shares_its_stores_with_the_pruner_copy(self):
        width = dp.WidthActivationImportance()
        depth = dp.DepthActivationImportance(width_scorer=width)
        pruner = make_qwen3_pruner(tiny_qwen3(), width_importance=width, depth_importance=depth)
        wrapped = pruner.width_importance
        stores = ("scores", "scores_in", "bound")
        assert wrapped is not width and base_scorer_class(wrapped) is dp.WidthActivationImportance
        assert all(getattr(wrapped, name) is getattr(width, name) for name in stores)
        assert depth.calibration_result.channel_scores is wrapped.scores
        assert width.bound.pruner is pruner
        assert make_pruning_aware_importance(wrapped, pruner) is wrapped
        assert all(getattr(wrapped, name) is getattr(width, name) for name in stores)

    def test_aggregate_rebinding_scores_alike_and_leaves_the_supplied_scorer(self):
        supplied = tp.importance.GroupMagnitudeImportance(group_reduction="sum", normalizer=None)
        aggregate = dp.AggregateDepthImportance(supplied)
        pruner = make_qwen3_pruner(tiny_qwen3(), depth_importance=aggregate)
        before = [group.importance for group in pruner.get_pruning_groups()]
        aggregate.bind_pruner(pruner)
        assert [group.importance for group in pruner.get_pruning_groups()] == before
        assert type(supplied) is tp.importance.GroupMagnitudeImportance
        assert base_scorer_class(aggregate._scorer) is tp.importance.GroupMagnitudeImportance
        assert type(aggregate._scorer) is not tp.importance.GroupMagnitudeImportance
