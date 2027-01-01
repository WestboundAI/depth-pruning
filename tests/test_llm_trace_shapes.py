"""Sequence-dependent exports must cover scoring inputs and retain their guards."""

import copy
import io

import pytest
import torch
import torch.nn.functional as F

import depth_pruning as dp
from tests.helpers.qwen import tiny_qwen3, tiny_qwen3_5


def _comparison_trace(model, ids):
    pytest.importorskip("transformers")
    pytest.importorskip("depth_pruning.custom")
    from llms.runner import build_pruner

    return build_pruner(model, [{"input_ids": ids}])


def _tiny_qwen35():
    return tiny_qwen3_5(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                        num_attention_heads=2, num_key_value_heads=1,
                        linear_num_value_heads=2, linear_num_key_heads=1,
                        layer_types=["linear_attention", "full_attention"], max_position_embeddings=2048)


def _nll(logits, ids):
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))


def test_qwen35_packed_calibration_preserves_causality_and_gradients():
    model = _tiny_qwen35()
    ids = torch.randint(0, 128, (1, 16))
    pruner = _comparison_trace(model, ids)
    held = torch.randint(0, 128, ids.shape)
    native = model(held).logits
    traced = pruner.model(held)
    torch.testing.assert_close(traced, native)

    weight = "model.layers.0.linear_attn.out_proj.weight"
    eager_grad, = torch.autograd.grad(_nll(native, held), model.get_parameter(weight))
    traced_grad, = torch.autograd.grad(_nll(traced, held), pruner.model.get_parameter(weight))
    assert eager_grad.abs().max() > 0
    torch.testing.assert_close(traced_grad, eager_grad)

    changed = held.clone()
    changed[:, 8:] = (changed[:, 8:] + 1) % 128
    with torch.no_grad():
        torch.testing.assert_close(pruner.model(changed)[:, :8], native[:, :8])


@pytest.mark.parametrize("length", [256, 1024])
def test_comparison_trace_covers_full_scoring_sequence(length):
    model = _tiny_qwen35()
    calib = torch.randint(0, 128, (1, length))
    held = torch.randint(0, 128, (1, length))
    with torch.no_grad():
        expected = model(held).logits.clone()

    # A single calibration row must still create a two-row trace, while
    # preserving the full token width used by the held-out scoring batch.
    pruner = _comparison_trace(model, calib)
    assert pruner._fx_graph is not None
    assert pruner.example_inputs.shape == (2, length)
    with torch.no_grad():
        actual = pruner.model(held)

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(_nll(actual, held), _nll(expected, held))


@pytest.mark.parametrize("length", [64, 256])
def test_qwen35_rejects_incompatible_chunk_count(length):
    model = _tiny_qwen35()
    pruner = _comparison_trace(model, torch.randint(0, 128, (1, 128)))

    with pytest.raises(RuntimeError, match="shape constraints; retrace"):
        pruner.model(torch.randint(0, 128, (1, length)))


def test_export_guards_survive_pruning_and_copy():
    model = _tiny_qwen35()
    reference = copy.deepcopy(model)
    ids = torch.randint(0, 128, (1, 128))
    pruner = _comparison_trace(model, ids)
    group = next(
        group for group in dp.discover_pruning_groups(pruner)
        if group.label == "addition[model.layers.0.linear_attn.out_proj]"
    )
    reference.model.layers[0].linear_attn.out_proj.weight.data.zero_()
    group.prune()
    pruned_copy = copy.deepcopy(pruner.model)

    with torch.no_grad():
        torch.testing.assert_close(pruned_copy(ids), reference(ids).logits)
    with pytest.raises(RuntimeError, match="shape constraints; retrace"):
        pruned_copy(torch.randint(0, 128, (1, 256)))

    artifact = io.BytesIO()
    torch.save(pruned_copy, artifact)
    artifact.seek(0)
    loaded = torch.load(artifact, weights_only=False)
    with torch.no_grad():
        torch.testing.assert_close(loaded(ids), reference(ids).logits)
    with pytest.raises(RuntimeError, match="shape constraints; retrace"):
        loaded(torch.randint(0, 128, (1, 256)))


def test_full_attention_export_keeps_supported_dynamic_lengths():
    model = tiny_qwen3(num_kv_heads=1, vocab_size=128, num_attention_heads=2,
                       max_position_embeddings=1024, use_cache=False)
    held = torch.randint(0, 128, (1, 256))
    with torch.no_grad():
        expected = model(held).logits.clone()

    pruner = _comparison_trace(model, torch.randint(0, 128, (1, 128)))
    with torch.no_grad():
        actual = pruner.model(held)

    torch.testing.assert_close(actual, expected)
