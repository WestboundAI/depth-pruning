"""Exercise real speech architectures without checkpoint downloads or datasets."""
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("depth_pruning.custom")
import depth_pruning as dp
from speech_models import adapters, run_weight_magnitude as example
from speech_models.runner import ATTENTION
from tests.helpers.models import WidthSiblings
from tests.helpers.speech import small_model


@pytest.mark.parametrize('family', ['whisper', 'wav2vec2', 'speecht5', 'omni'])
def test_actual_architecture_rank_prune_and_forward_without_gradients(family):
    torch.manual_seed(11)
    model = small_model(family)
    args = example.parser().parse_args(['--steps', '1', '--top', '2', '--audio-samples', '128'])
    prepared = adapters.ADAPTERS[family].prepare(model, args)
    result = example.analyze(prepared, args)
    assert result['rankings'] and len(result['pruned']) == 1
    assert result['pruned'][0]['root'] != '?'
    assert result['parameters_after_prune'] < result['parameters_before_prune']
    assert all(p.grad is None for p in prepared.model.parameters())


def test_rank_only_preserves_weights_and_uses_magnitude_for_width():
    model = WidthSiblings().eval()
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    prepared = adapters.PreparedModel(model, (torch.ones(2, 6),), {'tail'})
    result = example.analyze(prepared, example.parser().parse_args(['--top', '1']))
    assert result['rankings']
    assert not result['pruned']
    assert result['parameters_before_prune'] == result['parameters_after_prune']
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key])
    assert all(p.grad is None for p in model.parameters())


def test_untraceable_model_is_not_reported_as_prunable(monkeypatch):
    def untraceable(*args, **kwargs):
        raise example.dp.TracingError(['torch.export: probe'])

    monkeypatch.setattr(example.dp, 'DepthPruner', untraceable)
    prepared = adapters.PreparedModel(nn.Linear(4, 4), (torch.ones(1, 4),), set())
    with pytest.raises(example.dp.TracingError, match='probe'):
        example.analyze(prepared, example.parser().parse_args([]))


def test_list_never_loads_models(monkeypatch, capsys):
    monkeypatch.setattr(example, 'run_one', lambda *a: pytest.fail('download during --list'))
    assert example.main(['--list', '--task', 'dialogue']) == 0
    output = capsys.readouterr().out
    assert 'Qwen2.5-Omni-3B' in output and 'Thinker decoder' in output
    assert 'whisper' not in output


@pytest.mark.parametrize('argv', [
    ['--models', 'unknown/model'], ['--task', 'tts', '--models', 'openai/whisper-small'],
    ['--steps', '-1'], ['--text-length', '0'],
])
def test_invalid_selection_fails_before_loading(argv):
    with pytest.raises(SystemExit) as exc:
        example.main(argv)
    assert exc.value.code == 2


def test_failure_continues_and_sets_nonzero_exit(monkeypatch, tmp_path):
    calls = []
    def load(spec, args):
        calls.append(spec.hub_id)
        if spec.hub_id.endswith('base'):
            raise RuntimeError('download probe')
        return object()
    monkeypatch.setitem(adapters.ADAPTERS, 'whisper', adapters.Adapter(load, lambda model, args: model))
    monkeypatch.setattr(example, 'analyze', lambda *a: {'rankings': [{'score': 1.0}]})
    output = tmp_path / 'results.json'
    code = example.main(['--models', 'openai/whisper-base', 'openai/whisper-small', '--output', str(output)])
    assert code == 1 and len(calls) == 2
    rows = json.loads(output.read_text())['results']
    assert [r['status'] for r in rows] == ['failed', 'ok']
    assert 'download probe' in rows[0]['error']


def test_tiny_omni_eager_logits():
    model = small_model('omni')
    prepared = adapters.prepare_omni(model, adapters.Options())
    text_ids, audio_embeddings = prepared.inputs
    prepared.model.eval()
    with torch.no_grad():
        embeddings = torch.cat((audio_embeddings, model.model.embed_tokens(text_ids)), dim=1)
        hidden = model.model(inputs_embeds=embeddings, use_cache=False).last_hidden_state
        logits = model.lm_head(hidden)
        assert logits.shape == (*embeddings.shape[:2], model.model.config.vocab_size)
        assert torch.isfinite(logits).all()
        torch.testing.assert_close(prepared.model(*prepared.inputs), logits)


def test_omni_attention_heads_come_from_the_graph():
    prepared = adapters.prepare_omni(small_model('omni'), adapters.Options())
    model = adapters.FixedContextForward(prepared.model, prepared.inputs[1:]).eval().requires_grad_(True)
    pruner = dp.DepthPruner(model, example_inputs=prepared.inputs[0], custom_roots=[ATTENTION],
                            graph_builder_cls=dp.DynamoGraphBuilder, dynamic_shapes=False)
    attn = prepared.model.decoder.layers[0].self_attn
    match, unit = pruner.member_unit(pruner.module_to_name[attn.q_proj])
    assert unit.head_counts(pruner, match) == {attn.q_proj: 4, attn.k_proj: 2, attn.v_proj: 2}
