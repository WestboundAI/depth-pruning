"""LibriSpeech, the recognizers' losses and transcripts, and their pruning, on small models without downloads."""
from __future__ import annotations

import hashlib
import math
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")
soundfile = pytest.importorskip("soundfile")
pytest.importorskip("depth_pruning.custom")
import depth_pruning as dp  # noqa: E402
from speech_models import asr, librispeech, runner  # noqa: E402
from tests.helpers.speech import small_recognizer  # noqa: E402

WORDS = ["ONE", "TWO", "THREE", "FOUR", "FIVE"]


@pytest.fixture
def spoken(tmp_path):
    """Five utterances of 0.8 seconds of noise at 400 Hz."""
    rows = []
    for i, word in enumerate(WORDS):
        path = tmp_path / f"{i}.flac"
        noise = torch.rand(320, generator=torch.Generator().manual_seed(i)) - 0.5
        soundfile.write(path, noise.numpy(), 400)
        rows.append((path, " ".join([word, *WORDS[:i]])))
    return rows


# -- LibriSpeech -----------------------------------------------------------------------


def _library(root: Path) -> None:
    """Two chapters as LibriSpeech stores them: a transcript file beside the audio of its utterances."""
    for chapter, lengths in {"1/2": (0.5, 2, 3), "4/7": (2.5, 9)}.items():
        folder = root / "LibriSpeech" / "dev-clean" / chapter
        folder.mkdir(parents=True)
        stem = chapter.replace("/", "-")
        for i, seconds in enumerate(lengths):
            soundfile.write(folder / f"{stem}-{i:04}.flac", torch.zeros(int(seconds * 400)).numpy(), 400)
        (folder / f"{stem}.trans.txt").write_text(
            "".join(f"{stem}-{i:04} {WORDS[i]} {chapter}\n" for i in range(len(lengths))))


@pytest.mark.parametrize("has_filter", [True, False])
def test_a_missing_split_is_downloaded_checked_and_unpacked_once(has_filter, tmp_path, monkeypatch):
    if not has_filter:  # Python 3.10.11 and 3.11.3 cannot filter what an archive unpacks
        monkeypatch.delattr(tarfile, "data_filter", raising=False)
        unpack = tarfile.TarFile.extractall
        monkeypatch.setattr(tarfile.TarFile, "extractall", lambda tar, path: unpack(tar, path))
    _library(tmp_path / "source")
    archive = tmp_path / "dev-clean.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(tmp_path / "source" / "LibriSpeech", "LibriSpeech")
    cache, asked = tmp_path / "cache", []

    def download(url, target):
        asked.append(url)
        Path(target).write_bytes(archive.read_bytes())

    monkeypatch.setattr(librispeech, "CACHE", cache)
    monkeypatch.setattr(librispeech.urllib.request, "urlretrieve", download)
    with pytest.raises(RuntimeError, match="not the archive"):
        librispeech.fetch("dev-clean")
    assert not list(cache.iterdir())  # nothing is left of a wrong archive

    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setitem(librispeech.ARCHIVES, "dev-clean", (checksum, 1))
    rows = librispeech.utterances("dev-clean", 3, seconds=(2, 3))
    assert asked == [f"{librispeech.URL}/dev-clean.tar.gz"] * 2
    assert [path.name for path in cache.iterdir()] == ["dev-clean"]
    # The three of 2 to 3 seconds, each with its own transcript, in an order that repeats.
    assert sorted((path.stem, text) for path, text in rows) == [
        ("1-2-0001", "TWO 1/2"), ("1-2-0002", "THREE 1/2"), ("4-7-0000", "ONE 4/7")]
    assert librispeech.utterances("dev-clean", 3, seconds=(2, 3)) == rows and len(asked) == 2
    assert librispeech.utterances("dev-clean", 2, seconds=(2, 3)) == rows[:2]
    with pytest.raises(ValueError, match="has 3 utterances"):
        librispeech.utterances("dev-clean", 4, seconds=(2, 3))


# -- Transcripts and losses ------------------------------------------------------------


@pytest.mark.parametrize("reference, heard, errors", [
    ("a b c", "a b c", 0), ("a b c", "a x c", 1), ("a b c", "a c", 1), ("a b c", "a b b c", 1),
    ("a b c", "", 3), ("a", "b c d", 3), ("a b c d", "b c d e", 2),
])
def test_word_errors_are_the_fewest_edits(reference, heard, errors):
    assert asr.word_errors(reference.split(), heard.split()) == errors


def test_the_word_error_rate_counts_every_word_once():
    heard = {"A B C D": "a b c d", "E F": "e x y", "G": ""}
    recognizer = SimpleNamespace(normalize=str.lower, transcribe=lambda model, batch: [heard[t] for t in batch.texts])
    batches = [asr.Batch(None, ["A B C D", "E F"], None), asr.Batch(None, ["G"], None)]
    assert asr.word_error_rate(recognizer, torch.nn.Identity(), batches) == 3 / 7


@pytest.mark.parametrize("family", ["wav2vec2", "whisper"])
def test_silent_rows_count_for_nothing(family, monkeypatch, spoken):
    recognizer = small_recognizer(family, monkeypatch)
    first, last = recognizer.batches(spoken)
    assert [len(first.texts), len(last.texts)] == [3, 2]
    with torch.no_grad():
        losses = recognizer.losses(recognizer.network, last)
        transcripts = recognizer.transcribe(recognizer.network, last)
        last.audio[2] = 1.0
        torch.testing.assert_close(recognizer.losses(recognizer.network, last), losses)
        assert recognizer.transcribe(recognizer.network, last) == transcripts
    assert losses.shape == (2,) and (losses > 0).all() and len(transcripts) == 2


def test_the_ctc_loss_is_the_models_own(monkeypatch, spoken):
    recognizer = small_recognizer("wav2vec2", monkeypatch)
    [batch, _] = recognizer.batches(spoken)
    model = recognizer.network.model.model
    model.config.ctc_loss_reduction = "sum"
    with torch.no_grad():
        for row, (loss, target) in enumerate(zip(recognizer.losses(recognizer.network, batch), batch.targets)):
            own = model(input_values=batch.audio[row:row + 1], labels=target[None]).loss
            torch.testing.assert_close(loss * len(target), own, rtol=1e-4, atol=1e-4)


def test_whispers_transcript_is_what_decoding_token_by_token_gives(monkeypatch, spoken):
    recognizer = small_recognizer("whisper", monkeypatch)
    batch = recognizer.batches(spoken)[0]
    graph = _pruner(recognizer, batch).model
    first = len(recognizer.prompt)
    tokens = torch.full_like(batch.tokens, recognizer.end)
    tokens[:, :first] = batch.tokens[:, :first]
    ended = torch.zeros(len(tokens), dtype=torch.bool)
    with torch.no_grad():
        for position in range(first, asr.TOKENS):
            recognizer._set_tokens(graph, tokens)
            scores = graph(batch.audio)[:, position - 1]
            scores[:, recognizer.never] = -math.inf
            if position == first:
                scores[:, recognizer.not_first] = -math.inf
            following = scores.argmax(-1)
            following[ended] = recognizer.end
            ended |= following == recognizer.end
            tokens[:, position] = following
        expected = recognizer.tokenizer.batch_decode(tokens[:3, first:], skip_special_tokens=True)
        assert recognizer.transcribe(graph, batch) == expected
    assert any(expected)


def test_whispers_first_transcript_saves_passes_and_changes_no_later_one(monkeypatch, spoken):
    recognizer = small_recognizer("whisper", monkeypatch)
    batch, fresh = recognizer.batches(spoken)[0], recognizer.batches(spoken)[0]
    graph = _pruner(recognizer, batch).model
    passes = []
    set_tokens = recognizer._set_tokens
    monkeypatch.setattr(recognizer, "_set_tokens", lambda *inputs: (passes.append(1), set_tokens(*inputs)))
    with torch.no_grad():
        first = recognizer.transcribe(graph, batch)
        passes.clear()
        assert recognizer.transcribe(graph, batch) == first and len(passes) == 1
        for parameter in graph.get_submodule("model.model.model.decoder").parameters():
            parameter.neg_()  # another model, which writes something else
        other = recognizer.transcribe(graph, batch)
        assert other == recognizer.transcribe(graph, fresh) and other != first


def test_new_tokens_need_no_second_pass_over_the_audio(monkeypatch, spoken):
    recognizer = small_recognizer("whisper", monkeypatch)
    batch = recognizer.batches(spoken)[0]
    graph = _pruner(recognizer, batch).model
    once, passes = asr._AudioOnce(graph), []
    graph.get_submodule("model.model.model.encoder.conv1").register_forward_hook(lambda *_: passes.append(1))
    with torch.no_grad():
        for tokens in (batch.tokens, batch.tokens.flip(0), batch.tokens):
            recognizer._set_tokens(graph, tokens)
            fast = once(batch.audio)
            before = len(passes)
            torch.testing.assert_close(fast, graph(batch.audio))
            assert len(passes) == before + 1
    assert len(passes) == 4  # one for the three fast runs, three for the plain ones


# -- Calibration and pruning -----------------------------------------------------------


def _pruner(recognizer, batch, depth=None, width=None) -> dp.DepthPruner:
    width = width or dp.WidthActivationImportance()
    depth = depth or dp.DepthActivationImportance(width_scorer=width)
    return runner.build_pruner(recognizer.network, batch.audio, recognizer.excluded,
                               depth_scorer=depth, width_scorer=width)


DEVICES = ["cpu", pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(),
                                                               reason="needs an Apple GPU"))]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("family", ["wav2vec2", "whisper"])
def test_a_recognizer_is_calibrated_pruned_and_evaluated(family, device, monkeypatch, spoken):
    recognizer = small_recognizer(family, monkeypatch, device)
    batches = recognizer.batches(spoken)
    pruner = _pruner(recognizer, batches[0])
    native = asr.word_error_rate(recognizer, pruner.model, batches)
    pruner.calibrate(asr.make_activation_calib_fn(recognizer, batches))
    ranked = pruner.get_pruning_groups()
    assert ranked and all(math.isfinite(item.importance) for item in ranked)
    assert asr.word_error_rate(recognizer, pruner.model, batches) == native  # calibration leaves no trace
    for item in ranked:
        with_group = asr.word_error_rate(recognizer, pruner.model, batches)
        tried = item.group.trial(lambda model: asr.word_error_rate(recognizer, model, batches))
        assert tried is not None and asr.word_error_rate(recognizer, pruner.model, batches) == with_group
    pruner.step(groups=ranked[:1])
    assert asr.word_error_rate(recognizer, pruner.model, batches) >= 0


@pytest.mark.parametrize("family", ["wav2vec2", "whisper"])
def test_weight_gradients_are_those_of_the_mean_loss(family, monkeypatch, spoken):
    recognizer = small_recognizer(family, monkeypatch)
    batches = recognizer.batches(spoken)
    model = recognizer.network
    asr.accumulate_weight_grads(recognizer, model, batches)
    found = {name: parameter.grad.clone() for name, parameter in model.named_parameters() if parameter.grad is not None}
    model.zero_grad(set_to_none=True)
    for batch in batches:  # three and two utterances: the means of the batches weigh by their size
        (recognizer.losses(model, batch).mean() * len(batch.texts) / len(spoken)).backward()
    assert found
    for name, gradient in found.items():
        torch.testing.assert_close(gradient, model.get_parameter(name).grad, rtol=1e-4, atol=1e-6)
