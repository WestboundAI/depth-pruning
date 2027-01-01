"""Two speech recognizers with their loss, their greedy transcripts and their word error rate.

``Wav2Vec2`` (CTC) and ``Whisper`` (encoder and decoder) share one interface, so a pruning loop can
calibrate and evaluate either::

    recognizer = load_recognizer("facebook/wav2vec2-base-960h", "cpu")
    calibration = recognizer.batches(utterances("dev-clean", 64))
    pruner = build_pruner(recognizer.network, calibration[0].audio, recognizer.excluded, ...)
    pruner.calibrate(make_activation_calib_fn(recognizer, calibration))
    word_error_rate(recognizer, pruner.model, recognizer.batches(utterances("test-clean", 200)))

Export fixes the input shape: eight rows of ten seconds for Wav2Vec2, and one row of the 30 seconds that
Whisper always reads. Shorter audio ends in silence, and the rows that an incomplete batch lacks are silent.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.fx import GraphModule, Interpreter
from torch.nn import functional as F

from speech_models.adapters import ADAPTERS, MODELS, FixedContextForward, Options, PreparedModel
from speech_models.librispeech import Utterance

SECONDS, RATE = 10, 16_000
TOKENS = 80
"""The length of Whisper's decoder input: its prompt, the transcript and padding."""


@dataclass
class Batch:
    """One or more utterances, prepared for one recognizer."""

    audio: torch.Tensor
    """The traced input, one row for each utterance, then silent rows."""
    texts: list[str]
    """The transcripts of the utterances."""
    targets: Any
    """What the loss compares the logits with."""
    tokens: torch.Tensor | None = None
    """Whisper's decoder input: the prompt and the true transcript."""
    guess: torch.Tensor | None = None
    """The first transcript that Whisper wrote, as decoder input. The later ones start from it."""


def _waveforms(part: list[Utterance]) -> list:
    import soundfile

    return [soundfile.read(path)[0] for path, _ in part]


def _parts(rows: list[Utterance], size: int) -> list[list[Utterance]]:
    return [rows[start:start + size] for start in range(0, len(rows), size)]


class Wav2Vec2:
    """A CTC encoder. One pass gives the most likely letter of every frame."""

    batch_size = 8

    def __init__(self, prepared: PreparedModel, processor, device: str):
        self.processor, self.device, self.excluded = processor, device, prepared.excluded
        self.network = FixedContextForward(prepared.model, ()).to(device).eval().requires_grad_(True)

    def batches(self, rows: list[Utterance]) -> list[Batch]:
        """Pad audio to a fixed shape and tokenize each reference transcript for CTC."""
        batches = []
        for part in _parts(rows, self.batch_size):
            audio = torch.zeros(self.batch_size, SECONDS * RATE)
            for row, waveform in zip(audio, _waveforms(part)):
                values = self.processor.feature_extractor(waveform, sampling_rate=RATE, return_tensors="pt").input_values
                row[:values.shape[1]] = values[0]
            texts = [text for _, text in part]
            targets = [torch.tensor(self.processor.tokenizer(text).input_ids) for text in texts]
            batches.append(Batch(audio.to(self.device), texts, targets))
        return batches

    def losses(self, model: nn.Module, batch: Batch) -> torch.Tensor:
        """The CTC loss per letter of each utterance. It runs on the CPU, because MPS has no CTC loss."""
        audio = batch.audio.detach().requires_grad_(torch.is_grad_enabled())
        scores = model(audio)[:len(batch.texts)].float().cpu().log_softmax(-1).transpose(0, 1)
        lengths = torch.tensor([len(target) for target in batch.targets])
        losses = F.ctc_loss(scores, torch.cat(batch.targets), torch.full_like(lengths, len(scores)), lengths,
                            blank=self.processor.tokenizer.pad_token_id, reduction="none")
        return losses / lengths

    def transcribe(self, model: nn.Module, batch: Batch) -> list[str]:
        """Greedily decode frame predictions, ignoring unused rows in the final batch."""
        letters = model(batch.audio)[:len(batch.texts)].argmax(-1).cpu()
        return [self.processor.tokenizer.decode(row) for row in letters]

    def normalize(self, text: str) -> str:
        """Lowercase text before computing word error rate."""
        return text.lower()


class _AudioOnce(Interpreter):
    """Run a traced Whisper for new decoder tokens, but what reads the audio alone only once."""

    def __init__(self, model: GraphModule):
        super().__init__(model)
        tokens = set()  # the nodes that depend on the decoder's tokens
        for node in model.graph.nodes:
            if (node.op == "get_attr" and str(node.target).endswith("context_0")) or tokens & set(node.all_input_nodes):
                tokens.add(node)
        self.audio_nodes = [node for node in model.graph.nodes if node not in tokens]
        self.read_again = {node for node in self.audio_nodes if tokens & set(node.users)}
        self.kept: dict | None = None
        self.values: dict = {}

    def run_node(self, node):
        value = super().run_node(node)
        if node in self.read_again:
            self.values[node] = value
        return value

    def __call__(self, audio: torch.Tensor) -> torch.Tensor:
        if self.kept is not None:
            return self.run(audio, initial_env=dict(self.kept))
        logits = self.run(audio)
        self.kept = {node: self.values.get(node) for node in self.audio_nodes}
        return logits


class Whisper:
    """An encoder and a decoder that predicts each token from the audio and the tokens before it."""

    batch_size = 1
    """More would not be faster, and each row of Whisper Small takes over 2 GB in a backward pass."""

    def __init__(self, prepared: PreparedModel, processor, device: str):
        self.processor, self.device, self.excluded = processor, device, prepared.excluded
        self.tokenizer = processor.tokenizer
        self.prompt = self.tokenizer.convert_tokens_to_ids(
            ["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"])
        self.end = self.tokenizer.eos_token_id
        generation = prepared.model.model.generation_config
        self.never, self.not_first = list(generation.suppress_tokens), list(generation.begin_suppress_tokens)
        self.network = FixedContextForward(prepared.model, (torch.full((self.batch_size, TOKENS), self.end),))
        self.network.to(device).eval().requires_grad_(True)

    def batches(self, rows: list[Utterance]) -> list[Batch]:
        """Prepare audio features and decoder targets, masking the prompt and padding."""
        batches, shape = [], (self.batch_size, TOKENS)
        for part in _parts(rows, self.batch_size):
            silence = [torch.zeros(RATE).numpy()] * (self.batch_size - len(part))
            audio = self.processor.feature_extractor(
                _waveforms(part) + silence, sampling_rate=RATE, return_tensors="pt").input_features
            tokens, targets = torch.full(shape, self.end), torch.full(shape, -100)
            for row, (_, text) in enumerate(part):
                # The checkpoint writes sentences: one capital letter and a full stop.
                sentence = self.tokenizer(f" {text.capitalize()}.", add_special_tokens=False).input_ids
                ids = torch.tensor([*self.prompt, *sentence, self.end])
                if len(ids) > TOKENS:
                    raise ValueError(f"A transcript of {len(ids)} tokens does not fit into {TOKENS}")
                tokens[row, :len(ids)] = ids
                targets[row, len(self.prompt) - 1:len(ids) - 1] = ids[len(self.prompt):]
            batches.append(Batch(audio.to(self.device), [text for _, text in part], targets.to(self.device),
                                 tokens.to(self.device)))
        return batches

    @staticmethod
    @torch.no_grad()
    def _set_tokens(model: nn.Module, tokens: torch.Tensor) -> None:
        """Write the decoder's input, which the trace keeps as a buffer."""
        next(buffer for name, buffer in model.named_buffers() if name.endswith("context_0")).copy_(tokens)

    def losses(self, model: nn.Module, batch: Batch) -> torch.Tensor:
        """The cross-entropy per token of each utterance, given the true tokens before it."""
        self._set_tokens(model, batch.tokens)
        audio = batch.audio.detach().requires_grad_(torch.is_grad_enabled())
        count = len(batch.texts)
        targets = batch.targets[:count]
        losses = F.cross_entropy(model(audio)[:count].float().transpose(1, 2), targets, ignore_index=-100,
                                 reduction="none")
        return losses.sum(1) / (targets >= 0).sum(1)

    def transcribe(self, model: nn.Module, batch: Batch) -> list[str]:
        """Greedy transcripts, found by feeding the guess back until it stays the same.

        A token depends only on the tokens before it, so the one guess that repeats itself is what
        decoding token by token gives. The first guess only saves passes. It is the true transcript,
        and later the first one that the batch gave.
        """
        run = _AudioOnce(model) if isinstance(model, GraphModule) else model
        first, count = len(self.prompt), len(batch.texts)
        tokens = batch.tokens if batch.guess is None else batch.guess
        for _ in range(TOKENS):
            self._set_tokens(model, tokens)
            logits = run(batch.audio).clone()
            logits[:, :, self.never] = -math.inf
            logits[:, first - 1, self.not_first] = -math.inf
            guess = tokens.clone()
            guess[:, first:] = logits[:, first - 1:-1].argmax(-1)
            guess[:, first:][(guess[:, first:] == self.end).cumsum(1) > 0] = self.end
            done = torch.equal(guess[:count], tokens[:count])
            tokens = guess
            if done:
                break
        if batch.guess is None:
            batch.guess = tokens
        return self.tokenizer.batch_decode(tokens[:count, first:].cpu(), skip_special_tokens=True)

    def normalize(self, text: str) -> str:
        """Use the checkpoint tokenizer to normalize transcripts for scoring."""
        return self.tokenizer.normalize(text)


RECOGNIZERS = {"wav2vec2": Wav2Vec2, "whisper": Whisper}


def load_recognizer(hub_id: str, device: str) -> Wav2Vec2 | Whisper:
    """The pretrained checkpoint with its processor, ready to trace."""
    from transformers import AutoProcessor

    [spec] = [spec for spec in MODELS if spec.hub_id == hub_id]
    options, adapter = Options(), ADAPTERS[spec.family]
    prepared = adapter.prepare(adapter.load(spec, options), options)
    return RECOGNIZERS[spec.family](prepared, AutoProcessor.from_pretrained(hub_id), device)


# Calibration and evaluation


def make_activation_calib_fn(recognizer, batches: list[Batch]):
    """A repeatable backward pass for activation scorers, which freeze the parameters.

    The gradients start at the audio and, for a decoder, at the token embeddings: its first
    block reads no audio.
    """
    def forward_fn(model: nn.Module) -> None:
        for name, module in model.named_modules():
            if name.endswith("embed_tokens"):
                module.weight.requires_grad_(True)
        for batch in batches:
            model.zero_grad(set_to_none=True)
            recognizer.losses(model, batch).mean().backward()
        model.zero_grad(set_to_none=True)
    return forward_fn


def accumulate_weight_grads(recognizer, model: nn.Module, batches: list[Batch]) -> None:
    """Leave the gradient of the mean loss over all utterances on the parameters, for weight Taylor."""
    model.eval().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    count = sum(len(batch.texts) for batch in batches)
    for batch in batches:
        (recognizer.losses(model, batch).sum() / count).backward()


def word_errors(reference: list[str], heard: list[str]) -> int:
    """The fewest words to replace, add and drop that turn *heard* into *reference*."""
    row = list(range(len(heard) + 1))
    for i, word in enumerate(reference, 1):
        diagonal, row[0] = row[0], i
        for j, other in enumerate(heard, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (word != other))
    return row[-1]


@torch.no_grad()
def word_error_rate(recognizer, model: nn.Module, batches: list[Batch]) -> float:
    """Word errors of the greedy transcripts per word that was said. It can exceed 1."""
    model.eval()
    errors = words = 0
    for batch in batches:
        for text, heard in zip(batch.texts, recognizer.transcribe(model, batch)):
            reference = recognizer.normalize(text).split()
            errors += word_errors(reference, recognizer.normalize(heard).split())
            words += len(reference)
    return errors / words
