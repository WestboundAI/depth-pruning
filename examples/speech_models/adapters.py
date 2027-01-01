"""The speech models as traced networks: one input tensor, one output tensor, and synthetic inputs of the right shape.

Task labels select models, while family adapters own their tensor interfaces. Omni deliberately
exposes its Thinker decoder, not generation or waveform pipelines.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ModelSpec:
    """Checkpoint identifier, adapter family and the part of the model to prune."""
    task: str
    hub_id: str
    family: str
    scope: str


MODELS = (
    ModelSpec('asr', 'openai/whisper-base', 'whisper', 'full encoder/decoder -> token logits'),
    ModelSpec('asr', 'openai/whisper-small', 'whisper', 'full encoder/decoder -> token logits'),
    ModelSpec('asr', 'facebook/wav2vec2-base-960h', 'wav2vec2', 'waveform encoder -> CTC logits'),
    ModelSpec('tts', 'microsoft/speecht5_tts', 'speecht5', 'text + decoder mel + speaker -> spectrogram; no vocoder'),
    ModelSpec('dialogue', 'Qwen/Qwen2.5-Omni-3B', 'omni',
              'Thinker decoder with synthetic audio embeddings + text -> logits; no encoders/Talker/waveform'),
)


DTYPES = {'float32': torch.float32, 'float16': torch.float16, 'bfloat16': torch.bfloat16}


@dataclass
class Options:
    """How an adapter loads its checkpoint, and how long its synthetic inputs are."""
    dtype: str = 'float32'
    local_files_only: bool = False
    cache_dir: str | None = None
    text_length: int = 8
    decoder_frames: int = 4
    audio_samples: int = 4000


@dataclass
class PreparedModel:
    """Traceable model, example inputs and layers to preserve during pruning."""
    model: nn.Module
    inputs: tuple[torch.Tensor, ...]
    excluded: set[str | nn.Module]


class FixedContextForward(nn.Module):
    """Bind synthetic auxiliary inputs for the exporter's single-tensor API.

    Token/mel/speaker contexts are trace fixtures, not calibration samples.
    Registered buffers follow device/dtype moves and remain visible to FX.
    """
    def __init__(self, model, auxiliary):
        super().__init__()
        self.model = model
        self.names = tuple(f'context_{i}' for i in range(len(auxiliary)))
        for name, value in zip(self.names, auxiliary):
            self.register_buffer(name, value, persistent=False)

    def forward(self, primary):
        """Supply the stored context after the variable primary input."""
        return self.model(primary, *(getattr(self, name) for name in self.names))


class WhisperForward(nn.Module):
    """Expose Whisper logits for audio features and decoder tokens."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features, decoder_ids):
        """Return decoder logits with key-value caching disabled."""
        return self.model(input_features=features, decoder_input_ids=decoder_ids,
                          use_cache=False, return_dict=False)[0]


class Wav2VecForward(nn.Module):
    """Expose frame-level CTC logits for a batch of waveforms."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, waveform):
        """Return the model's first output tensor without its result wrapper."""
        return self.model(input_values=waveform, return_dict=False)[0]


class SpeechT5Forward(nn.Module):
    """Adapt SpeechT5 synthesis to a tensor-only call for tracing."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, text_ids, decoder_mel, speaker):
        """Predict acoustic features from text, decoder context and speaker identity."""
        return self.model(input_ids=text_ids, attention_mask=torch.ones_like(text_ids),
                          decoder_input_values=decoder_mel, speaker_embeddings=speaker,
                          use_cache=False, return_dict=False)[0]


class ThinkerForward(nn.Module):
    """The documented inputs_embeds boundary, downstream of multimodal encoders."""
    def __init__(self, model):
        super().__init__()
        self.decoder = model.model
        self.head = model.lm_head

    def forward(self, text_ids, audio_embeddings):
        """Prepend the audio embeddings to the embedded text and return decoder logits."""
        text = self.decoder.embed_tokens(text_ids)
        inputs = torch.cat((audio_embeddings, text), dim=1)
        hidden = self.decoder(inputs_embeds=inputs, use_cache=False, return_dict=False)[0]
        return self.head(hidden)


def token_ids(vocab_size, length, start=None):
    """Create a deterministic batch of valid token IDs with an optional start token."""
    ids = (torch.arange(length, dtype=torch.long) % max(1, vocab_size - 4) + 3) % vocab_size
    if start is not None:
        ids[0] = start
    return ids.unsqueeze(0)


def prepare_whisper(model, args):
    """Build a Whisper example with the frame count expected by its encoder."""
    cfg = model.config
    frames = cfg.max_source_positions * model.model.encoder.conv2.stride[0]
    return PreparedModel(WhisperForward(model), (
        torch.zeros(1, cfg.num_mel_bins, frames),
        token_ids(cfg.vocab_size, args.text_length, cfg.decoder_start_token_id),
    ), {'conv1', 'conv2', 'proj_out'})


def prepare_wav2vec(model, args):
    """Create a waveform example and protect the feature extractor and output head."""
    return PreparedModel(Wav2VecForward(model), (torch.zeros(1, args.audio_samples),),
                         {'feature_extractor', 'feature_projection', 'lm_head', 'pos_conv_embed'})


def prepare_speecht5(model, args):
    """Prepare text, decoder features and a speaker embedding for synthesis."""
    cfg = model.config
    return PreparedModel(SpeechT5Forward(model), (
        token_ids(cfg.vocab_size, args.text_length, cfg.bos_token_id),
        torch.zeros(1, args.decoder_frames, cfg.num_mel_bins),
        torch.ones(1, cfg.speaker_embedding_dim),
    ), {'prenet', 'speech_decoder_postnet'})


def prepare_omni(model, args):
    """Prepare the Thinker decoder with synthetic audio embeddings and text tokens."""
    cfg = model.model.config
    return PreparedModel(ThinkerForward(model), (
        token_ids(cfg.vocab_size, args.text_length, cfg.bos_token_id),
        torch.zeros(1, 4, cfg.hidden_size),
    ), {'head'})


def load_transformers(class_name, spec, args):
    """Load the requested Transformers class with the run's checkpoint and cache settings."""
    import transformers
    cls = getattr(transformers, class_name)
    return cls.from_pretrained(spec.hub_id, torch_dtype=DTYPES[args.dtype],
                              attn_implementation='eager', local_files_only=args.local_files_only,
                              cache_dir=args.cache_dir)


@dataclass(frozen=True)
class Adapter:
    """Pair a checkpoint loader with the function that prepares its trace inputs."""
    load: Callable
    prepare: Callable


def hf_loader(name):
    """Bind a Transformers class name to the common checkpoint loader."""
    return lambda spec, args: load_transformers(name, spec, args)


ADAPTERS = {
    'whisper': Adapter(hf_loader('WhisperForConditionalGeneration'), prepare_whisper),
    'wav2vec2': Adapter(hf_loader('Wav2Vec2ForCTC'), prepare_wav2vec),
    'speecht5': Adapter(hf_loader('SpeechT5ForTextToSpeech'), prepare_speecht5),
    'omni': Adapter(hf_loader('Qwen2_5OmniThinkerForConditionalGeneration'), prepare_omni),
}
