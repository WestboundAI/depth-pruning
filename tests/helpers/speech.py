"""Small random speech models of the real architectures, without a checkpoint download."""
import zlib
from types import SimpleNamespace

import pytest
import torch
from torch import nn


def small_model(family):
    transformers = pytest.importorskip('transformers')
    if family == 'whisper':
        cfg = transformers.WhisperConfig(
            vocab_size=32, num_mel_bins=8, d_model=16, encoder_layers=1, decoder_layers=1,
            encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
            decoder_ffn_dim=32, max_source_positions=16, max_target_positions=16,
            pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1)
        cls = transformers.WhisperForConditionalGeneration
    elif family == 'wav2vec2':
        cfg = transformers.Wav2Vec2Config(
            vocab_size=32, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=32, conv_dim=(8, 8, 8), conv_stride=(2, 2, 2),
            conv_kernel=(3, 3, 3), num_conv_pos_embeddings=8, num_conv_pos_embedding_groups=2,
            mask_time_prob=0.0)
        cls = transformers.Wav2Vec2ForCTC
    elif family == 'speecht5':
        cfg = transformers.SpeechT5Config(
            vocab_size=32, hidden_size=16, encoder_layers=1, decoder_layers=1,
            encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
            decoder_ffn_dim=32, encoder_layerdrop=0, decoder_layerdrop=0, num_mel_bins=4,
            speech_decoder_prenet_units=8, speech_decoder_postnet_units=8,
            speech_decoder_postnet_layers=2, speaker_embedding_dim=8,
            max_text_positions=32, max_speech_positions=32)
        cls = transformers.SpeechT5ForTextToSpeech
    else:
        from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniTextConfig
        from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniThinkerTextModel
        cfg = Qwen2_5OmniTextConfig(
            vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2,
            rope_theta=1000000., rope_scaling={'rope_type': 'default', 'mrope_section': [1, 1, 2]})
        cfg._attn_implementation = 'eager'
        return SimpleNamespace(model=Qwen2_5OmniThinkerTextModel(cfg), lm_head=nn.Linear(32, 32, bias=False))
    cfg._attn_implementation = 'eager'
    return cls(cfg)


class Letters:
    """A stand-in for both checkpoints' tokenizers: one token for each word."""

    pad_token_id, eos_token_id = 0, 2

    def __call__(self, text, add_special_tokens=True):
        return SimpleNamespace(input_ids=[8 + zlib.crc32(word.encode()) % 20 for word in self.normalize(text).split()])

    def convert_tokens_to_ids(self, names):
        return [1, 3, 4, 5][:len(names)]

    def decode(self, ids):
        ids = ids.tolist()
        return " ".join(str(token) for token, before in zip(ids, [None, *ids]) if token not in (before, 0))

    def batch_decode(self, rows, skip_special_tokens):
        return [" ".join(str(token) for token in row.tolist() if token > 7) for row in rows]

    def normalize(self, text):
        return text.lower().strip(" .")


def small_recognizer(family: str, monkeypatch, device: str = "cpu"):
    """A recognizer of ``speech_models.asr`` over a small random model, with batches of three rows that it can hold."""
    from speech_models import adapters, asr

    torch.manual_seed(3)
    model = small_model(family)
    prepared = adapters.ADAPTERS[family].prepare(model, adapters.Options())
    monkeypatch.setattr(asr.RECOGNIZERS[family], "batch_size", 3)
    monkeypatch.setattr(asr, "SECONDS", 1)
    monkeypatch.setattr(asr, "RATE", 400)
    monkeypatch.setattr(asr, "TOKENS", 12)
    if family == "whisper":
        model.generation_config.suppress_tokens = [6]
        model.generation_config.begin_suppress_tokens = [2]

        def features(waveforms, **options):  # 8 mel bins and 32 frames
            frames = [torch.as_tensor(waveform, dtype=torch.float32)[:256].view(8, 32) for waveform in waveforms]
            return SimpleNamespace(input_features=torch.stack(frames))
    else:
        def features(waveform, **options):
            return SimpleNamespace(input_values=torch.as_tensor(waveform, dtype=torch.float32)[None])
    processor = SimpleNamespace(tokenizer=Letters(), feature_extractor=features)
    return asr.RECOGNIZERS[family](prepared, processor, device)
