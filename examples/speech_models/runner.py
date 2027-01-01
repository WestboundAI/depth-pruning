"""A speech model as a pruner, and a recognizer with LibriSpeech: the passes that the scorers read, and its word error rate."""
from __future__ import annotations

from torch import nn

import depth_pruning as dp
from common.runtime import RAND_SEED
from common.task import CATEGORIES, Task
from depth_pruning.custom import CustomRoot, HeadUnit
from speech_models.asr import accumulate_weight_grads, load_recognizer, make_activation_calib_fn, word_error_rate
from speech_models.librispeech import utterances

ATTENTION = CustomRoot('attention', ('q_proj', 'k_proj', 'v_proj'), width_unit=HeadUnit())
"""Each attention block's Q/K/V projections; the graph gives each block's head counts."""


def build_pruner(model, inputs, excluded, *, depth_scorer, width_scorer):
    """Trace *model* at the shape of *inputs*. Embeddings stay, and attention is cut in whole heads."""
    return dp.DepthPruner(model, example_inputs=inputs,
                          excluded=excluded | {m for m in model.modules() if isinstance(m, nn.Embedding)},
                          custom_roots=[ATTENTION], residual_groups=True,
                          depth_importance=depth_scorer, width_importance=width_scorer,
                          graph_builder_cls=dp.DynamoGraphBuilder, dynamic_shapes=False)


class SpeechRecognizer(Task):
    """A speech recognizer on LibriSpeech, measured by its word error rate."""

    category = CATEGORIES["speech"]
    model_help = "facebook/wav2vec2-base-960h, openai/whisper-base or openai/whisper-small"

    def __init__(self, name: str, device: str, calib_size: int, eval_size: int):
        super().__init__(name, device)
        self.recognizer = load_recognizer(name, device)
        self.calibration = self.recognizer.batches(utterances("dev-clean", calib_size, seed=RAND_SEED))
        self.evaluation = self.recognizer.batches(utterances("test-clean", eval_size, seed=RAND_SEED))
        network = self.recognizer.network.model.model
        self.checkpoint = f"{name}, revision {network.config._commit_hash[:12]}"
        self.data = "LibriSpeech, dev-clean for calibration and test-clean for evaluation"

    def pruner(self, depth, width):
        """Load a fresh recognizer and trace it on the first calibration audio batch."""
        self.recognizer = load_recognizer(self.name, self.device)
        return build_pruner(self.recognizer.network, self.calibration[0].audio, self.recognizer.excluded,
                            depth_scorer=depth, width_scorer=width)

    def backward_pass(self, pruner):
        """Return the speech loss callback used for activation calibration."""
        return make_activation_calib_fn(self.recognizer, self.calibration)

    def weight_gradients(self, pruner):
        """Accumulate recognition loss gradients on the current model weights."""
        accumulate_weight_grads(self.recognizer, pruner.model, self.calibration)

    def measure(self, model, data):
        """Calculate word error rate over the supplied utterances."""
        return word_error_rate(self.recognizer, model, data)

    def macs(self, model):
        """Return ``None`` because the speech benchmark omits MAC estimates."""
        return None
