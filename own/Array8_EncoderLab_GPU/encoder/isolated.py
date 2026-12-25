"""Frozen feature taps without VAD, prototypes, diarization postprocessing or ASR.

Pass the released Nemotron model in eval mode. Start a new instance or reset
the cache at the beginning of a recording. An acoustic batch is a batch of
independent chunks. Only the context method carries the model's state.
"""

import torch


class NemotronTaps:
    def __init__(self, model):
        self.model = model.eval()
        self.reset()

    def reset(self):
        self.cache = None

    def _forward(self, features, layer, cache=None):
        captured = []
        handle = layer.register_forward_hook(
            lambda module, inputs, result: captured.append(result)
        )
        try:
            out = self.model(
                input_features=features,
                speaker_cache=cache,
                num_lookback_frames=0,
                num_lookahead_frames=0,
            )
        finally:
            handle.remove()
        if len(captured) != 1:
            raise RuntimeError("Expected one Nemotron streaming forward")
        return captured[0], out

    @torch.inference_mode()
    def acoustic(self, features):
        """Return [batch,512] from layer 15, with a fresh state per window."""
        if features.shape[1:] != (24, 128):
            raise ValueError("Expected independent 240 ms chunks")
        tokens, _ = self._forward(features, self.model.model.audio_tower.layers[14])
        return tokens.mean(1)

    @torch.inference_mode()
    def context(self, features):
        """Return the current [512] vector and unlinked [24,8] probabilities."""
        if features.shape != (1, 24, 128):
            raise ValueError("Pass one stream in time order")
        tokens, out = self._forward(
            features, self.model.model.audio_tower.layer_norm, self.cache
        )
        self.cache = out.speaker_cache
        return tokens[0, -3:].mean(0), out.logits[0].sigmoid()
