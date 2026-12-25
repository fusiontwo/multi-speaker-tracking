"""Separate Nemotron stream. Cache state belongs solely to this branch."""

from copy import deepcopy
from transformers.models.nemotron3_diarization.modeling_nemotron3_diarization import (
    Nemotron3DiarizationSpeakerCache,
)

from encoder.acoustic_encoder import AcousticEncoder


class ContextEncoder(AcousticEncoder):
    name = "context"

    def reset(self):
        # Use the released selection / eviction algorithm with smaller budgets.
        config = deepcopy(self.model.config.streaming_config)
        config.speaker_cache_length = 64
        self.cache = Nemotron3DiarizationSpeakerCache(
            config, fifo_length=24, speaker_cache_update_period=12
        )

    def step(self, features, trace):
        c = self.cache
        before = [c.num_cache_frames, c.num_fifo_frames]
        tokens, probs = super().step(features, trace)
        trace(
            "context.memory",
            before,
            [c.num_cache_frames, c.num_fifo_frames],
            "AOSC, FIFO",
        )
        return tokens, probs
