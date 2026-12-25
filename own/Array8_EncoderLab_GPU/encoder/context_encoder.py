"""A recording-local Nemotron stream using the checkpoint's streaming config."""

from encoder.acoustic_encoder import AcousticEncoder


class ContextEncoder(AcousticEncoder):
    name = "context"

    def reset(self):
        # Called only at construction and after synthetic warmup. The first real
        # forward creates the official cache and every subsequent call reuses it.
        self.cache = None

    def stream_config(self):
        config = self.model.config.streaming_config
        return {
            k: int(getattr(config, k))
            for k in (
                "speaker_cache_length",
                "fifo_length",
                "speaker_cache_update_period",
                "num_speakers",
            )
        }
