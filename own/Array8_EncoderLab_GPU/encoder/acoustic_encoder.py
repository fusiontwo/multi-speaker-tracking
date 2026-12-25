# Copyright 2026 The HuggingFace Inc. team. Apache-2.0, see licenses/LICENSE-Apache-2.0.txt.
# Portions adapted from Transformers 5.27.1 NemotronAsrStreamingFeatureExtractor,
# Nemotron3DiarizationFeatureStacking and Nemotron3DiarizationForAudioFrameClassification.
# Changes: right-aligned causal frontend, batch=1, hooks, causal acoustic pooling.
"""공식 사전학습 모델의 단일 채널 특징 경로. 청크 안 attention은 양방향이다."""

import torch
from transformers import AutoModelForAudioFrameClassification

from tools.paths import DIARIZATION_DIR
from tools.trace_io import observe


class AcousticEncoder:
    """No speaker cache. Recompute at most 6 past/current chunks and emit the newest 24 frames."""

    name = "acoustic"

    def __init__(self, device):
        self.model = (
            AutoModelForAudioFrameClassification.from_pretrained(
                DIARIZATION_DIR, local_files_only=True
            )
            .to(device)
            .eval()
        )
        self.reset()

    def reset(self):
        self.cache = None
        self.recent = None

    def layers(self):
        m = self.model
        tower = m.model.audio_tower
        yield "stack8", tower.embedder
        yield "projection", tower.embedder.projection
        yield "input_norm", tower.input_layer_norm
        for i, block in enumerate(tower.layers, 1):
            yield f"block{i:02}", block
        yield "final_norm", tower.layer_norm
        yield "proj_192", m.model.proj
        yield "conv", m.model.upsampler.conv
        yield "subpixel", m.model.upsampler
        yield "head_dense", m.classifier.dense
        yield "head_relu", m.classifier.act_fn
        yield "logits", m.classifier.out_proj

    @torch.inference_mode()
    def step(self, features, trace):
        # Both streams run the original classifier. Only the acoustic stream
        # retains raw features, never the speaker cache. Do not repeat early audio.
        if self.name == "acoustic":
            new_features = features
            if self.recent is not None:
                features = torch.cat((self.recent, features), dim=1)
            self.recent = features[:, -120:].clone()
            trace("acoustic.trailing_input", new_features, features)
            layer = self.model.model.audio_tower.layers[14]
        else:
            layer = self.model.model.audio_tower.layer_norm
        captured = []
        handle = layer.register_forward_hook(lambda m, x, y: captured.append(y))
        try:
            with observe(self.name, self.layers(), trace):
                result = self.model(
                    input_features=features,
                    speaker_cache=self.cache,
                    num_lookahead_frames=0,
                    num_lookback_frames=0,
                )
        finally:
            handle.remove()
        tokens = captured[0]
        if self.name == "context":
            self.cache = result.speaker_cache
            if self.cache is None:
                raise RuntimeError("Streaming model returned no speaker cache")
            if trace.active:
                trace(
                    "context.memory",
                    features,
                    [self.cache.num_cache_frames, self.cache.num_fifo_frames],
                    "AOSC, FIFO after update",
                )
            tokens = tokens[:, -3:]
        logits = result.logits[:, -24:]
        probs = logits.sigmoid()
        trace(self.name + ".activity", logits, probs, "newest 24 frames × 8 slots")
        trace(
            self.name + ".embedding",
            tokens,
            tokens.mean(1),
            "acoustic block 15 / context final",
        )
        return tokens[0], probs[0]
