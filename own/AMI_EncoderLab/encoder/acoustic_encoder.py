# Copyright 2026 The HuggingFace Inc. team. Apache-2.0, see licenses/LICENSE-Apache-2.0.txt.
# Portions adapted from Transformers 5.27.1 NemotronAsrStreamingFeatureExtractor,
# Nemotron3DiarizationFeatureStacking and Nemotron3DiarizationForAudioFrameClassification.
# Changes: right-aligned causal frontend, batch=1, hooks, independent chunk pooling.
"""공식 사전학습 모델의 단일 채널 특징 경로. 청크 안 attention은 양방향이다."""

import torch
from transformers import AutoModelForAudioFrameClassification


from tools.paths import DIARIZATION_DIR
from tools.trace_io import observe


class AcousticEncoder:
    """A fresh set of local speaker slots for every 240 ms. No cross-chunk attention."""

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
        # Direct call to the released streaming forward. The current tokens are
        # always the last three, even when the speaker cache is populated.
        captured = []
        handle = self.model.model.audio_tower.layer_norm.register_forward_hook(
            lambda m, x, out: captured.append(out[:, -3:])
        )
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
        probs = result.logits.sigmoid()
        trace(self.name + ".activity", result.logits, probs, "24 frames × 8 slots")
        trace(self.name + ".embedding", tokens, tokens.mean(1), "current tokens only")
        return tokens[0].cpu().numpy(), probs[0].cpu().numpy()
