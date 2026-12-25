# Copyright 2026 The HuggingFace Inc. team. Apache-2.0, see licenses/LICENSE-Apache-2.0.txt.
# Adapted from Transformers 5.27.1 NemotronAsrStreamingForRNNT.forward and
# generation_nemotron_asr_streaming. Greedy loop for one incremental stream.
"""Nemotron Speech 0.6B. Each ASR update consumes only already arrived Mel frames."""

import math
import torch
from transformers.models.nemotron_asr_streaming.feature_extraction_nemotron_asr_streaming import (
    LOG_ZERO_GUARD_VALUE,
)
from tokenizers import Tokenizer
from transformers import NemotronAsrStreamingForRNNT
from transformers.models.nemotron_asr_streaming.generation_nemotron_asr_streaming import (
    NemotronAsrStreamingRNNTDecoderCache,
)

from tools.paths import ASR_DIR
from tools.trace_io import observe


class StreamingASR:
    def __init__(self, device):
        self.model = (
            NemotronAsrStreamingForRNNT.from_pretrained(
                ASR_DIR,
                local_files_only=True,
                dtype=torch.float16 if device == "cuda" else torch.float32,
            )
            .to(device)
            .eval()
        )
        self.tokenizer = Tokenizer.from_file(str(ASR_DIR / "tokenizer.json"))
        self.blank = self.model.config.blank_token_id
        self.reset()

    def reset(self):
        self.cache = self.padding = self.tail = self.prediction = None
        self.decoder_cache = NemotronAsrStreamingRNNTDecoderCache(self.model.config)

    def layers(self):
        m = self.model
        yield "subsample.conv", m.encoder.subsampling.conv_in
        for i, layer in enumerate(m.encoder.subsampling.layers, 1):
            yield f"subsample.block{i}", layer
        yield "subsample.linear", m.encoder.subsampling.linear
        for i, layer in enumerate(m.encoder.layers, 1):
            yield f"conformer{i:02}", layer
        yield "encoder_projector", m.encoder_projector
        yield "token_embedding", m.decoder.embedding
        yield "lstm_2layer", m.decoder.lstm
        yield "prediction", m.decoder.decoder_projector
        yield "joint_relu", m.joint.activation
        yield "vocabulary", m.joint.head

    def predict(self, token):
        ids = torch.tensor([[token]], device=self.model.device)
        return self.model.decoder(ids, cache=self.decoder_cache)

    @torch.inference_mode()
    def step(self, mel, trace, last=False):
        # At zero right context the first 80 ms step uses one frame, then eight.
        # Group 1+8+8, then 8+8+8 under the causal mask. Carry seven Mel frames.
        m = self.model
        if self.tail is None:
            frames, used = mel, 17
        else:
            frames, used = torch.cat((self.tail, mel), dim=1), 24
        self.tail = frames[:, used:].clone()
        frames = frames[:, :used]
        if last:
            # End of stream: only the incomplete final group gets zero-wave padding.
            pad = torch.full_like(self.tail[:, :1], math.log(LOG_ZERO_GUARD_VALUE))
            frames = torch.cat((frames, self.tail, pad), dim=1)
        trace("asr.causal_frames", mel, frames)
        pieces = []
        with observe("asr", self.layers(), trace):
            out = m.get_audio_features(
                input_features=frames.to(dtype=m.dtype),
                num_lookahead_tokens=0,
                use_cache=True,
                cache=self.cache,
                padding_cache=self.padding,
            )
            self.cache, self.padding = out.cache, out.padding_cache
            if self.prediction is None:
                self.prediction = self.predict(self.blank)
            for i, frame in enumerate(out.pooler_output.split(1, dim=1)):
                for _ in range(m.config.max_symbols_per_step):
                    logits = m.joint(self.prediction, frame)
                    token = int(logits[0, 0].argmax())
                    if token == self.blank:
                        break
                    pieces.append((i, self.tokenizer.id_to_token(token)))
                    self.prediction = self.predict(token)
        return pieces
