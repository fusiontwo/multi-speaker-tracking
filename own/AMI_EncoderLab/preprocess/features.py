# Copyright 2026 The HuggingFace Inc. team. Apache-2.0, see licenses/LICENSE-Apache-2.0.txt.
# Portions adapted from Transformers 5.27.1 NemotronAsrStreamingFeatureExtractor,
# Nemotron3DiarizationFeatureStacking and Nemotron3DiarizationForAudioFrameClassification.
# Changes: right-aligned causal frontend, batch=1, hooks, independent chunk pooling.
"""Causal framing shared by the reference-microphone models."""

import torch
from transformers.models.nemotron_asr_streaming.feature_extraction_nemotron_asr_streaming import (
    LOG_ZERO_GUARD_VALUE,
)


def frontend(chunk, ref_index, extractor, trace):
    """센터 패딩을 쓰지 않고 과거 353샘플로 시작한다. 24개 창이 청크 끝에서 끝난다."""
    past = torch.from_numpy(chunk.past[ref_index])
    new = torch.from_numpy(chunk.x[ref_index])
    raw = torch.cat([past, new])[None]
    trace("mel.ref", chunk.x, new, "C,S → S · selected mic")
    trace("mel.left_history", new, raw, "[353 past | 3840 current]")
    x = raw[:, 1:] - extractor.preemphasis * raw[:, :-1]
    trace("mel.preemphasis", raw, x, "B,4192")
    window = torch.hann_window(
        extractor.win_length, periodic=False, dtype=torch.float32
    )
    stft = torch.stft(
        x,
        n_fft=extractor.n_fft,
        hop_length=extractor.hop_length,
        win_length=extractor.win_length,
        window=window,
        return_complex=True,
        center=False,
        pad_mode="constant",
    )
    trace("mel.stft", x, stft, "B,F,T · 257 bins")
    power = torch.sqrt(torch.view_as_real(stft).pow(2).sum(-1)).pow(2)
    trace("mel.power", stft, power, "B,F,T")
    mel = extractor.mel_filters.float() @ power
    trace("mel.mel", power, mel, "B,128,24")
    features = torch.log(mel + LOG_ZERO_GUARD_VALUE).permute(0, 2, 1)
    trace("mel.logmel", mel, features, "B,T,128")
    return features
