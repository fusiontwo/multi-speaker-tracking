# Copyright 2026 The HuggingFace Inc. team. Apache-2.0, see licenses/LICENSE-Apache-2.0.txt.
# Portions adapted from Transformers 5.27.1 NemotronAsrStreamingFeatureExtractor,
# Nemotron3DiarizationFeatureStacking and Nemotron3DiarizationForAudioFrameClassification.
# Changes: right-aligned causal frontend, batch=1, hooks, independent chunk pooling.
"""공식 사전학습 모델의 단일 채널 특징 경로. 청크 안 attention은 양방향이다."""

from contextlib import contextmanager

import torch
from transformers import AutoModelForAudioFrameClassification, AutoProcessor
from transformers.models.nemotron_asr_streaming.feature_extraction_nemotron_asr_streaming import (
    LOG_ZERO_GUARD_VALUE,
)

from tools.paths import DIARIZATION_DIR, MODEL_ID, REVISION
from tools.trace_io import Trace


def frontend(chunk, ref_index, extractor, trace):
    """센터 패딩을 쓰지 않고 과거 353샘플로 시작한다. 24개 창이 청크 끝에서 끝난다."""
    past = torch.from_numpy(chunk.past[ref_index])
    new = torch.from_numpy(chunk.x[ref_index])
    raw = torch.cat([past, new])[None]
    trace("acoustic.ref", chunk.x, new, "C,S → S · selected mic")
    trace("acoustic.left_history", new, raw, "[353 past | 3840 current]")
    x = raw[:, 1:] - extractor.preemphasis * raw[:, :-1]
    trace("acoustic.preemphasis", raw, x, "B,4192")
    window = torch.hann_window(extractor.win_length, periodic=False, dtype=torch.float32)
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
    trace("acoustic.stft", x, stft, "B,F,T · 257 bins")
    power = torch.sqrt(torch.view_as_real(stft).pow(2).sum(-1)).pow(2)
    trace("acoustic.power", stft, power, "B,F,T")
    mel = extractor.mel_filters.float() @ power
    trace("acoustic.mel", power, mel, "B,128,24")
    features = torch.log(mel + LOG_ZERO_GUARD_VALUE).permute(0, 2, 1)
    trace("acoustic.logmel", mel, features, "B,T,128")
    return features


@contextmanager
def tap_layers(model, trace):
    """모델 구현은 그대로 두고 각 실제 모듈의 입력/출력을 관찰한다."""
    handles = []

    def attach(module, name, axes="B,T,D", op=False):
        if not trace.enabled(name, op):
            return

        calls = 0

        def show(_module, args, kwargs, out):
            nonlocal calls
            calls += 1
            inp = args[0] if args else kwargs["hidden_states"]
            if isinstance(out, tuple):
                out = out[0]
            trace(name if calls == 1 else f"{name}_{calls}", inp, out, axes, op=op)

        handles.append(module.register_forward_hook(show, with_kwargs=True))

    try:
        tower = model.model.audio_tower
        attach(tower.input_layer_norm, "acoustic.input_norm")
        for i, block in enumerate(tower.layers, 1):
            prefix = f"acoustic.block{i:02d}"
            attach(block, prefix)
            if trace.detail == "ops":
                for name, module in block.named_modules():
                    if name:
                        attach(module, prefix + "." + name, op=True)
        attach(tower.layer_norm, "acoustic.final_norm")
        attach(model.model.proj, "acoustic.proj_192")
        attach(model.model.upsampler.conv, "acoustic.conv", "B,192,T → B,1536,T")
        attach(model.model.upsampler, "acoustic.subpixel", "B,T,192 → B,8T,192")
        # 분류 헤드의 동일 ReLU 모듈은 두 번 호출된다.
        attach(model.classifier.act_fn, "acoustic.head_relu", op=True)
        attach(model.classifier.dense, "acoustic.head_dense")
        attach(model.classifier.out_proj, "acoustic.all_logits", "B,8T,8")
        yield
    finally:
        for h in handles:
            h.remove()


class AcousticEncoder:
    def __init__(self, path=None, ref_mic=1, offline=False):
        if not 1 <= ref_mic <= 8:
            raise ValueError("ref_mic=1..8")
        if path is None and (DIARIZATION_DIR / "model.safetensors").is_file():
            path = DIARIZATION_DIR
        options = {"local_files_only": offline or bool(path)}
        if not path:
            options["revision"] = REVISION
        self.ref_index = ref_mic - 1
        self.extractor = AutoProcessor.from_pretrained(
            path or MODEL_ID, **options
        ).feature_extractor
        self.model = (
            AutoModelForAudioFrameClassification.from_pretrained(path or MODEL_ID, **options)
            .cpu()
            .eval()
        )

    @torch.inference_mode()
    def step(self, chunk, trace=None):
        trace = trace or Trace(active=False)
        model = self.model
        backbone = model.model
        features = frontend(chunk, self.ref_index, self.extractor, trace)
        # 공식 stacking의 zero-pad는 24가 8로 나누어떨어져 길이가 0이다.
        stacked = features.reshape(1, 3, 1024)
        trace("acoustic.stack8", features, stacked, "B,3,1024")
        current = backbone.audio_tower.embedder.projection(stacked)
        trace("acoustic.projection", stacked, current, "B,3,512")
        # 청크 밖의 토큰이나 화자 캐시는 주입하지 않는다.
        with tap_layers(model, trace):
            encoded = backbone.audio_tower(inputs_embeds=current).last_hidden_state
            h = backbone.proj(encoded)
            logits = model.classifier(backbone.upsampler(h))
        trace("acoustic.speaker_probability", logits, logits.sigmoid(), "청크 내 24프레임 × 8슬롯")
        embedding = encoded.mean(dim=1)
        trace("acoustic.embedding", encoded, embedding, "3개 토큰 시간 평균 · B,512")
        return embedding.numpy()
