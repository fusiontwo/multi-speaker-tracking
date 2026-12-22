# Copyright (c) 2020-present Silero Team. MIT, see licenses/LICENSE-context.txt.
# Adapted from silero-vad 6.2.1 (16 kHz JIT model and tinygrad_model.py) for PyTorch and chunk-level traces.
"""기준 마이크에서 발화 활동의 시간 문맥을 추출한다. 스트림마다 한 인스턴스를 쓴다."""

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from tools.paths import CONTEXT_WEIGHTS
from tools.trace_io import Trace

FRAME = 512  # 16 kHz에서 32 ms
OVERLAP = 64


class ContextEncoder:
    def __init__(self, ref_mic=1):
        if not 1 <= ref_mic <= 8:
            raise ValueError("ref_mic=1..8")
        self.ref_index = ref_mic - 1
        self.weights = load_file(CONTEXT_WEIGHTS)
        self.cell = torch.nn.LSTMCell(128, 128).eval()
        self.cell.load_state_dict(
            {key: self.weights["lstm_cell." + key] for key in self.cell.state_dict()}
        )
        self.reset()

    def reset(self):
        self.tail = torch.zeros(OVERLAP)
        self.h = torch.zeros(1, 128)
        self.c = torch.zeros(1, 128)

    @torch.inference_mode()
    def step(self, chunk, trace=None):
        trace = trace or Trace(active=False)
        w = self.weights
        wave = torch.from_numpy(chunk.x[self.ref_index])
        trace("context.ref", chunk.x, wave, "기준 채널")
        # 직전 프레임의 끝 64개와 처리 대기 중인 샘플만 보존한다.
        audio = torch.cat([self.tail, wave])
        frames = audio.unfold(0, OVERLAP + FRAME, FRAME)
        self.tail = audio[len(frames) * FRAME :].clone()
        trace(
            "context.frames", audio, frames, f"64 + 512 samples · 이월 {len(self.tail) - OVERLAP}개"
        )

        # 각 프레임 내부에서만 반사 패딩한다. 다음 프레임은 참조하지 않는다.
        padded = F.pad(frames[:, None], (0, OVERLAP), mode="reflect")
        trace("context.pad", frames, padded, "frames,1,640", op=True)
        bins = F.conv1d(padded, w["stft_conv.weight"], stride=128)
        trace("context.stft", padded, bins, "실수부 129 + 허수부 129")
        real, imag = bins.chunk(2, dim=1)
        x = torch.sqrt(real.square() + imag.square())
        trace("context.magnitude", bins, x, "frames,129,4")
        for i, stride in enumerate((1, 2, 2, 1), 1):
            name = f"conv{i}"
            y = F.conv1d(x, w[name + ".weight"], w[name + ".bias"], stride, padding=1)
            trace("context." + name, x, y, "frames,channels,time")
            x = trace(f"context.relu{i}", y, y.relu(), "ReLU")

        states = []
        for i, frame in enumerate(x.squeeze(-1).split(1), 1):
            prefix = f"context.lstm{i:02d}"
            inputs = torch.cat([frame, self.h, self.c], dim=1)
            self.h, self.c = self.cell(frame, (self.h, self.c))
            trace(prefix + ".hidden", inputs, self.h, "[x, h_prev, c_prev] → h")
            trace(prefix + ".cell", inputs, self.c, "[x, h_prev, c_prev] → c")
            states.append(self.h)
        trace("context.embedding", torch.cat(states), self.h, "마지막 완전한 프레임의 은닉 상태")
        return self.h.numpy().copy()
