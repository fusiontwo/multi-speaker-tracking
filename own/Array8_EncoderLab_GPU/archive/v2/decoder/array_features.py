"""Causal speech and inter-channel delay cues, independent from both Nemotron streams."""

import numpy as np
import torch

from tools.paths import ROOT
from tools.prepare_weights import verify


class DelayBank:
    """Causal delay-and-sum beams for VAD only, not a speaker classifier."""

    def __init__(self, xyz, device, directions=None):
        # Sample direction cosines on a line. For a local planar array
        # steer a horizontal circle. Nonnegative delays use only past audio.
        if directions is not None:
            # Delay microphones closer to each source to align wavefronts.
            path = xyz[:, :2] @ directions.T
        elif np.count_nonzero(xyz[:, [0, 2]]) == 0:
            path = xyz[:, 1, None] * np.linspace(-0.9, 0.9, 11)
        elif np.count_nonzero(xyz[:, [1, 2]]) == 0:
            path = xyz[:, 0, None] * np.linspace(-0.9, 0.9, 11)
        else:
            th = np.arange(12) * np.pi / 6
            path = xyz[:, :2] @ np.stack([np.cos(th), np.sin(th)])
        steps = np.rint(path * 16000 / 343).astype(int)
        steps -= steps.min(axis=0)
        from preprocess.input_data import HISTORY, STEP

        if steps.max() > HISTORY:
            raise ValueError("Aperture exceeds history")
        self.index = (
            np.arange(HISTORY, HISTORY + STEP)[None, None, :] - steps[:, :, None]
        )

        self.index = torch.as_tensor(self.index, device=device)
        self.channels = torch.arange(len(xyz), device=device)[:, None, None]

    def __call__(self, chunk):
        buf = torch.cat([chunk.past, chunk.x], dim=1)
        return buf[self.channels, self.index].mean(0)


class ArrayVAD:
    """Same Silero 16 kHz network with recurrent state and 64-sample context on device."""

    def __init__(self, beams, device):
        p = ROOT / "models" / "silero_vad.jit"
        verify(p, "e1122837f4154c511485fe0b9c64455f7b929c96fbb8d79fbdb336383ebd3720")
        # Use the packaged 16 kHz core directly. Its outer wrapper creates CPU state on reset.
        self.net = torch.jit.load(str(p), map_location=device).eval()._model
        self.beams = beams
        self.offsets = torch.arange(1, 25, device=device) * 160
        self.reset()

    def reset(self):
        new = lambda *shape: torch.zeros(shape, device=self.offsets.device)
        self.state = new(2, self.beams, 128)
        self.context = new(self.beams, 64)
        self.prev = new(self.beams)
        self.tail = new(self.beams, 0)

    @torch.inference_mode()
    def step(self, x, trace):
        buf = torch.cat([self.tail, x], dim=1)
        ends = (self.offsets + self.tail.shape[1]) // 512
        out = [self.prev]
        while buf.shape[1] >= 512:
            block = torch.cat((self.context, buf[:, :512]), dim=1)
            probability, self.state = self.net(block, self.state)
            out.append(probability.flatten())
            self.context = block[:, -64:]
            buf = buf[:, 512:]
        self.tail = buf.clone()
        self.prev = out[-1]
        p = torch.stack(out).index_select(0, ends)
        trace("spatial.silero", x, p, "independent state per beam")
        return p.amax(1)
