"""GT-free Nemotron 3 Diarization streaming inference. Launch using models/nemo.sh."""

import hashlib
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from nemo.collections.asr.models import SortformerEncLabelModel

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "../../baseline/.artifacts/models/nemotron/Nemotron-3-Diarization.nemo"
N01 = (
    ROOT
    / "../../../uma16-data-gen/data/N01_2026-11-25/episodes/A1/unzipped_16channel/A1-mic-01.wav"
)
BUFFERS = {"0.32": (3, 1), "0.64": (6, 2), "1.04": (9, 4)}


class Nemotron:
    def __init__(self, buffer="0.32", device="cpu", sdpa=True):
        self.device = torch.device(device)
        with CKPT.open("rb") as f:
            self.sha = hashlib.file_digest(f, "sha256").hexdigest()
        assert (
            self.sha
            == "867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d"
        )
        self.m = (
            SortformerEncLabelModel.restore_from(str(CKPT), map_location="cpu")
            .eval()
            .requires_grad_(False)
            .to(device)
        )
        self.m.async_streaming = False
        self.m.async_pad_to_max = False
        self.s = self.m.sortformer_modules
        self.s.chunk_left_context = 0
        self.s.spkcache_len = self.s.fifo_len = 264
        self.s.spkcache_update_period = 222
        self.s.activity_head.register_forward_pre_hook(self._capture)
        self.set_buffer(buffer)
        if sdpa:
            from functools import partial

            self.m.encoder.forward_internal = partial(
                self.m.encoder.forward_internal, for_export=True
            )

    def set_buffer(self, buffer):
        self.s.chunk_len, self.s.chunk_right_context = BUFFERS[str(buffer)]
        self.hop = self.s.chunk_len * 8
        self.future = self.s.chunk_right_context * 8
        self.m._check_streaming_parameters()

    def _capture(self, mod, inputs):
        self.hidden = inputs[0]

    def init(self, batch_size):
        return self.s.init_streaming_state(
            batch_size=batch_size, async_streaming=False, device=self.device
        )

    @torch.inference_mode()
    def step(self, state, pcm, history_frames=0):
        """PCM [B,T] includes 0 or 2 past frames, chunk, right context, one safety frame except EOS."""
        x = torch.as_tensor(pcm, dtype=torch.float32, device=self.device)
        B, T = x.shape
        ns = min(self.hop + self.future, (T + 159) // 160 - history_frames)
        assert ns > 0
        x = torch.nn.functional.pad(
            x, (0, max(0, (history_frames + ns) * 160 - T, 320 - T))
        )
        mel, _ = self.m.process_signal(
            x, torch.full((B,), x.shape[1], dtype=torch.long, device=self.device)
        )
        mel = mel[:, :, history_frames : history_frames + ns].transpose(1, 2)
        start = (state.spkcache.size(1) + state.fifo.size(1)) * 8
        state, p, logits, a = self.m.forward_streaming_step(
            processed_signal=mel,
            processed_signal_length=torch.full(
                (B,), ns, dtype=torch.long, device=self.device
            ),
            streaming_state=state,
            total_preds=x.new_empty(B, 0, 8),
            left_offset=0,
            right_offset=max(0, ns - self.hop),
            return_logits=True,
        )
        n = min(self.hop, ns)
        assert p.shape[1] >= n
        ret = dict(
            p=p[:, :n],
            h=self.hidden[:, start : start + n],
            activity=a[:, :n],
            logits=logits[:, :n],
        )
        self.hidden = None
        return state, {k: v.cpu().numpy().copy() for k, v in ret.items()}

    def stream(self, pcm):
        B, T = pcm.shape
        state = self.init(B)
        for pos in range(0, T, self.hop * 160):
            then = perf_counter()
            hist = 2 if pos else 0
            block = pcm[:, pos - hist * 160 : pos + (self.hop + self.future + 1) * 160]
            state, out = self.step(state, block, hist)
            yield pos, out, perf_counter() - then

    def infer(self, pcm):
        chunks = [out for _, out, _ in self.stream(pcm)]
        return {
            k: np.concatenate([out[k] for out in chunks], axis=1) for k in chunks[0]
        }


def n01():
    import soundfile as sf

    x, sr = sf.read(N01, dtype="float32")
    assert sr == 16000 and x.ndim == 1
    return x[None, :]


if __name__ == "__main__":
    m = Nemotron()
    print("params", sum(t.numel() for t in m.m.parameters()))
    x = n01()
    for b, d in [(1, 3), (8, 6), (1, 55)]:
        y = np.tile(x[:, : 16000 * d], (b, 1))
        start = perf_counter()
        for i, (_, r, ts) in enumerate(m.stream(y)):
            if i % 40 == 0:
                print("step", i, ts, {k: v.shape for k, v in r.items()})
        print("batch", b, "seconds", d, "RTF", (perf_counter() - start) / (b * d))
