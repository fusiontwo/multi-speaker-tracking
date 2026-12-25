"""Independent, synchronized control run and instrumented replays. No reference input."""

import json
import gc
import main as m
import torch
import numpy as np
from .data import OUT, RUN, save, sha
from tools.trace_io import Trace, observe
from tools.paths import DIARIZATION_DIR, ASR_DIR, SPATIAL_WEIGHTS, ROOT


def desc(t):
    if isinstance(t, (tuple, list)) and len(t) and torch.is_tensor(t[0]):
        t = t[0]
    if torch.is_tensor(t):
        return "x".join(map(str, t.shape)) or "scalar", str(t.dtype), str(t.device)
    if isinstance(t, list):
        return str(t), "counters", "host"
    return "unobserved", type(t).__name__, "-"


class Recorder:
    active = True
    detail = "ops"

    def __init__(self, s, phase, chunk, rows):
        self.s, self.phase, self.chunk, self.rows = s, phase, chunk, rows

    def __call__(self, name, x, y, axes="", op=False):
        a, dt, device = desc(x)
        b, dto, dev = desc(y)
        family = name.split(".")[0]
        origin = {
            "mel": "preprocess.features.frontend",
            "spatial": "encoder.spatial_encoder.SpatialEncoder",
            "acoustic": "encoder.acoustic_encoder.AcousticEncoder.step",
            "context": "encoder.context_encoder.ContextEncoder.step",
            "asr": "decoder.asr.StreamingASR.step",
            "pcm": "preprocess.input_data.stream",
            "word": "decoder.speaker.Transcript.update",
        }.get(family, "decoder.speaker")
        if any(k in name for k in ("silero", "beams")):
            origin = "decoder.array_features"
        if any(
            k in name
            for k in (
                "speech_mask",
                "phase_only",
                "id_output",
                "cluster",
            )
        ):
            origin = "decoder.speaker"
        self.rows.append(
            dict(
                session=self.s,
                phase=self.phase,
                chunk_index=self.chunk,
                layer=name,
                input=a,
                output=b,
                dtype_in=dt,
                dtype_out=dto,
                device_in=device,
                device_out=dev,
                symbol=origin,
                axes_hint=axes,
                method="CUDA replay hook or trace call",
            )
        )
        return y


def internal(model):
    for name, layer in model.named_modules():
        if name and not list(layer.children()):
            yield name, layer


@torch.inference_mode()
def run(s, rows, states):
    xyz = m.geometry(s)
    path = m.prepare_audio(s)
    meta = json.loads((RUN / s / "run.json").read_text())
    assert meta["sha256"] == sha(path)
    models, asr, fe = m.prepare(xyz)
    dec = {
        k: cls(xyz, "cuda") if k == "spatial" else cls()
        for k, (_, cls) in models.items()
        if cls is not None
    }
    vad = dec["spatial"].vad
    for _ in range(3):
        vad.step(torch.zeros((len(vad.prev), 3840), device="cuda"), Trace())
    vad.reset()
    tr = {k: m.Transcript() for k in models}
    phase_at = {
        0: "initial",
        30: "steady",
        88: "first_transfer",
        89: "after_transfer",
        162: "compression",
        176: "full_cache",
    }
    expected = np.load(RUN / s / "activity.npz")
    for i, x in enumerate(m.stream(path, 0, max(phase_at) + 1, "cuda", len(xyz))):
        t = Recorder(s, phase_at[i], i, rows) if i in phase_at else Trace()
        t("pcm.to_float", x.pcm, x.x)
        feat = m.frontend(x, 0, fe, t)
        scores = {}
        for k, (enc, _) in models.items():
            if k == "context":
                before = (
                    [enc.cache.num_cache_frames, enc.cache.num_fifo_frames]
                    if enc.cache is not None
                    else [0, 0]
                )
            with observe(
                k + ".module", internal(enc.model) if k != "spatial" else [], t
            ):
                z = enc.step(x if k == "spatial" else feat, t)
            if k == "context":
                scores[k] = z[1]
                t(k + ".slot_decisions", z[1], z[1] >= 0.5)
                after = [enc.cache.num_cache_frames, enc.cache.num_fifo_frames]
            else:
                scores[k] = (
                    dec[k].step(z, x, t) if k == "spatial" else dec[k].step(z, t)
                )
                t(k + ".id_output", z[0], scores[k])
            assert np.array_equal(
                (scores[k] >= 0.5).cpu().numpy(), expected[k][24 * i : 24 * (i + 1)]
            ), (s, i, k)
        if t.active:
            shapes = {
                row["layer"]: row["output"]
                for row in rows
                if row["session"] == s and row["phase"] == phase_at[i]
            }
            assert shapes["context.block01"] == f"1x{sum(before) + 3}x512"
            assert shapes["acoustic.block15"] == f"1x{min(18, 3 * (i + 1))}x512"
            states.append(
                dict(
                    session=s,
                    channels=len(xyz),
                    chunk=i,
                    phase=phase_at[i],
                    cache_before=before[0],
                    fifo_before=before[1],
                    context_length=sum(before) + 3,
                    cache_after=after[0],
                    fifo_after=after[1],
                    spatial_length=33 * len(xyz) + 1,
                    acoustic_length=min(18, 3 * (i + 1)),
                )
            )
        with observe("asr.module", internal(asr.model), t):
            pieces = asr.step(feat, t)
        for k in models:
            tr[k].update(scores[k], pieces, x.start, t)
    print(s, "shape probe complete", flush=True)


def main():
    rows, states = [], []
    m.require_cuda()
    for s in ["task6_recording1", "OV20_session0"]:
        run(s, rows, states)
        gc.collect()
        torch.cuda.empty_cache()
        save("layers", rows, OUT)
        save("shape_states", states, OUT)
    save(
        "model_hashes",
        [
            dict(path=str(p), sha256=sha(p))
            for p in (
                SPATIAL_WEIGHTS,
                ROOT / "models/silero_vad.jit",
                DIARIZATION_DIR / "model.safetensors",
                ASR_DIR / "model.safetensors",
                DIARIZATION_DIR / "config.json",
                ASR_DIR / "config.json",
            )
        ],
        OUT,
    )


if __name__ == "__main__":
    main()
