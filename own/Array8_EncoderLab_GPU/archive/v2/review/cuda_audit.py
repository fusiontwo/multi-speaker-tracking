"""Independent, synchronized control run and instrumented replays. No reference input."""

import json
import time
import gc
import main as m
import torch
import numpy as np
from encoder.context_encoder import ContextEncoder
from encoder.isolated import NemotronTaps
from .data import OUT, RUN, save, sha
from tools.trace_io import Trace, observe
from tools.paths import DIARIZATION_DIR, ASR_DIR, SPATIAL_WEIGHTS, ROOT


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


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
            "native": "encoder.isolated.NemotronTaps.context",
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
                "active_slots",
                "global_slots",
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
def run(s, rows, timing, states):
    xyz = m.geometry(s)
    path = m.prepare_audio(s)
    meta = json.loads((RUN / s / "run.json").read_text())
    assert meta["sha256"] == sha(path)
    models, asr, fe = m.prepare(xyz)
    dec = {
        k: cls(xyz, "cuda") if k == "spatial" else cls()
        for k, (_, cls) in models.items()
    }
    vad = dec["spatial"].vad
    for _ in range(3):
        vad.step(torch.zeros((len(vad.prev), 3840), device="cuda"), Trace())
    vad.reset()
    small = ContextEncoder("cuda")
    native = NemotronTaps(small.model)
    tr = {k: m.Transcript() for k in models}
    outs = {k: [] for k in [*models, "native", "small"]}
    n = meta["chunks"]
    itr = m.stream(path, 0, n, "cuda", len(xyz))
    log = []
    for i in range(n):
        start = stamp()
        x = next(itr)
        feat = m.frontend(x, 0, fe, Trace())
        prev = stamp()
        clock = {"frontend": prev - start}
        for k, (enc, _) in models.items():
            z = enc.step(x if k == "spatial" else feat, Trace())
            y = (
                dec[k].step(z, x, Trace())
                if k == "spatial"
                else dec[k].step(z, Trace())
            )
            if k == "context" and dec[k].should_reset(y):
                log.append(i + 1)
                dec[k].reset_window()
                enc.reset()
            outs[k].append(y)
            now = stamp()
            clock[k] = now - prev
            prev = now
        pieces = asr.step(feat, Trace(), last=i == n - 1)
        now = stamp()
        clock["asr"] = now - prev
        for k in models:
            tr[k].update(outs[k][-1], pieces, x.start, Trace())
        after = stamp()
        clock["pipeline"] = after - start
        _, scores = native.context(feat)
        outs["native"].append(scores)
        finish = stamp()
        clock["native"] = finish - after
        outs["small"].append(small.step(feat, Trace())[1])
        timing.append(
            dict(session=s, chunk=i, **{k: 1000 * v for k, v in clock.items()})
        )
        if i % 500 == 0:
            print(s, i, flush=True)
    assert meta["context_reset_after_chunks"] == log
    base = np.load(RUN / s / "activity.npz")
    for k in models:
        h = torch.cat(outs[k]).cpu().numpy() >= 0.5
        assert np.array_equal(h, base[k]), (s, k, (h != base[k]).sum())
    scores = torch.cat(outs["native"]).cpu().numpy()
    prior = np.load(RUN / "controls" / (s + ".npz"))["scores"].reshape(-1, 8)
    print(
        s,
        "native abs max",
        abs(scores - prior).max(),
        "decision differences",
        np.sum((scores >= 0.5) != (prior >= 0.5)),
        flush=True,
    )
    assert np.array_equal(scores >= 0.5, prior >= 0.5)
    if s == "OV20_session0":
        np.savez_compressed(
            OUT / "small_continuous.npz",
            activity=torch.cat(outs["small"]).cpu().numpy() >= 0.5,
        )
    # Instrumentation separate from timing. Force a reset only for the shape probe
    # if the short recording never reaches the automatic reset.
    for k in ("context", "acoustic"):
        models[k][0].reset()
    asr.reset()
    native.reset()
    dec = {
        k: cls(xyz, "cuda") if k == "spatial" else cls()
        for k, (_, cls) in models.items()
    }
    tr = {k: m.Transcript() for k in models}
    reset = log[0] if log and log[0] < n else min(n - 1, 200)
    phase_at = {
        0: "initial",
        30: "steady",
        176: "native_full",
        reset - 1: "before_reset",
        reset: "after_reset",
    }
    for i, x in enumerate(m.stream(path, 0, reset + 1, "cuda", len(xyz))):
        t = Recorder(s, phase_at[i], i, rows) if i in phase_at else Trace()
        t("pcm.to_float", x.pcm, x.x)
        feat = m.frontend(x, 0, fe, t)
        scores = {}
        for k, (enc, _) in models.items():
            if k == "context":
                before = [enc.cache.num_cache_frames, enc.cache.num_fifo_frames]
            with observe(
                k + ".module", internal(enc.model) if k != "spatial" else [], t
            ):
                z = enc.step(x if k == "spatial" else feat, t)
            scores[k] = dec[k].step(z, x, t) if k == "spatial" else dec[k].step(z, t)
            t(k + ".id_output", z[0] if k == "spatial" else z[1], scores[k])
        with observe("native", internal(native.model), t):
            vec, prob = native.context(feat)
        t("native.slot_decisions", prob, prob >= 0.5)
        if t.active:
            states.append(
                dict(
                    session=s,
                    channels=len(xyz),
                    chunk=i,
                    phase=phase_at[i],
                    reset_kind="observed" if reset in log else "forced shape test",
                    cache_before=before[0],
                    fifo_before=before[1],
                    context_length=sum(before) + 3,
                    native_cache_after=native.cache.num_cache_frames,
                    native_fifo_after=native.cache.num_fifo_frames,
                    spatial_length=33 * len(xyz) + 1,
                    acoustic_length=min(18, 3 * (i + 1)),
                )
            )
        with observe("asr.module", internal(asr.model), t):
            pieces = asr.step(feat, t)
        for k in models:
            tr[k].update(scores[k], pieces, x.start, t)
        if i + 1 == reset:
            models["context"][0].reset()
            dec["context"].reset_window()
    print(s, "shape probe complete", flush=True)


def main():
    rows, timing, states = [], [], []
    m.require_cuda()
    for s in ["task6_recording1", "OV20_session0"]:
        run(s, rows, timing, states)
        gc.collect()
        torch.cuda.empty_cache()
        save("layers", rows, OUT)
        save("shape_states", states, OUT)
        save("timings_ms", timing, OUT)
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
