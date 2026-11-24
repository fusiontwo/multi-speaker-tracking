"""Measure CPU Q8 frame availability under real-time microphone delivery."""

import argparse
import ctypes as c
import json
from pathlib import Path
import resource
import time

import numpy as np
import soundfile as sf


class Config(c.Structure):
    _fields_ = [
        ("size", c.c_size_t),
        ("model_path", c.c_char_p),
        ("gpu", c.c_int32),
        ("preset", c.c_char_p),
        *[
            (k, c.c_int32)
            for k in ("chunk", "right", "left", "fifo", "cache", "update")
        ],
    ]


def bind(lib, name, result, *args):
    fn = getattr(lib, "nemo_speech_diar_" + name)
    fn.restype, fn.argtypes = result, args
    return fn


class Diarizer:
    def __init__(self, library, weight):
        lib = c.CDLL(str(library.resolve()))
        handle = c.c_void_p
        self.create = bind(lib, "create", c.c_int, c.POINTER(Config), c.POINTER(handle))
        self.destroy = bind(lib, "destroy", None, handle)
        self.open = bind(lib, "stream_open", c.c_int, handle, c.POINTER(handle))
        self.push = bind(
            lib, "stream_push_f32", c.c_int, handle, c.c_void_p, c.c_size_t, c.c_int32
        )
        self.finish = bind(lib, "stream_finish", c.c_int, handle)
        self.close = bind(lib, "stream_close", None, handle)
        self.count = bind(lib, "frame_count", c.c_int64, handle)
        self.period = bind(lib, "seconds_per_frame", c.c_double, handle)
        self.speakers = bind(lib, "num_speakers", c.c_int32, handle)
        self.prob_start = bind(lib, "frame_probs_start", c.c_int64, handle)
        self.probs = bind(lib, "frame_probs", c.c_int, handle, c.c_void_p, c.c_size_t)
        cfg = Config(
            c.sizeof(Config),
            bytes(weight.resolve()),
            -1,
            b"v3-streaming",
            0,
            0,
            -1,
            0,
            0,
            0,
        )
        self.model = handle()
        self.check(self.create(c.byref(cfg), c.byref(self.model)))

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f"Native diarization status {status}")

    def trace(self, wave, rate, packet, capture=False):
        stream = c.c_void_p()
        self.check(self.open(self.model, c.byref(stream)))
        time_per_frame = self.period(self.model)
        trace = []
        activity = []

        def capture_live(first, end):
            if capture and end > first:
                start = self.prob_start(stream)
                if start > first:
                    raise RuntimeError("Published activity compacted before capture")
                probs = np.empty(
                    (end - start, self.speakers(self.model)), dtype=np.float32
                )
                self.check(self.probs(stream, probs.ctypes.data, probs.size))
                activity.append(probs[first - start :] >= 0.5)

        available = 0
        finish_time = 0.0
        try:
            for start in range(0, len(wave), packet):
                block = wave[start : start + packet]
                acquired = (start + len(block)) / rate
                t = time.perf_counter()
                self.check(self.push(stream, block.ctypes.data, len(block), rate))
                cost = time.perf_counter() - t
                finish_time = max(acquired, finish_time) + cost
                frames = self.count(stream)
                if frames > available:
                    trace.append(
                        dict(
                            received=acquired,
                            ready=finish_time,
                            compute=cost,
                            first=available,
                            end=frames,
                            flush=False,
                        )
                    )
                    capture_live(available, frames)
                    available = frames
            t = time.perf_counter()
            self.check(self.finish(stream))
            cost = time.perf_counter() - t
            if self.count(stream) > available:
                capture_live(available, self.count(stream))
                trace.append(
                    dict(
                        received=len(wave) / rate,
                        ready=finish_time + cost,
                        compute=cost,
                        first=available,
                        end=self.count(stream),
                        flush=True,
                    )
                )
        finally:
            self.close(stream)
        result = dict(frame_seconds=time_per_frame, blocks=trace)
        if capture:
            mask = np.concatenate(activity)
            ranges = {}
            for slot, col in enumerate(mask.T):
                edges = np.flatnonzero(np.diff(np.r_[False, col, False])).reshape(-1, 2)
                ranges[str(slot)] = edges.tolist()
            result["active_frame_ranges"] = ranges
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("library", "weight", "roster", "audio", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument(
        "--capture-activity",
        action="store_true",
        help="Save each newly released slot at posterior >=0.5",
    )
    a = p.parse_args()
    ids = sorted({r["session"] for r in json.loads(a.roster.read_text())})
    model = Diarizer(a.library, a.weight)
    rows = {}
    try:
        for sid in ids:
            x, rate = sf.read(
                a.audio / (sid + "_ch0.wav"), frames=16000 * a.seconds, dtype="float32"
            )
            if rate != 16000 or x.shape != (rate * a.seconds,):
                raise ValueError(sid)
            rows[sid] = model.trace(x, rate, 1600, a.capture_activity)
    finally:
        model.destroy(model.model)
    latencies = []
    compute = []
    first = []
    for r in rows.values():
        first.append(r["blocks"][0]["ready"])
        for b in r["blocks"]:
            if b["flush"]:
                continue
            compute.append(b["compute"])
            end_times = (1 + np.arange(b["first"], b["end"])) * r["frame_seconds"]
            latencies.extend(b["ready"] - end_times)

    def quantiles(xs):
        return dict(
            zip(("p50", "p95", "p99"), np.quantile(xs, [0.5, 0.95, 0.99]).tolist())
        )

    a.out.write_text(
        json.dumps(
            dict(
                packet_seconds=0.1,
                seconds_per_meeting=a.seconds,
                first_emission=quantiles(first),
                frame_latency=quantiles(latencies),
                emitting_push_compute=quantiles(compute),
                frames_scored=len(latencies),
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sessions=rows,
            )
        )
    )


if __name__ == "__main__":
    main()
