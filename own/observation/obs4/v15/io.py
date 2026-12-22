"""Audio inputs and append-only output. References are handled separately by scoring."""

import json
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np


def n01(folder, qc, held=(12, 15), ref=0):
    folder = Path(folder)
    meta = json.loads((folder / "qc.json").read_text())
    episode = json.loads((folder / "episode.json").read_text())
    if meta["verdict"] != "pass":
        raise ValueError("failed capture QC")
    qc.update(program=episode["program_sha256"], frames=meta["capture_frames"])
    paths = [
        folder / "unzipped_16channel" / f"{folder.name}-mic-{j:02d}.wav"
        for j in range(1, 17)
    ]
    yield from channel_blocks(paths, qc, held, ref)


def channel_blocks(paths, qc, held, ref=0):
    """Read separate mono files without truncating the stream to the shortest file."""
    import soundfile as sf

    channels = len(paths)
    if (
        ref in held
        or ref not in range(channels)
        or type(qc["frames"]) is not int
        or qc["frames"] <= 0
    ):
        raise ValueError("invalid capture reference or duration")
    qc.update(
        clipped=[0] * channels,
        zero=[0] * channels,
        missing=[0] * channels,
        unavailable={},
    )
    with ExitStack() as stack:
        reference = stack.enter_context(sf.SoundFile(paths[ref]))
        if reference.samplerate != 16000 or reference.channels != 1:
            raise ValueError("invalid mono reference")
        files = []
        for i, path in enumerate(paths):
            f = None
            if i == ref:
                f = reference
            elif not path.is_file():
                qc["unavailable"][i] = "missing file"
            else:
                try:
                    f = stack.enter_context(sf.SoundFile(path))
                    if (
                        f.subtype != reference.subtype
                        or f.samplerate != 16000
                        or f.channels != 1
                    ):
                        if i not in held:
                            raise ValueError("inconsistent mono streams")
                        qc["unavailable"][i] = "inconsistent held format"
                        f = None
                except (OSError, RuntimeError):
                    if i not in held:
                        raise
                    qc["unavailable"][i] = "unreadable held stream"
                    f = None
            files.append(f)
        qc["format"] = reference.subtype
        qc["lengths"] = [len(f) if f is not None else 0 for f in files]
        qc["synchronized_length"] = all(n == qc["frames"] for n in qc["lengths"])
        peak = np.zeros(channels)
        for start in range(0, qc["frames"], 160):
            n = min(160, qc["frames"] - start)
            x = np.full((n, channels), np.nan, "f")
            for i, f in enumerate(files):
                if f is None:
                    continue
                try:
                    chunk = f.read(n, dtype="float32")
                except (OSError, RuntimeError):
                    if i not in held:
                        raise
                    qc["unavailable"][i] = "held read failure"
                    files[i] = None
                    continue
                x[: len(chunk), i] = chunk
            finite = np.isfinite(x)
            qc["missing"] = (qc["missing"] + (~finite).sum(0)).tolist()
            qc["clipped"] = (
                qc["clipped"] + (finite & (abs(x) >= 0.99999)).sum(0)
            ).tolist()
            qc["zero"] = (qc["zero"] + (x == 0).sum(0)).tolist()
            peak = np.maximum(peak, np.where(finite, abs(x), 0).max(0))
            yield start, x
        qc["peak"] = peak.tolist()


def arrivals(source, paced):
    origin = None
    for start, x in source:
        if origin is None:
            origin = time.monotonic_ns()
        t = origin + start * 62500
        if paced:
            due = t + len(x) * 62500
            if due > time.monotonic_ns():
                time.sleep(max(0, (due - time.monotonic_ns()) / 1e9))
        yield x, start, t


class Writer:
    def __init__(self, path):
        self.path = path
        path.mkdir(parents=True)
        self.pos = 0
        self.source_id = None
        self.tracks = set()
        self.trace = (path / "packets.jsonl").open("x")
        self.post = (path / "posterior.f32").open("xb")
        self.rttm = (path / "tracks.rttm").open("x")
        self.raw = (path / "slots.rttm").open("x")

    @staticmethod
    def _segments(f, p, key, prob, threshold):
        active = np.asarray(prob) >= threshold
        edges = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
        for i, j in edges:
            start = p.start + i * 160
            length = min(p.start + j * 160, p.end) - start
            f.write(
                f"SPEAKER {p.source_id} 1 {start / 16000:.7f} {length / 16000:.7f} <NA> <NA> {key} <NA> <NA>\n"
            )

    def commit(self, p):
        import soundfile as sf

        if p.start != self.pos or p.end <= p.start:
            raise ValueError("duplicate/out of order commit")
        if not p.source_id or (
            self.source_id is not None and p.source_id != self.source_id
        ):
            raise ValueError("cannot splice sessions")
        frames = (p.end - p.start + 159) // 160
        if set(p.audio) != set(p.activity) or set(p.audio) != set(p.trace["tracks"]):
            raise ValueError("track set mismatch")
        if (
            p.posterior.shape != (frames, 8)
            or not np.isfinite(p.posterior).all()
            or np.any((p.posterior < 0) | (p.posterior > 1))
        ):
            raise ValueError("bad posterior")
        for k, x in p.audio.items():
            activity = p.activity[k]
            if (
                type(k) is not int
                or k < 1
                or x.shape != (p.end - p.start,)
                or not np.isfinite(x).all()
            ):
                raise ValueError("bad waveform")
            if (
                activity.shape != (frames,)
                or not np.isfinite(activity).all()
                or np.any((activity < 0) | (activity > 1))
            ):
                raise ValueError("bad activity")
        self.source_id = p.source_id
        for k, x in p.audio.items():
            file = self.path / f"{k}.wav"
            if k not in self.tracks:
                sf.write(file, np.empty(0, "f"), 16000, subtype="FLOAT")
                self.tracks.add(k)
            with sf.SoundFile(file, "r+") as f:
                f.seek(p.start)
                f.write(x)
            threshold = (
                p.trace["miss_threshold"]
                if k == p.trace.get("accepted")
                else p.trace["threshold"]
            )
            self._segments(self.rttm, p, k, p.activity[k], threshold)
        for i, prob in enumerate(p.posterior.T):
            self._segments(self.raw, p, i, prob, p.trace["threshold"])
        p.posterior.astype("<f4").tofile(self.post)
        self.pos = p.end
        meta = dict(
            p.trace,
            source_id=p.source_id,
            start=p.start,
            end=p.end,
            cutoff=p.max_source_sample_exclusive,
            ready_ns=p.ready_ns,
            used=p.used_channels,
            activity={k: v.tolist() for k, v in p.activity.items()},
            commit_ns=time.monotonic_ns(),
        )
        meta["deadline_miss"] = (
            meta["clock"] == "paced" and meta["commit_ns"] > meta["deadline_ns"]
        )
        self.trace.write(json.dumps(meta, allow_nan=False) + "\n")

    def close(self):
        import soundfile as sf

        for k in self.tracks:
            with sf.SoundFile(self.path / f"{k}.wav", "r+") as f:
                if len(f) < self.pos:
                    f.seek(self.pos - 1)
                    f.write(np.zeros(1, "f"))
        self.trace.close()
        self.post.close()
        self.rttm.close()
        self.raw.close()
