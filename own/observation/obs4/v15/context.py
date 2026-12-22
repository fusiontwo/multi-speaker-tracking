"""Online identity bank and bounded, past-only lexical priors."""

import hashlib
import re
from collections import Counter, deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Transcript:
    end: int
    ready_ns: int
    track: int
    text: str
    confidence: float


def embed(text):
    out = np.zeros(128, "f")
    for word in re.findall(r"\w+", text.lower()):
        out[hashlib.blake2b(word.encode(), digest_size=1).digest()[0] % 128] += 1
    return out / (np.linalg.norm(out) + 1e-8)


class Context:
    def __init__(self, mode, limit=0.12):
        self.mode = mode
        self.events = deque(maxlen=32)
        self.limit = limit

    def add(self, t):
        if t.text.strip() and t.track > 0 and 0 < t.confidence <= 1:
            self.events.append(t)

    def priors(self, start, now, ids):
        turns = sorted(
            (e for e in self.events if e.end <= start and e.ready_ns <= now),
            key=lambda t: t.end,
        )
        if not turns or self.mode == "none":
            return {}
        last = turns[-1]
        texts = [e.text for e in turns]
        if self.mode == "shuffle":
            texts = texts[1:] + texts[:1]
        question = bool(
            re.search(
                r"\?|\b(who|what|why|how|can|could|would|when|where)\b|나요|까요",
                texts[-1].lower(),
            )
        )
        # An acknowledgement following a question is weak evidence of a response.
        replies = Counter()
        if self.mode != "turn":
            for j in range(1, len(turns)):
                if (
                    turns[j].track != turns[j - 1].track
                    and "?" in texts[j - 1]
                    and re.search(
                        r"^(yes|no|sure|okay|right|well|네|아니)",
                        texts[j].strip().lower(),
                    )
                ):
                    replies[turns[j - 1].track, turns[j].track] += turns[j].confidence
        pairs = Counter(
            (a.track, b.track) for a, b in zip(turns, turns[1:]) if a.track != b.track
        )
        age = (start - last.end) / 16000
        out = {}
        for i in ids:
            prob = (1 + pairs[last.track, i]) / (
                max(len(ids), 1)
                + sum(n for (a, b), n in pairs.items() if a == last.track)
            )
            if self.mode == "turn":
                v = prob
            else:
                matches = [
                    float(embed(t) @ embed(texts[-1]))
                    for e, t in zip(turns[:-1], texts[:-1])
                    if e.track == i
                ]
                response = (1 + replies[last.track, i]) / (
                    max(len(ids), 1)
                    + sum(n for (a, b), n in replies.items() if a == last.track)
                )
                v = (
                    0.35 * prob
                    + 0.35 * max(matches, default=0)
                    + 0.3 * question * response
                )
            out[i] = float(
                self.limit
                * np.exp(-age / 5)
                * last.confidence
                * v
                * (1 if i != last.track else -0.5)
            )
        return out


def voice(x):
    """Level-invariant spectral envelope for short chunks, no learned weights."""
    x = np.pad(x, (0, max(0, 320 - len(x))))
    q = np.lib.stride_tricks.sliding_window_view(x, 320)[::160]
    a = abs(np.fft.rfft(q * np.hanning(320)))[:, 1:].reshape(len(q), 32, 5)
    a = np.log(a.mean((0, 2)) + 1e-6)
    a -= a.mean()
    return a / (np.linalg.norm(a) + 1e-8)


@dataclass
class Track:
    key: int
    angle: float
    embedding: np.ndarray
    end: int
    quality: float
    h: object = None
    temporary: bool = True


@dataclass(frozen=True)
class Candidate:
    key: int | None
    angle: float
    confidence: float
    uncertainty: float
    last: int | None


class Bank:
    def __init__(self, cap, threshold):
        self.cap = cap
        self.threshold = threshold
        self.tracks = {}
        self.slots = {}
        self.next = 1

    def rank(self, emb, angle, priors, exclude=()):
        rows = [Candidate(None, angle, self.threshold, 1.0, None)]
        for k, t in self.tracks.items():
            if k in exclude:
                continue
            sim = float(t.embedding @ emb)
            spatial = np.cos(np.deg2rad(angle - t.angle))
            conf = float(
                np.clip(
                    0.55 * sim + 0.32 * spatial + 0.13 * t.quality + priors.get(k, 0),
                    0,
                    1,
                )
            )
            rows.append(Candidate(k, angle, conf, 1 - conf, t.end))
        return sorted(rows, key=lambda a: -a.confidence)

    def commit(self, k, angle, emb, end, quality, h=None, slot=None):
        if k is None:
            k = self.next
            self.next += 1
        old = self.tracks.get(k)
        if old and h is None and not old.temporary:
            old.end = end
        else:
            self.tracks[k] = Track(k, angle, emb, end, quality, h, h is None)
        if slot is not None:
            self.slots = {s: v for s, v in self.slots.items() if v != k}
            self.slots[slot] = k
        if len(self.tracks) > self.cap:
            drop = min(self.tracks, key=lambda j: self.tracks[j].end)
            del self.tracks[drop]
            self.slots = {s: v for s, v in self.slots.items() if v != drop}
        return k
