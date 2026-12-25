"""Meeting-local online IDs. No metadata, reference labels or target speaker count."""

from collections import deque

import torch

from decoder.array_features import ArrayVAD, DelayBank

MAX_IDS = 24


def unit(v):
    return v / torch.linalg.vector_norm(v).clamp_min(1e-8)


class PrototypeDecoder:
    """Track a dominant source. Require persistent novelty before creating another ID."""

    def __init__(self, name, threshold, confirmations, margin):
        self.name, self.threshold, self.confirmations, self.margin = (
            name,
            threshold,
            confirmations,
            margin,
        )
        self.centers = []
        self.current = None
        self.pending = []
        self.silent = 0

    def match(self, v, active, reliable, trace):
        scores = v.new_zeros((24, MAX_IDS))
        if not active.any():
            self.silent += 1
            if self.silent >= 2:
                self.pending.clear()
                self.current = None
            return scores
        self.silent = 0
        v = unit(v)
        if not torch.isfinite(v).all() or torch.linalg.vector_norm(v) < 0.5:
            return scores
        if not self.centers:
            if not reliable:
                return scores
            self.centers.append(v)
        sim = torch.stack(self.centers) @ v
        idx = int(sim.argmax())
        if self.current is not None and sim[self.current] + self.margin >= sim[idx]:
            idx = self.current
        novel = sim.max() < self.threshold and len(self.centers) < MAX_IDS
        if reliable and novel:
            if self.pending and v @ self.pending[-1] < self.threshold:
                self.pending.clear()
            self.pending.append(v)
            if len(self.pending) >= self.confirmations:
                idx = len(self.centers)
                self.centers.append(unit(torch.stack(self.pending).mean(0)))
                self.pending.clear()
        elif not novel:
            self.pending.clear()
            if reliable and sim[idx] >= self.threshold:
                self.centers[idx] = unit(0.94 * self.centers[idx] + 0.06 * v)
        if not reliable and self.current is not None:
            idx = self.current
        self.current = idx
        scores[:, idx] = active
        trace(self.name + ".cosine", v, sim)
        trace(self.name + ".id_mask", v, scores)
        return scores


class SpatialDecoder(PrototypeDecoder):
    def __init__(self, xyz, device, directions=None):
        super().__init__("spatial", 0.85, 4, 0.022)
        self.bank = DelayBank(xyz, device, directions)
        self.vad = ArrayVAD(self.bank.index.shape[1], device)
        self.recent = deque(maxlen=4)
        self.hold = torch.zeros((), device=device, dtype=torch.int32)

    def step(self, embedding, chunk, trace):
        beams = self.bank(chunk)
        trace("spatial.vad_beams", chunk.x, beams)
        p = self.vad.step(beams, trace)
        return self.combine(embedding[0], p, trace)

    def combine(self, emb, p, trace):
        # Same hysteresis on device: a reset is allowed while the previous
        # countdown is positive, then decrement once per 10 ms frame.
        bits = []
        for prob in p.unbind():
            refresh = (prob >= 0.30) | ((self.hold > 0) & (prob >= 0.15))
            self.hold = torch.where(refresh, 12, self.hold)
            bits.append(self.hold > 0)
            self.hold = (self.hold - 1).clamp_min(0)
        active = torch.stack(bits)
        trace("spatial.speech_mask", p, active)
        if self.silent >= 2:
            self.recent.clear()
        if (p >= 0.15).sum() >= 3 or not self.recent:
            self.recent.append(unit(emb))
        # Keep the historical smoother for the end-to-end ablation only.
        v = unit(torch.stack(tuple(self.recent)).mean(0))
        trace("spatial.phase_only", emb, v)
        return self.match(
            v, active, (p >= 0.25).sum() >= 6 and len(self.recent) >= 2, trace
        )


class AcousticDecoder(PrototypeDecoder):
    def __init__(self):
        super().__init__("acoustic", 0.976, 4, 0.002)

    def step(self, encoded, trace):
        tokens, probs = encoded
        active = probs.amax(dim=1) >= 0.5
        clean = active.sum() >= 10 and ((probs >= 0.5).sum(1) > 1).sum() <= 2
        return self.match(tokens.mean(0), active, clean and len(tokens) >= 9, trace)


class ContextDecoder:
    """Match eight local activity slots to a meeting-level registry.

    Keep local IDs fixed during a cache window. After reset use cosine
    matching to reuse existing IDs or admit new ones, without reference data.
    """

    def __init__(self, link_windows=True, threshold=0.72):
        self.link_windows = link_windows
        self.threshold = threshold
        self.centers = []
        self.reset_window()

    def reset_window(self):
        self.local = {}
        self.age = 0

    def should_reset(self, scores):
        if not self.link_windows:
            return False
        # Avoid cutting speech if possible. Only reset after this chunk.
        quiet = not (scores[-8:] >= 0.5).any()
        return (quiet and (self.age >= 250 or len(self.local) >= 7)) or self.age >= 500

    def step(self, encoded, trace):
        tokens, probs = encoded
        if probs.shape != (24, 8) or tokens.shape != (3, 512):
            raise ValueError("Unexpected diarization model shape")
        active = probs >= 0.5
        trace("context.active_slots", probs, active)
        scores = probs.new_zeros((24, MAX_IDS))
        if not self.link_windows:
            scores[:, :8] = probs
            return scores
        self.age += 1
        # At most eight active local slots, with distinct global IDs.
        order = probs.amax(0).argsort(descending=True, stable=True)
        # Only slot numbers drive the Python cache registry; embeddings stay on device.
        for slot in order[active.any(0)[order]].tolist():
            weights = (probs[:, slot] * active[:, slot]).reshape(3, 8).sum(axis=1)
            vector = unit(weights @ tokens)
            if slot not in self.local:
                free = [
                    i for i in range(len(self.centers)) if i not in self.local.values()
                ]
                best = None
                if free:
                    similarities = torch.stack([self.centers[i] for i in free]) @ vector
                    best = free[int(similarities.argmax())]
                if best is None or (
                    len(self.centers) < MAX_IDS
                    and self.centers[best] @ vector < self.threshold
                ):
                    best = len(self.centers)
                    self.centers.append(vector)
                self.local[slot] = best
            idx = self.local[slot]
            scores[:, idx] = probs[:, slot]
            # Refine a center only on unambiguous speech.
            if active[:, slot].sum() >= 8 and active.any(axis=0).sum() == 1:
                self.centers[idx] = unit(0.95 * self.centers[idx] + 0.05 * vector)
        trace("context.global_slots", probs, scores)
        return scores


class Transcript:
    """Attach each new word once. Keep emission time separate from onset time."""

    def __init__(self):
        self.words = []
        self.history = None

    def update(self, scores, pieces, start, trace):
        # A causal 240 ms trailing vote at the first wordpiece emission.
        if self.history is None:
            self.history = scores[:0]
        joined = torch.cat([self.history, scores])
        offset = len(self.history)
        self.history = joined[-64:]
        labels = []
        for step, piece in pieces:
            frame = min(24, 1 + step * 8)
            end = max(1, offset + frame - 40)  # fixed 400 ms emission lag estimate
            window = joined[max(0, end - 24) : end]
            votes = (window * (window >= 0.5)).sum(axis=0)
            trace("word.speaker_vote", window, votes)
            if piece.startswith("▁") or not self.words:
                label = f"S{int(votes.argmax()) + 1}" if votes.max() > 0 else "UNK"
                self.words.append([start + frame / 100, label, piece.lstrip("▁")])
            else:
                self.words[-1][2] += piece
            label = self.words[-1][1]
            if not labels or labels[-1] != label:
                labels.append(label)
        return labels
