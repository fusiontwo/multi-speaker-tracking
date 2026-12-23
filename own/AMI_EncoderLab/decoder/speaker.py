"""Research adapters. Anonymous meeting-local IDs. Never read reference labels."""

import numpy as np


def unit(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


class PrototypeDecoder:
    """Online cosine clustering of one dominant source per chunk, up to 8 IDs."""

    def __init__(self, name, threshold):
        self.name, self.threshold = name, threshold
        self.centers = []

    def match(self, vector, active, trace):
        scores = np.zeros((24, 8), dtype=np.float32)
        if active.any():
            v = unit(vector)
            sim = np.array([v @ c for c in self.centers])
            if not self.centers or (
                sim.max() < self.threshold and len(self.centers) < 8
            ):
                idx = len(self.centers)
                self.centers.append(v)
            else:
                idx = int(sim.argmax())
                self.centers[idx] = unit(0.9 * self.centers[idx] + 0.1 * v)
            trace(self.name + ".cosine", v, sim)
            scores[active, idx] = 1
        trace(self.name + ".id_mask", vector, scores)
        return scores


class SpatialDecoder(PrototypeDecoder):
    def __init__(self):
        super().__init__("spatial", 0.72)

    def step(self, embedding, chunk, trace):
        # A simple causal energy gate, independent of the two mono branches.
        power = (chunk.x.reshape(8, 24, 160) ** 2).mean(axis=(0, 2))
        active = power > 10 ** (-55 / 10)
        trace("spatial.energy_gate", power, active)
        return self.match(embedding[0], active, trace)


class AcousticDecoder(PrototypeDecoder):
    def __init__(self):
        super().__init__("acoustic", 0.55)

    def step(self, encoded, trace):
        tokens, probs = encoded
        # Fresh local slots reset each time. Only use the head for speech detection.
        return self.match(tokens.mean(axis=0), probs.max(axis=1) >= 0.5, trace)


class ContextDecoder:
    def step(self, encoded, trace):
        _, probs = encoded
        # The official cached head already assigns persistent speaker slots.
        trace("context.active_slots", probs, probs >= 0.5)
        return probs


class Transcript:
    """Attach each new word once. Keep emission time separate from onset time."""

    def __init__(self):
        self.words = []
        self.history = np.empty((0, 8), dtype=np.float32)

    def update(self, scores, pieces, start, trace):
        # A causal 240 ms trailing vote at the first wordpiece emission.
        joined = np.concatenate([self.history, scores])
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
