"""Lossless VAD sufficient statistics for the author's spatial predecessor.

Inference still consumes the original float64 posteriors and the unchanged
prepare_window/detect/vad_to_points functions. Only intermediate storage changes.
The two stored Boolean decisions per frame exactly determine this VAD, allowing
its final activity to be replayed without retaining terabytes of TF posteriors.
Nine-speaker inputs explicitly extend the author's eight allocated state slots;
they are reported as a capacity adaptation, never an unchanged author run.
"""
import hashlib
import numpy as np
from .author_vad import VadState, prepare_window, detect, vad_to_points


def array_digest(array):
    array = np.ascontiguousarray(array)
    return hashlib.sha256(memoryview(array).cast('B')).hexdigest()


def decisions(mask):
    """[speaker,time,frequency] -> [speaker,time,(full,low)] exact comparisons."""
    mask = np.asarray(mask)
    if mask.ndim != 3 or mask.shape[-1] < 175 or not np.isfinite(mask).all():
        raise ValueError('Finite masks with at least 175 frequency bins required')
    return np.stack(((mask[..., :175] > .2).sum(-1) > .2 * 174,
                     (mask[..., :63] > .2).sum(-1) > .2 * 62), axis=-1)


def replay_decisions(flags, state=None, reverse=False):
    """Replay unchanged author detect using equivalent decision representatives.

    These four constant representatives encode Boolean VAD inputs only; they are
    not saved/reported as estimated posteriors or supplied to any acoustic model.
    """
    flags = np.asarray(flags)
    if flags.ndim != 2 or flags.shape[-1] != 2 or flags.dtype != bool:
        raise ValueError('Boolean [time,2] decisions required')
    representatives = np.zeros((175, len(flags)))
    representatives[:13, flags[:, 1]] = .3   # low: 13 > .2*(63-1)
    representatives[63:98, flags[:, 0]] = .3  # full: 35 > .2*(175-1)
    return detect(representatives, state=state, reverse=reverse)


class StreamingAuthorVad:
    def __init__(self, speakers, window_count):
        if not speakers or len(set(speakers)) != len(speakers) or window_count < 1:
            raise ValueError('Distinct speaker IDs and nonempty window sequence required')
        self.speakers = list(speakers)
        self.window_count = window_count
        self.forward = [VadState() for _ in speakers]
        self.backward = [VadState() for _ in speakers]
        self.tail = None
        self.parts = []
        self.audit = []

    def add(self, masks):
        index = len(self.parts)
        if index >= self.window_count or masks.shape[0] != len(self.speakers) + 1:
            raise ValueError('Unexpected window index or speaker/noise ordering')
        current, self.tail, zeroed = prepare_window(masks, index, self.window_count, self.tail)
        flags = decisions(current[:-1])
        part = []
        for k in range(len(self.speakers)):
            left, _ = detect(current[k].T, self.forward[k])
            right, _ = detect(current[k].T, self.backward[k], reverse=True)
            part.append(left | right)
        self.parts.append(np.asarray(part))
        audit = dict(window=index, frames=current.shape[1], zeroed_preceding_frames=zeroed,
                     prepared_mask_sha256=array_digest(current), decisions_sha256=array_digest(flags))
        self.audit.append(audit)
        return flags, audit

    def finish(self):
        if len(self.parts) != self.window_count:
            raise ValueError('Incomplete stream')
        activity = np.concatenate(self.parts, axis=1)
        segments = [dict(speaker=speaker, start=float(a), end=float(b))
                    for k, speaker in enumerate(self.speakers)
                    for a, b in vad_to_points(activity[k])]
        return activity, segments, self.audit


def replay_windows(flag_windows):
    if not flag_windows:
        raise ValueError('No windows')
    speakers = flag_windows[0].shape[0]
    forward = [VadState() for _ in range(speakers)]
    backward = [VadState() for _ in range(speakers)]
    parts = []
    for flags in flag_windows:
        if flags.shape[0] != speakers:
            raise ValueError('Speaker order/size changed')
        parts.append(np.array([replay_decisions(flags[k], forward[k])[0] |
                               replay_decisions(flags[k], backward[k], reverse=True)[0]
                               for k in range(speakers)]))
    return np.concatenate(parts, axis=1)
