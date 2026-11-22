"""Sample-preserving MCA Eq.14 renderer and explicit pseudo-label selection.

The paper does not publish segment length/confidence rules or a simulation
configuration. This module requires those choices in its experiment protocol;
its single-speaker candidates are predictions, never clean acoustic references.
"""
from collections import Counter
import hashlib
import importlib.util
from pathlib import Path
import random

import numpy as np
import soundfile as sf


SCHEDULER = Path('vendor/jsalt_original/tools/gen_mixspec_mtg.py')


def array_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype='<f4').tobytes()).hexdigest()


def candidates(boundaries, activity, speakers):
    """Maximal sample-aligned runs with exactly one predicted active speaker.

    No hole filling, duration filtering, channel selection or GT filtering.
    Eqs.10--13 remain unchanged; exclusivity is a disclosed downstream rule.
    """
    edges = np.asarray(boundaries)
    labels = np.asarray(activity)
    if (edges.ndim != 1 or edges.dtype.kind not in 'iu' or
            labels.dtype != bool or labels.shape != (len(speakers), len(edges)-1) or
            not np.all(np.diff(edges) > 0) or edges[0] < 0 or
            len(speakers) != len(set(speakers))):
        raise ValueError('Expected ordered sample boundaries and unique Boolean speaker activities')
    exclusive = labels & (labels.sum(0) == 1)
    result = []
    for identity, row in zip(speakers, exclusive):
        changes = np.diff(np.r_[False, row, False].astype(np.int8))
        for first, last in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            result.append(dict(segment_id=len(result), speaker_id=str(identity),
                               start_sample=int(edges[first]), end_sample=int(edges[last])))
    return result


def sample_pool(rows, speakers, count, rng):
    if count < 1:
        raise ValueError('Positive segment count required')
    selected, missing = [], []
    for speaker in speakers:
        options = [r for r in rows if r['speaker_id'] == str(speaker)]
        # Do not duplicate a segment to conceal insufficient available evidence.
        if len(options) < count:
            missing.append(dict(speaker_id=str(speaker), available=len(options), requested=count))
        selected.extend(rng.sample(options, min(count, len(options))))
    return selected, missing


def load_scheduler():
    spec = importlib.util.spec_from_file_location('original_jsalt_timing', SCHEDULER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.give_timing


def schedule(pool, rate, seed, overlap, silence_probability, silence_duration, give_timing):
    if rate <= 0 or len(pool) < 2 or not 0 <= overlap < 1:
        raise ValueError('Invalid timing inputs')
    # Preserve process RNG state; original scheduler uses both global generators.
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        order = list(pool)
        random.shuffle(order)
        source = [dict(r, length_in_seconds=(r['end_sample']-r['start_sample'])/rate) for r in order]
        timed, attr = give_timing(source, overlap_time_ratio=overlap,
            sil_prob=silence_probability, sil_dur=silence_duration, allow_3fold_overlap=False)
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
    events = [dict(segment_id=r['segment_id'], speaker_id=r['speaker_id'],
                   offset_sample=int(rate*r['offset'])) for r in timed]
    lengths = {r['segment_id']:r['end_sample']-r['start_sample'] for r in pool}
    end = max(r['offset_sample']+lengths[r['segment_id']] for r in events)
    if any(r['offset_sample'] < 0 for r in events) or end <= 0:
        raise ValueError('Original scheduler generated invalid offsets')
    return dict(events=events, length_samples=end, scheduler_attributes=attr,
                offset_conversion='int(sample_rate * original_float_offset), same on every channel')


def read_pool(path, pool, expected_rate, expected_channels):
    bank = {}
    with sf.SoundFile(path) as source:
        if source.samplerate != expected_rate or source.channels != expected_channels:
            raise ValueError('Original recording input contract changed')
        for row in pool:
            first, last = row['start_sample'], row['end_sample']
            if not 0 <= first < last <= len(source):
                raise ValueError('Segment outside original waveform')
            source.seek(first)
            bank[row['segment_id']] = source.read(last-first, dtype='float32', always_2d=True)
    return bank


def render(recipe, bank, start=0, end=None):
    """Render any exact interval; iteration/addition order matches full waveform.

    Input/output layout is sample,channel. Float32 output deliberately permits
    peaks >1; there is no clipping, gain normalization, quantization or resampling.
    """
    end = recipe['length_samples'] if end is None else end
    if not bank or not 0 <= start < end <= recipe['length_samples']:
        raise ValueError('Invalid rendering interval')
    channels = next(iter(bank.values())).shape[1]
    out = np.zeros((end-start, channels), np.float32)
    for event in recipe['events']:
        x = bank[event['segment_id']]
        if x.ndim != 2 or x.shape[1] != channels or x.dtype != np.float32:
            raise ValueError('Inconsistent source channels/dtype')
        offset = event['offset_sample']
        left, right = max(start, offset), min(end, offset+len(x))
        if left < right:
            out[left-start:right-start] += x[left-offset:right-offset]
    return out


def label_statistics(recipe, bank):
    """Exact integer event sweep, counting unique predicted speakers, not events."""
    changes = []
    for e in recipe['events']:
        changes.extend([(e['offset_sample'], e['speaker_id'], 1),
                        (e['offset_sample']+len(bank[e['segment_id']]), e['speaker_id'], -1)])
    active = Counter();last = 0;hist = Counter()
    for at, identity, change in sorted(changes):
        hist[sum(n > 0 for n in active.values())] += at-last
        active[identity] += change
        if active[identity] < 0:
            raise ValueError('Invalid event ordering')
        last = at
    hist[0] += recipe['length_samples']-last
    assert sum(hist.values()) == recipe['length_samples']
    return {str(k):int(v) for k,v in sorted(hist.items())}
