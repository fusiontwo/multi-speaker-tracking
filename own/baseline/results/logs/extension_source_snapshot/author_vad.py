"""Literal port of the cited author's MATLAB mask-to-RTTM postprocessor.

This is the CHiME-8 predecessor profile, not MCA Eq.10's frequency mean.
Its unusual indices, fixed-bin selection, final-window rule and 45.008 s
concatenation step are deliberately preserved and reported, not corrected.
"""
from dataclasses import dataclass, field
from pathlib import Path
import argparse
import json
import time
import numpy as np
from evaluation.io import digest


@dataclass
class VadState:
    buffer: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=bool))
    flag: bool = False
    pre_flag: bool = False
    first: bool = False
    hold_count: int = 0
    silent_count: int = 0

    def step(self, gain):
        # MATLAB round(2500/(16000/400)) = 63, not Python round(62.5).
        full = np.count_nonzero(gain[:175] > .2) > .2 * (175 - 1)
        low = np.count_nonzero(gain[:63] > .2) > .2 * (63 - 1)
        self.buffer[:-1] = self.buffer[1:]
        if not self.flag:
            if not self.pre_flag:
                self.hold_count = self.hold_count + 1 if full or low else 0
                if self.hold_count >= 6:
                    self.pre_flag = True
                    self.hold_count = 0
            if self.pre_flag:
                self.silent_count += int(full)
                self.hold_count += 1
                # Original hold_num=0 makes both comparisons always true.
                self.flag = True
                self.first = True
                self.hold_count = self.silent_count = 0
                self.pre_flag = False
            if not self.flag:
                self.buffer[-1] = False
        # This must be a separate if, NOT else: onset is processed immediately.
        if self.flag:
            if self.first:
                self.buffer[:] = True
                self.first = False
            else:
                self.silent_count = self.silent_count + 1 if not low and not full else 0
                if self.silent_count >= 20:
                    self.flag = False
                    self.buffer[-1] = False
                    self.silent_count = 0
                if self.flag:
                    self.buffer[-1] = True
        return self.buffer[0]


def detect(mask, state=None, reverse=False):
    """mask [frequency,time]; state persists across successive windows."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.shape[0] < 175 or not np.isfinite(mask).all():
        raise ValueError('Finite [frequency,time] mask with >=175 bins required')
    state = state if state is not None else VadState()
    sequence = mask[:, ::-1] if reverse else mask
    vad = np.zeros(mask.shape[1], dtype=bool)
    for i in range(len(vad)):
        vad[i] = state.step(sequence[:, i])
        if i > 0:
            if not vad[i] and vad[i-1]:
                vad[max(i-20, 0):i+1] = False
            if vad[i] and not vad[i-1]:
                vad[max(i-6, 0):i+1] = True
    return (vad[::-1].copy() if reverse else vad), state


def vad_to_points(vad, expand=.02, combine=.1):
    """Literal vad2point.m indices, including its frame-count upper bound.

    Reject a known empty-output indexing bug instead of silently fixing it.
    Source excludes <100ms segments before expansion; merge references the
    previous *raw* segment, even if it was excluded.
    """
    vad = np.asarray(vad, dtype=bool)
    if vad.ndim != 1 or not len(vad):
        raise ValueError('Nonempty VAD vector required')
    points = []
    for i in range(len(vad)-1):
        if i == 0 and vad[i]:
            points.append((i+1)*.016)
        else:
            if vad[i] != vad[i+1]:
                points.append((i+1)*.016)
    if vad[-1]:
        points.append(len(vad)*.016)
    result = []
    for i in range(len(points)//2):
        start, end = points[2*i:2*i+2]
        if end-start < .1:
            continue
        if i == 0:
            result += [max(start-expand, 0), min(end+expand, len(vad))]
        elif start-expand-(points[2*i-1]+expand) < combine:
            if not result:
                raise ValueError('Author vad2point.m empty-output indexing bug; no silent repair')
            result[-1] = min(end+expand, len(vad))
        else:
            result += [max(start-expand, 0), min(end+expand, len(vad))]
    return np.asarray(result).reshape(-1, 2)


def prepare_window(mask, index, count, previous_tail):
    """Exactly the three branches of mask2rttm_egs.m (zero-based index)."""
    mask = np.asarray(mask).copy()
    if mask.ndim != 3 or mask.shape[2] < 200 or not np.isfinite(mask).all():
        raise ValueError('Finite [speaker+noise,time,frequency] masks required')
    zero = np.flatnonzero(np.diff(mask[0, :, 0]) == 0)
    mask[:, zero, :] = 0
    stride = 2813
    if index == 0:
        if mask.shape[1] < stride:
            raise ValueError('Author first-window slice needs at least2813frames')
        current, tail = mask[:, :stride], mask[:, stride:-2]
    elif index == count-1:
        current, tail = mask, None  # No overlap averaging in the final branch.
    else:
        if previous_tail is None or previous_tail.shape != mask[:, :stride].shape:
            raise ValueError('Author overlap arrays do not have identical shapes')
        current, tail = (previous_tail + mask[:, :stride]) / 2, mask[:, stride:-2]
    return current[:, :, :200], tail, len(zero)


def stitch(windows, speakers):
    if not windows or not 1 <= len(speakers) <= 8:
        raise ValueError('Author profile supports1–8speaker slots and nonempty windows')
    forward = [VadState() for _ in speakers]
    backward = [VadState() for _ in speakers]
    parts, audit, tail = [], [], None
    for i, mask in enumerate(windows):
        if mask.shape[0] != len(speakers)+1:
            raise ValueError('Global speaker order plus final garbage class required')
        current, tail, zeros = prepare_window(mask, i, len(windows), tail)
        part = []
        for k in range(len(speakers)):
            left, _ = detect(current[k].T, forward[k])
            right, _ = detect(current[k].T, backward[k], reverse=True)
            part.append(left | right)
        parts.append(np.asarray(part))
        audit.append(dict(window=i,frames=current.shape[1],zeroed_preceding_frames=zeros))
    vad = np.concatenate(parts, axis=1)
    segments = [dict(speaker=speaker, start=float(a), end=float(b))
                for k, speaker in enumerate(speakers) for a,b in vad_to_points(vad[k])]
    return vad, segments, audit


class MaskFiles:
    def __init__(self, windows):
        self.windows = windows

    def __len__(self):
        return len(self.windows)

    def __iter__(self):
        for w in self.windows:
            if digest(w['path']) != w['sha256']:
                raise ValueError('Window artifact hash mismatch')
            with np.load(w['path']) as data:
                yield data['masks']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    source = Path(a.input)/'run.json'
    run = json.loads(source.read_text())
    windows = run['windows']
    for i, w in enumerate(windows):
        if abs(w['start']-(windows[0]['start']+45*i)) > 1e-9:
            raise ValueError('Expected90s/45s window ordering')
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    vad, segments, audit = stitch(MaskFiles(windows), run['speakers'])
    offset = windows[0]['start']
    for s in segments:
        s['start'] += offset
        s['end'] += offset
    np.savez_compressed(out/'activity.npz', activity=vad)
    lines=[]
    rounded=[]
    for s in segments:
        onset=float(f"{s['start']:.2f}");duration=float(f"{s['end']-s['start']:.2f}")
        lines.append(f"SPEAKER {run['session']} 1 {onset:.2f} {duration:.2f} <NA> <NA> {s['speaker']} <NA> <NA>")
        rounded.append(dict(speaker=s['speaker'],start=onset,end=onset+duration))
    (out/'prediction.rttm').write_text('\n'.join(lines)+'\n')
    source_dir=Path('vendor/cacgmm_refinement/local/matlab')
    result=dict(status='completed_author_predecessor_postprocessor_only',
        dataset=run['dataset'],session=run['session'],recording=run['recording'],conditioning=run['conditioning'],
        source_run_sha256=digest(source),profile='literal_author_matlab',input_windows=len(windows),
        speaker_order=run['speakers'],activity_frames=vad.shape[1],output_seconds=vad.shape[1]*.016,
        input_audio_end=windows[-1]['end'],segments=rounded,unrounded_segments=segments,window_audit=audit,
        seconds=time.perf_counter()-start,port_sha256=digest(__file__),
        matlab_source_hashes={f.name:digest(f) for f in source_dir.glob('*.m')},
        deviations_from_MCA_paper=['Author MATLAB fraction-of-bins VAD is NOT Eq.10 frequency-mean threshold',
            'Fixed NFFT400 VAD bin labels despite1024-point GSS masks',
            '2813frame concatenation is45.008s, not45s; final window not averaged',
            'Single input window emits first2813frames only; source behavior preserved',
            'Global speaker slots inherited from input prior; not independent SI-SSD reclustering'],
        full_MCA_reproduction=False)
    (out/'run.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('segments','unrounded_segments')},indent=2))


if __name__=='__main__':
    main()
