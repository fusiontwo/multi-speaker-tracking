"""Independent re-scoring of the PRIMARY metric (stream P15), written separately from the paper-faithful scorer
(recipes/phasecoder_paperfaithful_20261202.py frame_table/_sums/summarize are NOT imported). Implements the registration of
2026-12-02 01:59 from its text: items 5 (argmax over 38, class 37 = no source, class j -> -180 + 10 j deg), 7 (a source is
active if its activity covers >= 2/3 of the frame; RSL activity = WebRTC mode-0 decisions / 25; speech frame = >= 1 active
source and every active source with known truth), 8 (circular error to the nearest active source; Acc@10 = error <= 10
deg; PRIMARY = speech frames on which the model outputs a direction) and 9 (mean over recordings of per-recording values;
LOCATA = mean of the dev and eval means over the Task 1 + Task 2 recordings; Task 3 likewise).

Usage: python3 -I -B recipes/phasecoder_1p5m_rescore_20261202.py <run folder containing A/locata and A/rsl> [label]
Reads only numpy archives and JSON; plain numpy, no JAX.
"""
import json
from pathlib import Path
import sys

import numpy as np

CLASS_NONE = 37
THR = 2.0 / 3.0


def wrap(d):
    return (np.asarray(d, dtype=np.float64) + 180.0) % 360.0 - 180.0


def per_recording(post, truth, activity):
    """post (n, 38); truth (n, S) deg with NaN = unknown; activity (n, S) fraction of the frame. Returns (mae, acc, n)."""
    if truth.ndim == 1:
        truth, activity = truth[:, None], activity[:, None]
    if post.shape != (len(truth), CLASS_NONE + 1) or not np.isfinite(post).all():
        raise ValueError('Invalid saved azimuth posterior')
    cls = np.argmax(post, axis=1)
    direction = -180.0 + 10.0 * np.minimum(cls, 36)
    has_dir = cls != CLASS_NONE
    errs, n = [], 0
    for i in range(len(post)):
        act = [s for s in range(truth.shape[1]) if activity[i, s] >= THR - 1e-12]
        if not act or any(np.isnan(truth[i, s]) for s in act):
            continue                                   # not a speech frame (or an active source without truth)
        if not has_dir[i]:
            continue                                   # speech frame without a direction: outside the primary reading
        e = min(abs(wrap(direction[i] - truth[i, s])) for s in act)
        errs.append(e)
    if not errs:
        return None
    errs = np.array(errs)
    return float(errs.mean()), float(100.0 * np.mean(errs <= 10.0)), len(errs)


def mean_over(values):
    v = [x for x in values if x is not None]
    return (float(np.mean([x[0] for x in v])), float(np.mean([x[1] for x in v])), len(v)) if v else None


def locata(folder, cond):
    rows = json.loads((folder / 'recordings.json').read_text())['recordings']
    res = {}
    for r in rows:
        with np.load(folder / f"{r['tag']}.npz") as z:
            res[r['recording']] = per_recording(z[f'post__{cond}'], z['truth'], z['vad_fraction'])
    out = {}
    for name, tasks in (('t12', ('task1', 'task2')), ('t3', ('task3',))):
        dev = mean_over([v for k, v in res.items() if k.startswith('dev/') and k.split('/')[1] in tasks])
        ev = mean_over([v for k, v in res.items() if k.startswith('eval/') and k.split('/')[1] in tasks])
        both = dev is not None and ev is not None          # None: a split without any scored frame (no direction output)
        out[name] = dict(dev=dev, eval=ev, MAE=0.5 * (dev[0] + ev[0]) if both else None,
                         Acc10=0.5 * (dev[1] + ev[1]) if both else None)
    return out


def rsl(path, cond):
    z = np.load(path)
    post, rec = z[f'post__{cond}'], z['rec_index']
    truth = wrap(z['truth_deg'])
    act = z['webrtc_counts'][:, 0].astype(np.float64) / 25.0
    vals = []
    for i in np.unique(rec):
        m = rec == i
        vals.append(per_recording(post[m], truth[m], act[m]))
    r = mean_over(vals)
    return dict(MAE=r[0], Acc10=r[1], recordings=r[2]) if r else dict(MAE=None, Acc10=None, recordings=0)


def main():
    run = Path(sys.argv[1])
    label = sys.argv[2] if len(sys.argv) > 2 else 'A'
    out = {}
    for cond in ('raw', 'gain'):
        lo = locata(run / label / 'locata', cond)
        out[cond] = dict(rsl_dev=rsl(run / label / 'rsl' / 'rsl-dev.npz', cond), rsl_test=rsl(run / label / 'rsl' / 'rsl-test.npz', cond),
                         locata_t12=dict(MAE=lo['t12']['MAE'], Acc10=lo['t12']['Acc10']), locata_t3=dict(MAE=lo['t3']['MAE']))
    print(json.dumps(out, indent=1))
    return out


if __name__ == '__main__':
    main()
