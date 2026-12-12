"""Compare the frozen-feature affine AdamW diagnostic with the retained validation timeline."""
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[1] / 'phasecoder-geometry-followup/attribution'
TRAIN = HERE.parents[2] / '.artifacts/outputs/phasecoder-1p5m-retrain-20261202/train'

def load_json(path):
    return json.loads(path.read_bytes())

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def gradient(z, count):
    p = np.exp(z - z.max())
    return p / p.sum() - count / 128

def replay(batches, mean, kernel, bias):
    kernel, bias = kernel.copy(), bias.copy()
    logits = mean @ kernel + bias
    a = mean[mean != 0, None]
    m, v = np.zeros_like(bias), np.zeros_like(bias)
    mw, vw = np.zeros_like(kernel), np.zeros_like(kernel)
    mb, vb = m.copy(), v.copy()
    max_error = 0.
    snapshots = {}
    for n, counts in enumerate(batches, 1):
        lr = 1e-4 * min((n - 1) / 200, 1.)
        d1, d2 = 1 - 0.9**n, 1 - 0.999**n
        g = gradient(logits, counts)
        m, v = 0.9*m + 0.1*g, 0.999*v + 0.001*g*g
        root = np.sqrt(v/d2)
        factor = 1/(root + 1e-8) + (a*a/(abs(a)*root + 1e-8)).sum(0)
        logits = (1 - lr*1e-4)*logits - lr*(m/d1)*factor
        if n <= 64:
            # Independent conventional update of the kernel and bias in parameter space.
            gb = gradient(mean @ kernel + bias, counts)
            gw = mean[:, None]*gb
            mb, vb = 0.9*mb + 0.1*gb, 0.999*vb + 0.001*gb*gb
            mw, vw = 0.9*mw + 0.1*gw, 0.999*vw + 0.001*gw*gw
            kernel -= lr*((mw/d1)/(np.sqrt(vw/d2) + 1e-8) + 1e-4*kernel)
            bias -= lr*((mb/d1)/(np.sqrt(vb/d2) + 1e-8) + 1e-4*bias)
            max_error = max(max_error, float(np.abs(mean @ kernel + bias - logits).max()))
        if n % 1000 == 0:
            snapshots[n] = logits.copy()
    assert max_error < 1e-10
    return snapshots, max_error

def main():
    counts_path = PREVIOUS/'train-histograms.npz'
    with np.load(counts_path, allow_pickle=False) as data:
        counts = data['azimuth_by_batch']
    assert counts.shape == (48000, 38) and np.all(counts.sum(1) == 128)
    np.testing.assert_array_equal(counts.sum(0), load_json(PREVIOUS/'counts.json')['azimuth']['counts'])
    fp = PREVIOUS/'features.npz'
    assert sha(fp) == load_json(PREVIOUS/'features.json')['file_sha256']
    with np.load(fp, allow_pickle=False) as z:
        mean = z['train__h'].astype('f8').mean(0)
        labels = z['train__labels'][:, 0]
    np.testing.assert_array_equal(counts[:32], [np.bincount(row, minlength=38) for row in labels.reshape(32,128)])
    init = TRAIN/'params-s1-000000.npz'
    assert sha(init) == load_json(HERE/'history-panel.json')['checkpoints']['s1-000000']['sha256']
    with np.load(init, allow_pickle=False) as z:
        names = list(z['__names__'])
        W, b = [z[f'{names.index(key):04d}'].astype('f8') for key in
                ("['dense_azimuth']['kernel'].value", "['dense_azimuth']['bias'].value")]
    with np.load(HERE/'tensors.npz', allow_pickle=False) as z:
        base = z['initial_representation'].astype('f8') @ W + b
        init_error = float(np.abs(base-z['initial_logits']).max())
    assert init_error < 3e-5
    paths = {}
    for name, batches in [('chronological', counts), ('reverse', counts[::-1])]:
        states, exact = replay(batches, mean, W, b)
        check = load_json(PREVIOUS/'verification.json')[name]
        final = states[48000]
        assert int(final.argmax()) == check['argmax'] and int(1+(final>final[23]).sum()) == check['plus50_rank']
        paths[name] = (states, exact)
    with (HERE/'history.csv').open() as f:
        history = {int(row['step']): [int(v) for v in row['shared'].split()] for row in csv.DictReader(f)}
    assert list(history) == list(range(0, 48001, 1000)) and history[0] == []
    table = []
    for t in range(1000, 48001, 1000):
        candidates = [(angle+180)//10 for angle in history[t]]
        record = dict(step=t, compatible_native_classes=candidates)
        for name, (states, _) in paths.items():
            z = states[t]
            record[name] = dict(winner=int(z.argmax()), rank=[int(1+(z>z[i]).sum()) for i in candidates],
                                compatible=int(z.argmax()) in candidates)
        sums = counts[t-1000:t].sum(0)
        modes = np.flatnonzero(sums==sums.max()).tolist()
        record['thousand_update_label_mode'] = dict(winners=modes, compatible=bool(set(modes)&set(candidates)))
        table.append(record)
    def summary(first, last):
        selected = [r for r in table if first <= r['step'] <= last]
        possible = [r for r in selected if r['compatible_native_classes']]
        return dict(boundaries=len(selected), with_common_candidate=len(possible),
                    without_common_candidate=len(selected)-len(possible),
                    matches_on_possible={k:sum(r[k]['compatible'] for r in possible) for k in
                        ('chronological','reverse','thousand_update_label_mode')})
    report = dict(registration=sha(HERE/'history-registration.md'), code=sha(Path(__file__)),
                  inputs={str(p.relative_to(HERE.parents[2])):sha(p) for p in
                          (counts_path, fp, init, HERE/'history.csv', HERE/'tensors.npz', PREVIOUS/'verification.json')},
                  initial_head_native_logit_max_error=init_error,
                  explicit_first64_max_error={k:v[1] for k,v in paths.items()},
                  periods={f'{a}-{b}':summary(a,b) for a,b in [(1000,16000),(17000,47000),(48000,48000)]},
                  rows=table)
    dest=HERE/'prior-timeline.json'
    pending=dest.with_suffix('.pending')
    with pending.open('w') as f:
        json.dump(report,f,indent=1,allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    pending.replace(dest)
    print(report['periods'])
if __name__=='__main__':
    main()
