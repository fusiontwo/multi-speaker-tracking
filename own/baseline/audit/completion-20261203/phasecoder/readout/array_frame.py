"""Fit circular readouts on saved PhaseCoder activations with one array family held out.

Fit only on circular arrays and the previous training speakers. Test both array
families on held speakers. The intervention expresses the target in the horizontal
frame of channels 0 and 1, then rotates the model prediction into world coordinates.
The world-frame head and a train-label permutation use the same rows, ridge
penalty and preprocessing. The primary feature is the final encoder CLS (norm2).
Use block one and post-ReLU features only to locate differences in decodability.
Require >=10 degrees lower MAE and >=10 points higher Acc@10 than both the world
and shuffled heads in each family to implicate this coordinate convention.
This frozen-encoder diagnostic uses the previously seen diagnostic speaker split.
"""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from frozen_probe import R, gate, digest, metrics


def fit(x, angle, train):
    mean = x[train].mean(0)
    scale = x[train].std(0)
    scale = np.where(scale > 1e-12, scale, 1.)
    a = (x[train] - mean) / scale
    radians = np.radians(angle[train])
    labels = np.stack([np.cos(radians), np.sin(radians)], axis=1)
    center = labels.mean(0)
    coef = np.linalg.solve(a.T @ a + len(a) * .01 * np.eye(a.shape[1]), a.T @ (labels - center))
    return dict(mean=mean, scale=scale, center=center, coef=coef)


def predict(x, params):
    pair = ((x - params['mean']) / params['scale']) @ params['coef'] + params['center']
    return np.degrees(np.arctan2(pair[:, 1], pair[:, 0]))


def main():
    source = HERE.parents[2] / 'phasecoder-continuous-rotation/predictions.npz'
    features = HERE / 'cohorts.npz'
    receipt = json.loads((HERE / 'frozen-probe.json').read_bytes())
    assert digest(source) == receipt['replayed_indices'] and digest(features) == receipt['features']
    rng = np.random.default_rng(999)
    arbitrary = gate._gate3d_microphones(rng, 512, 4)
    truth = rng.uniform(-180, 180, 512)
    rng.uniform(1, 3, 512)
    paths = [(p, sf.info(p).frames) for p in R.train_pool_files(9, 900)[600:]]
    speakers = []
    for _ in truth:
        path, length = paths[rng.integers(len(paths))]
        rng.integers(0, length - R.FRAME + 1)
        speakers.append(path.stem.split('-')[0])
    fit_speakers = set(receipt['speaker_ids']['True'])
    held_speakers = set(receipt['speaker_ids']['False'])
    assert fit_speakers.isdisjoint(held_speakers) and set(speakers) == fit_speakers | held_speakers
    with np.load(source, allow_pickle=False) as old:
        np.testing.assert_array_equal(truth, old['truth_az'])
        np.testing.assert_array_equal(arbitrary, old['arbitrary_mics'])
        xyz = np.concatenate([old['circle_mics'], arbitrary])
    axis = xyz[:, 1, :2] - xyz[:, 0, :2]
    assert np.linalg.norm(axis, axis=1).min() > 1e-6
    yaw = np.degrees(np.arctan2(axis[:, 1], axis[:, 0]))
    angle = np.tile(truth, 2)
    circle = np.arange(len(angle)) < len(truth)
    held = np.array([s in held_speakers for s in speakers] * 2)
    train = circle & ~held
    assert (train.sum(), (circle & held).sum(), (~circle & held).sum()) == (441, 71, 71)
    target = angle - yaw
    null = target.copy()
    null[train] = np.random.default_rng(12042008).permutation(null[train])
    output = {}
    weights = {}
    with np.load(features, allow_pickle=False) as z:
        for layer in ('norm2', 'inputs', 'representation', 'known_local_vector'):
            if layer == 'known_local_vector':
                x = np.column_stack([np.cos(np.radians(target)), np.sin(np.radians(target))])
            else:
                x = np.concatenate([z[name + '_' + layer] for name in ('circle', 'arbitrary')]).astype('f8')
            arms = {}
            for arm, y, offset in [('world', angle, 0), ('array', target, yaw), ('shuffled', null, yaw)]:
                p = fit(x, y, train)
                weights.update({f'{layer}_{arm}_{k}': v for k, v in p.items()})
                predictions = predict(x, p) + offset
                arms[arm] = {family: metrics(predictions, angle, held & mask) for family, mask in
                             [('circle', circle), ('arbitrary', ~circle)]}
            output[layer] = arms
    for r in output['known_local_vector']['array'].values():
        assert r['hits10'] == r['n']
    qualified = all(output['norm2'][other][split]['mae'] - output['norm2']['array'][split]['mae'] >= 10
                    and output['norm2']['array'][split]['acc10'] - output['norm2'][other][split]['acc10'] >= 10
                    for split in ('circle', 'arbitrary') for other in ('world', 'shuffled'))
    dest = HERE / 'array-frame-heads.npz'
    with tempfile.NamedTemporaryFile(dir=HERE, delete=False) as f:
        np.savez(f, **weights)
    Path(f.name).replace(dest)
    result = dict(training_rows=int(train.sum()), training_family='circle', results=output,
                  held_speaker_ids=sorted(held_speakers), features=digest(features), source=digest(source),
                  parent_checkpoint=receipt['checkpoint'], split_receipt=digest(HERE/'frozen-probe.json'),
                  script=digest(Path(__file__)), weights=digest(dest), frame_criterion_met=qualified,
                  official_updates=0)
    tmp = HERE/'array-frame-result.pending'
    tmp.write_text(json.dumps(result, indent=1)+'\n')
    tmp.replace(HERE/'array-frame-result.json')
    print(json.dumps(output['norm2']), 'qualifies:', qualified)


if __name__ == '__main__':
    main()
