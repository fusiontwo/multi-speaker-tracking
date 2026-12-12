"""Locate a fixed-winner activation box of the native two-ReLU azimuth readout."""
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
import hashlib
import json
import math

import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parent
WEIGHTS = P.parents[1] / 'phasecoder-continuous-rotation/final-params.npz'
TARGET = 23


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def affine_box(bounds, weight, bias):
    low, high = bounds
    pos = np.maximum(weight, 0)
    neg = np.minimum(weight, 0)
    lo = low @ pos + high @ neg + bias
    hi = high @ pos + low @ neg + bias
    # Outward allowance for roundoff in two dot products and two additions.
    n = 2 * weight.shape[0] + 4
    eps = np.finfo('f8').eps
    rounding = n * eps / (1 - n * eps)
    size = np.maximum(abs(low), abs(high)) @ abs(weight) + abs(bias)
    return np.nextafter(lo - 2 * rounding * size, -np.inf), np.nextafter(hi + 2 * rounding * size, np.inf)


def extrema(box, weight, bias, head, offset):
    low, high = box
    idx = np.flatnonzero(high > low)
    assert len(idx) == 2
    first, second = idx
    q = Fraction.from_float
    def exact(x):
        return q(float(x))
    u = list(map(exact, low))
    width = [exact(high[i]) - u[i] for i in idx]
    support = np.flatnonzero(low)
    lines = [(1, 0, 0), (1, 0, -1), (0, 1, 0), (0, 1, -1)]
    crossing = 0
    for j, b in enumerate(bias):
        a1 = exact(weight[first, j]) * width[0]
        a2 = exact(weight[second, j]) * width[1]
        c = exact(b) + sum(u[i] * exact(weight[i, j]) for i in support)
        if (a1 or a2) and c + min(0, a1) + min(0, a2) <= 0 <= c + max(0, a1) + max(0, a2):
            lines.append((a1, a2, c))
            crossing += 1
    vertices = set()
    for (a, b, c), (d, e, f) in combinations(lines, 2):
        det = a * e - b * d
        if det:
            x = Fraction(b * f - e * c, det)
            y = Fraction(d * c - a * f, det)
            if 0 <= x <= 1 and 0 <= y <= 1:
                vertices.add((x,y))
    assert set(product((0, 1), repeat=2)) <= vertices
    points = np.tile(low, (len(vertices), 1))
    for i, (x, y) in enumerate(sorted(vertices)):
        # Do not round a fractional intersection to float until evaluating the native readout.
        points[i, first] = float(u[first] + x * width[0])
        points[i, second] = float(u[second] + y * width[1])
    all_margins = np.maximum(points @ weight + bias, 0.) @ head + offset
    return all_margins.min(axis=0), dict(crossing_units=crossing, vertices=len(vertices), varying_units=idx.tolist())


def controls():
    # The center (.5,.5) is the only negative minimum. Corners and edge midpoints stay positive.
    w = np.array([[1.,-1.,0.,0.],[0.,0.,1.,-1.]])
    b = np.array([-.5,.5,-.5,.5])
    h = np.ones((4,1))
    box = (np.zeros(2), np.ones(2))
    lo, details = extrema(box, w, b, h, np.array([-.25]))
    assert lo.tolist() == [-.25] and details['vertices'] == 9
    corners = np.array(list(product((0., 1.), repeat=2)))
    assert (np.maximum(corners @ w+b,0.) @ h-.25 > 0).all()
    lo, _ = extrema(box, w, b, h, np.array([.25]))
    assert lo.tolist() == [.25]
    assert (affine_box(box, w, b)[0] <= (corners @ w+b).min(0)).all()


def main():
    controls()
    tensor_path = P/'tensors.npz'
    independent = json.loads((P/'independent.json').read_bytes())
    checkpoint = sha(WEIGHTS)
    tensor_hash = sha(tensor_path)
    assert tensor_hash == independent['tensors_sha256']
    assert checkpoint == json.loads((P/'trace.json').read_bytes())['checkpoint_sha']
    with np.load(WEIGHTS, allow_pickle=False) as z:
        names = list(z['__names__'])
        def layer(name):
            return [z[f'{names.index(key):04d}'].astype('f8') for key in
                    (f"['{name}']['kernel'].value",f"['{name}']['bias'].value")]
        w1,b1 = layer('dense_1')
        w2,b2 = layer('dense_2')
        w3,b3 = layer('dense_azimuth')
    with np.load(tensor_path, allow_pickle=False) as z:
        states = [z['endpoint_'+k].astype('f8') for k in ('cls1','relu1','representation','logits')]
        models = {k:np.bincount(z[k+'_logits'].argmax(1), minlength=38).tolist()
                  for k in ('initial','endpoint','release6m')}
    x, h1, h2, logits = states
    r1 = np.maximum(x@w1+b1, 0.)
    r2 = np.maximum(r1@w2+b2, 0.)
    z = r2@w3+b3
    errors = [float(abs(v-a).max()) for v,a in zip((r1,r2,z),states[1:],strict=True)]
    assert max(errors) < .00003 and np.array_equal(z.argmax(1),logits.argmax(1))
    assert models['endpoint'][TARGET] == len(z) == 32
    assert all(max(models[k]) < 32 for k in ('initial', 'release6m'))
    outside = np.arange(w3.shape[1]) != TARGET
    competitors = np.where(outside)[0]
    diff = w3[:,[TARGET]] - w3[:,outside]
    intercept = b3[TARGET] - b3[outside]
    # Taking differences of these stored binary32 values in binary64 is exact for this head.
    assert np.array_equal(diff + w3[:,outside],np.broadcast_to(w3[:,[TARGET]],diff.shape))
    assert np.array_equal(intercept + b3[outside],np.broadcast_to(b3[TARGET],intercept.shape))
    actual = (logits[:,[TARGET]] - logits[:,outside]).min(0)
    stages = {}
    for i, stage in enumerate(('final_encoder_cls','first_relu','final_representation')):
        lower, upper = states[i].min(0), states[i].max(0)
        raw = (lower,upper)
        for w,b in [(w1,b1),(w2,b2)][i:]:
            lower, upper = [np.maximum(t,0.) for t in affine_box((lower,upper),w,b)]
        bound = affine_box((lower,upper),diff,intercept)[0]
        assert (bound <= actual + .00003).all()
        stages[stage] = dict(lower_bounds=bound.tolist(),minimum_lower_bound=float(bound.min()),
                             limiting_class=int(competitors[bound.argmin()]),certified=bool(bound.min() > .0001))
        if stage == 'first_relu' and (raw[0] != raw[1]).sum() == 2:
            exact, details = extrema(raw,w2,b2,diff,intercept)
            assert (bound <= exact + 1e-10).all() and (exact <= actual + .00003).all()
            stages[stage].update(vertex_minima=exact.tolist(), vertex_minimum=float(exact.min()),
                                 vertex_limiting_class=int(competitors[exact.argmin()]),
                                 vertex_certified=bool(exact.min() > .0001), **details)
    report = dict(checkpoint_sha256=checkpoint, tensors_sha256=tensor_hash, script_sha256=sha(Path(__file__)),
                  registration_sha256=sha(HERE/'registration.md'), reconstruction_max_abs=errors,
                  histograms=models, competitors=competitors.tolist(), observed_minima=actual.tolist(),
                  minimum_observed=float(actual.min()), stages=stages)
    encoded=json.dumps(report,indent=2,allow_nan=False)+'\n'
    path=HERE/'result.json'
    if path.exists():
        assert path.read_text()==encoded
    else:
        temp=path.with_suffix('.pending')
        temp.write_text(encoded);temp.replace(path)
    for k,s in stages.items():
        print(k,s['minimum_lower_bound'],s.get('vertex_minimum'),s.get('vertices'))


if __name__ == '__main__':
    main()
