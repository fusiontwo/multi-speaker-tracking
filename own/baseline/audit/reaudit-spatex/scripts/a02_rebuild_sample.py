"""Re-audit SPATEX Strict 2026-12-01, step 2 (CPU): independent in-memory rebuild of a sample of the evaluated seg_2s
scenes and of the two seg_6s demo scenes with the official dataset class of the tree at 9d0cd2d5, the only change being
dataset._compose_sample_seed -> base + index (epoch 0), exactly as the wrapper claims. Nothing is written into the tree
(run with -B) or into the outputs; only OUT_JSON is written.

  - seg_2s sample: PCM of mixture/target/enrollment and meta compared with the files in outputs/.../Testset.
  - seg_6s demos: rebuilt PCM compared with the built demo files and with the authors' PCM; for every sample that differs
    from the authors', the distance of the float value (x * 32767) from the rounding boundary k + 0.5.
  - released seed function on the same indices (to show that the replacement is what makes the match).
Usage (1 thread, as the build): OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PRA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    env/spatex/bin/python -B -s a02_rebuild_sample.py OUT_JSON
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

R = Path('/home/yereum/speech-official-XyMSS1')
TREE = R / 'src/spatex'
O = R / 'outputs/spatex-strict-20261201'
sys.path.insert(0, str(TREE))
from src.training import build_testsets as builder, dataset as dmod  # noqa: E402
import torch  # noqa: E402

assert Path(dmod.__file__).resolve() == TREE / 'src/training/dataset.py'
assert Path(builder.__file__).resolve() == TREE / 'src/training/build_testsets.py'
torch.set_num_threads(1)
builder.COMMON['input_dir'] = str(R / 'data/libri-verified/LibriSpeech')
RELEASED = dmod._compose_sample_seed


def recovered(base, epoch, index):
    assert int(epoch) == 0
    return int(base) + int(index)


def item(segment, subset, idx, seed_fn):
    dmod._compose_sample_seed = seed_fn
    try:
        ds, cfg = builder._make_dataset(segment, 500, builder._subset_configs()[subset])
        s = ds[idx]
    finally:
        dmod._compose_sample_seed = RELEASED
    n = int(s['metadata']['n_valid_mics'])
    return s, n


def pcm_file(p):
    x, _ = sf.read(str(p), dtype='int16', always_2d=True)
    return x.T  # [C, T]


def main():
    out = dict(seg2_sample={}, demos={}, released_rule_control={})
    rng = random.Random(20261201)
    for subset in ('1_4ch_fixed', '3_var_match'):
        idxs = sorted(set([0, 1, 9, 250, 499] + rng.sample(range(500), 15)))
        res = {}
        for idx in idxs:
            s, n = item(2.0, subset, idx, recovered)
            d = O / 'Testset/seg_2s' / subset
            meta_file = json.loads((d / 'meta' / ('%06d.json' % idx)).read_text())
            meta_eq = json.loads(json.dumps(s['metadata'])) == meta_file
            r = dict(meta_equal=meta_eq)
            for role in ('mixture', 'target', 'enrollment'):
                x = s[role] if role == 'enrollment' else s[role][:n]
                ours = builder._to_int16(x if x.dim() > 1 else x.unsqueeze(0)).numpy()
                theirs = pcm_file(d / role / ('%06d.wav' % idx))
                r[role] = 'identical' if ours.shape == theirs.shape and np.array_equal(ours, theirs) else dict(
                    shape=[list(ours.shape), list(theirs.shape)],
                    differing=int(np.count_nonzero(ours.astype(np.int32) - theirs.astype(np.int32))) if ours.shape == theirs.shape else None)
            res['%06d' % idx] = r
        out['seg2_sample'][subset] = dict(indices=idxs, all_identical=all(
            v['meta_equal'] and all(v[k] == 'identical' for k in ('mixture', 'target', 'enrollment')) for v in res.values()),
            detail=res)
        # released rule on two indices: shows the stream differs
        rel = {}
        for idx in idxs[:3]:
            s, n = item(2.0, subset, idx, RELEASED)
            m = json.loads((O / 'Testset/seg_2s' / subset / 'meta' / ('%06d.json' % idx)).read_text())
            rel['%06d' % idx] = dict(released_azim=s['metadata']['azim_deg'], built_azim=m['azim_deg'],
                                     released_n=n, built_n=m['n_valid_mics'])
        out['released_rule_control'][subset] = rel

    for name, subset, idx in (('fixed', '1_4ch_fixed', 0), ('matched', '3_var_match', 9)):
        s, n = item(6.0, subset, idx, recovered)
        res = {}
        for role in ('mixture', 'target'):
            x = s[role][:n].double().clamp(-1, 1) * 32767.0
            ours = builder._to_int16(s[role][:n]).numpy().astype(np.int32)
            built = pcm_file(O / 'demo-seg6/Testset/seg_6s' / subset / role / ('%06d.wav' % idx)).astype(np.int32)
            author = pcm_file(R / 'data/spatex-author-scenes' / ('%s-%s.wav' % (name, role))).astype(np.int32)
            diff = ours != author
            frac = (x.numpy() - np.floor(x.numpy()))
            dist = np.abs(frac[diff] - 0.5)  # distance of the float value from the k+0.5 boundary, in LSB
            res[role] = dict(rebuilt_equals_built_demo_file=bool(np.array_equal(ours, built)),
                             differing_vs_author=int(diff.sum()), max_abs_vs_author=int(np.abs(ours - author).max()),
                             max_distance_from_rounding_boundary_lsb=float(dist.max()) if dist.size else None,
                             median_distance_from_boundary_lsb_differing=float(np.median(dist)) if dist.size else None,
                             median_distance_from_boundary_lsb_all=float(np.median(np.abs(frac - 0.5))))
        out['demos'][name] = res
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(dict(seg2={k: dict(indices=v['indices'], all_identical=v['all_identical']) for k, v in out['seg2_sample'].items()},
                          released=out['released_rule_control'], demos=out['demos']), indent=1))


if __name__ == '__main__':
    main()
