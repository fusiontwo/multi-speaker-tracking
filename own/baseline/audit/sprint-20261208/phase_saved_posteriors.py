"""Check the saved RSL and LOCATA azimuth distributions against acquisition manifests and pooled counts."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'recipes'))
import phasecoder_paperfaithful_20261202 as paper
import phasecoder_1p5m_eval_20261202 as small
from phasecoder_1p5m_rescore_20261202 import per_recording


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def invalid_rows():
    truth = np.array([[-180.]])
    activity = np.ones_like(truth)
    silence = np.zeros(1, dtype=bool)
    broken = np.full((1, 38), np.nan, dtype='f4')
    scorers = {
        'paper': lambda post: paper.frame_table(post, truth, activity, silence, 2/3),
        'validity': lambda post: paper.pv.frame_metrics(post, truth, activity.astype(bool), silence),
        'independent_small': lambda post: per_recording(post, truth, activity),
    }
    tests = {}
    for name, scorer in scorers.items():
        refused = []
        for kind, test in [('nan', broken), ('infinity', np.full_like(broken, np.inf)),
                           ('missing_class', np.zeros((1, 37))), ('missing_frame', np.empty((0, 38)))]:
            try:
                scorer(test)
            except ValueError:
                refused.append(kind)
        assert len(refused) == 4
        tests[name] = refused
    good = np.zeros((1, 38))
    good[:, -1] = 1
    assert paper.frame_table(good, truth, activity, silence, 2/3)['pred'].tolist() == [False]
    assert per_recording(good, truth, activity) is None
    good[:] = 0
    good[:, 0] = 1
    assert per_recording(good, truth, activity) == (0., 100., 1)
    return tests


def inventory(root, metrics, label):
    base = root/label
    counts = defaultdict(Counter)
    manifests = {}
    paths = {}
    records = json.loads((base/'locata/recordings.json').read_bytes())['recordings']
    for row in records:
        path = base/'locata'/(row['tag']+'.npz')
        group = 'all_t3' if row['recording'].split('/')[1]=='task3' else 'all_t12'
        paths[path] = (group,row['npz_sha256'],row['frames'])
    assert len(paths) == len(records) == len(list((base/'locata').glob('*.npz')))
    for split in ('dev','test'):
        meta = base/'rsl'/f'rsl-{split}.json'
        doc = json.loads(meta.read_bytes())
        paths[meta.with_suffix('.npz')] = ('rsl_'+split,doc['npz_sha256'],sum(r['frames'] for r in doc['recordings']))
        manifests[str(meta.relative_to(base))] = sha(meta)
    manifests['locata/recordings.json'] = sha(base/'locata/recordings.json')
    sealed = hashlib.sha256()
    for path,(group, digest, frames) in sorted(paths.items()):
        assert sha(path) == digest
        sealed.update((str(path.relative_to(base))+' '+digest+'\n').encode())
        with np.load(path) as z:
            if group.startswith('rsl'):
                truth = ((z['truth_deg'] + 180.) % 360. - 180.)[:, None]
                activity = z['webrtc_counts'][:, :1]/25.
            else:
                truth, activity = z['truth'], z['vad_fraction']
            assert len(truth) == len(activity) == frames
            for mode in paper.CONDITIONS:
                post = z['post__'+mode]
                full, direction = paper.pv.decode_azimuth(post, frames)
                assert np.array_equal(full, post.argmax(1)) and np.array_equal(direction, post[:, :37].argmax(1))
                table = paper.frame_table(post, truth, activity, (activity==0).all(1), 2/3)
                counted = table['speech'] & table['pred']
                counts[group, mode].update(rows=frames,speech=int(table['speech'].sum()),output=int(counted.sum()),
                    hits=int((counted & (table['err_signed'] <= 10.)).sum()))
    for (group,mode), total in counts.items():
        if group.startswith('rsl'):
            previous = metrics[group]['mode0__thr2of3__'+mode]['all']['pooled']
        else:
            previous = metrics['locata']['thr2of3__'+mode][group]['pooled']
        assert (total['speech'],total['output']) == (previous['speech_frames'],previous['conditional_frames'])
        assert total['hits'] == round(previous['overall_Acc10_all_speech_percent'] * total['speech']/100)
        if total['output']:
            assert total['hits'] == round(previous['conditional_Acc10_percent'] * total['output']/100)
    return dict(archives=len(paths), manifests_sha256=manifests, archive_list_sha256=sealed.hexdigest(),
                unchanged_decodings=sum(c['rows'] for c in counts.values()),
                pooled={g:{mode:counts[g,mode] for mode in paper.CONDITIONS} for g in sorted({g for g,_ in counts})})


def main():
    result = dict(invalid_rows_rejected=invalid_rows(), acquisitions={})
    assert sha(Path(paper.__file__)) == small.PF_RUNNER_SHA
    for name,root in [('6M',paper.OUT),('Small',small.EVAL)]:
        metrics = json.loads((root/'metrics.json').read_bytes())
        result['acquisitions'][name] = {label:inventory(root,metrics[label],label) for label in ('A','B')}
    target = HERE/'phase-saved-posteriors.json'
    pending = target.with_suffix('.pending')
    pending.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    pending.replace(target)


if __name__ == '__main__':
    main()
