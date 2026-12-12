"""Check the LOCATA azimuth reference against Appendix B and both raw-audio runs."""
import hashlib
import json
from pathlib import Path

import numpy as np

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
data = root/'data/locata'
inputs = base/'evidence/inputs'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    manifest = {r['file']:r['sha256'] for r in read(data/'manifest.json')}
    manifests = {}
    runs = []
    for name in ('phase-locata-fractional','phase-locata-fractional-independent'):
        directory = root/'outputs'/name
        records = {r['source']:r for r in read(directory/'recordings.json')}
        modes = {}
        for label in ('single-active','single-active-centroid','single-active-centroid-clock'):
            path = directory/(label+'-diagnostic.json')
            score = read(path)
            assert len(score['per_recording']) == len(records) == 31
            assert set(records) == {r['source'] for r in score['per_recording']}
            modes[label] = dict(sha256=sha(path), averages=score['equal_split_average'], splits=score['per_split'])
        assert modes['single-active-centroid']['averages']==modes['single-active-centroid-clock']['averages']
        runs.append(dict(name=name, recordings_sha256=sha(directory/'recordings.json'), scores=modes))
        manifests[name] = records
    for label in runs[0]['scores']:
        for field in ('averages','splits'):
            assert runs[0]['scores'][label][field]==runs[1]['scores'][label][field]
    geometries = []
    pilot_curve = read(root/'outputs/phase-locata-fractional-pilot/single-active-centroid-clock-diagnostic.json')
    all_scores = read(root/'outputs'/runs[0]['name']/'single-active-centroid-clock-diagnostic.json')
    assert pilot_curve['per_recording']==all_scores['per_recording'][:1]
    for row in all_scores['per_recording']:
        uid = row['source']
        primary, repeat = (manifests[run['name']][uid] for run in runs)
        assert primary['input_sha256']==repeat['input_sha256']==manifest[uid]==sha(data/uid)
        posteriors = [root/'outputs'/run['name']/r['output'] for run,r in zip(runs,(primary,repeat),strict=True)]
        assert not posteriors[0].samefile(posteriors[1])
        assert [sha(p) for p in posteriors]==[primary['sha256'],repeat['sha256']]
        pose = Path(uid).parent/'position_array_benchmark2.txt'
        assert sha(data/pose)==manifest[str(pose)]
        tracked = np.genfromtxt(data/pose, names=True)
        origin = np.column_stack([tracked[k] for k in 'xyz'])
        rotation = np.stack([tracked[f'rotation_{i}{j}'] for i in range(1,4) for j in range(1,4)],axis=-1).reshape(-1,3,3)
        mics = np.stack([np.column_stack([tracked[f'mic{i}_{axis}'] for axis in 'xyz']) for i in range(1,9)])
        center = mics.mean(axis=0)
        offset = np.einsum('tji,tj->ti',rotation,center-origin)
        valid = np.isfinite(offset).all(axis=1)
        assert valid.any()
        geometries.append(dict(recording=uid,pose_sha256=manifest[str(pose)],audio_sha256=manifest[uid],
                               local_centroid_m=np.median(offset[valid],axis=0).tolist(),
                               clock_error_s=row['max_abs_center_clock_difference_sec']))
    confirm = dict(paper='https://arxiv.org/abs/2601.21124v2',equations=[6,7],pdf_sha256=sha(root/'docs/phasecoder.pdf'),
                   dataset='https://zenodo.org/records/3630471', data_manifest_sha256=sha(data/'manifest.json'),
                   scope='Scoring control on separate complete raw runs. Author mask and exact recording roster unknown.',
                   max_clock_error_s=max(r['clock_error_s'] for r in geometries),runs=runs,recordings=geometries)
    (inputs/'phase-locata-centroid-control.json').write_text(json.dumps(confirm,indent=2,allow_nan=False)+'\n')
    print(runs[0]['scores']['single-active-centroid-clock']['averages'],confirm['max_clock_error_s'])


if __name__=='__main__':
    main()
