"""Trace the two LS-EEND AMI runs from the publisher's WAV hashes through scored error components."""
import hashlib
import json
import math
from pathlib import Path


base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
inputs = base/'evidence/inputs'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    origin = inputs/'ami-both-ihm-edinburgh.json'
    source = {(r['split'],r['session']):r for r in read(origin)}
    assert len(source)==34
    stages = []
    scores = []
    for split,total,regular,oracle in [('test',16,20.76,16.66),('dev',18,20.97,16.74)]:
        directories=[root/'outputs'/('lseend-native-'+role+split) for role in ('','independent-')]
        runs=[{r['uid']:r for r in read(d/'recordings.json')} for d in directories]
        assert runs[0].keys()==runs[1].keys()=={uid for subset,uid in source if subset==split}
        assert len(runs[0])==total
        for uid in sorted(runs[0]):
            a,b=(r[uid] for r in runs)
            publisher=source[(split,uid)]
            assert a['raw_sha256']==b['raw_sha256']==publisher['official_wav_sha256']==publisher['local_wav_sha256']
            assert a['pcm_8k_wav_sha256']==b['pcm_8k_wav_sha256']
            paths=[d/r['native_npy'] for d,r in zip(directories,(a,b),strict=True)]
            assert not paths[0].samefile(paths[1])
            assert sha(paths[0])==sha(paths[1])==a['native_npy_sha256']==b['native_npy_sha256']
            for d,r in zip(directories,(a,b),strict=True):
                assert sha(d/(uid+'.h5'))==r['h5_sha256']
            stages.append(dict(split=split,recording=uid,edinburgh_wav_sha256=a['raw_sha256'],
                               source_pcm_sha256=publisher['official_pcm_sha256'],wave_8k_sha256=a['pcm_8k_wav_sha256'],
                               logits_sha256=a['native_npy_sha256'],posterior_files_sha256=[a['h5_sha256'],b['h5_sha256']]))
        for suffix,target in [('',regular),('-oracle-sad',oracle)]:
            paths=[d.with_name(d.name+suffix)/'score.json' for d in directories]
            a,b=map(read,paths)
            assert a['components']==b['components'] and a['DER_percent']==b['DER_percent']
            c=a['components']
            assert c['correct']+c['missed detection']+c['confusion']==c['total']
            rates={k:100*c[k]/c['total'] for k in ('missed detection','false alarm','confusion')}
            assert math.isclose(sum(rates.values()),a['DER_percent'],abs_tol=2e-6)
            scores.append(dict(split=split,oracle_sad=bool(suffix),published_DER=target,observed_DER=a['DER_percent'],
                               delta_pp=a['DER_percent']-target,component_percent=rates,component_frame_counts=c,
                               score_sha256=[sha(p) for p in paths]))
    result=dict(paper='https://doi.org/10.1109/TASLPRO.2025.3597446',paper_table='VII',
                paper_sha256=sha(root/'docs/lseend.pdf'),source_verification_sha256=sha(origin),
                scope='Published DER only. Component rates from both local raw runs; author 8 kHz files and component rates unavailable.',
                records=stages,scores=scores)
    (inputs/'lseend-ami-source-to-score.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(len(stages),[(s['split'],s['oracle_sad'],s['component_percent']) for s in scores])


if __name__=='__main__':
    main()
