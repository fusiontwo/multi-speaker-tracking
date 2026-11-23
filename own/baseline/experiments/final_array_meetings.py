"""Replay the first registered clip per corpus and rescore every released-graph hypothesis."""
import argparse
from collections import defaultdict
from hashlib import sha256

import numpy as np
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

from faster_whisper import WhisperModel
from rapidfuzz.distance import Levenshtein
from scipy.signal import resample_poly
import soundfile as sf

from experiments.four_array_validation import ASR, MANIFEST, words
from evaluation.io import digest, read_jsonl, load_audio


def costs(refs, hyps):
    assert len(refs)==2 and len(hyps) in (1,2)
    a,b=[v.split() for v in refs.values()]
    p,q=[v.split() for v in hyps]+([[]] if len(hyps)==1 else [])
    return min(Levenshtein.distance(a,p)+Levenshtein.distance(b,q),
               Levenshtein.distance(a,q)+Levenshtein.distance(b,p))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    old=Path('results/metrics/independent_audit/arraydps/meetings')
    plan=json.loads((old/'protocol.json').read_text())
    recordings={(s['dataset'],s['session'],r['recording']):r for s in read_jsonl(MANIFEST) for r in s['recordings']}
    totals=defaultdict(lambda:defaultdict(int))
    replay={}
    model=WhisperModel(str(ASR),device='cpu',cpu_threads=2,compute_type='int8',local_files_only=True)
    for i,c in enumerate(plan['cases']):
        folder=old/f'case_{i:02}'
        saved=json.loads((folder/'score.json').read_text())
        receipt=folder/'separator/run.json'
        assert digest(receipt)==saved['receipt']
        meta=json.loads(receipt.read_text())
        assert meta['prior_parameter_graph']=='release' and meta['checkpoint_sha256']==plan['weights']
        assert all(saved[k]==v for k,v in c.items())
        ds=c['dataset']
        for key in ('raw','oracle'):
            score=saved['scores'][key]
            n=costs(c['ref'],list(score['hyp'].values()))
            assert n==score['score']['errors']
            totals[ds][key]+=n
            for part in ('insertions','deletions','substitutions'):
                totals[ds][key+'_'+part]+=score['score'][part]
        totals[ds]['words']+=sum(len(x.split()) for x in c['ref'].values())
        totals[ds]['cases']+=1
        if ds in replay:
            continue
        # Only these mixture-only inputs cross the sampler boundary.
        with TemporaryDirectory(dir='/dev/shm') as tmp:
            dest=Path(tmp)
            cmd=['.venv-gpu/bin/python','-m','baselines.arraydps.run','--dataset',ds,'--session',c['session'],
                 '--recording',c['recording'],'--start',str(c['start']),'--duration',str(c['duration']),
                 '--channels','0','1','2','--speakers','2','--speaker-count-source','oracle','--deterministic-backend','--output',tmp]
            subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
            rec=recordings[ds,c['session'],c['recording']]
            x,sr=load_audio(rec,c['start'],c['start']+c['duration'],[0])
            assert sr==16000
            hyps=[]
            hashes=[]
            for wave in [resample_poly(x[:,0],1,2),*[sf.read(dest/f'trial0_reference_s{k}.wav',dtype='float32')[0] for k in range(2)]]:
                chunks,_=model.transcribe(resample_poly(wave,2,1),language='en',task='transcribe',beam_size=5,
                    temperature=0.,condition_on_previous_text=False,vad_filter=False,word_timestamps=True)
                hyps.append(' '.join(w for seg in chunks for w in words(seg.text)))
            for k in range(2):
                name=f'trial0_reference_s{k}.wav'
                current, rate = sf.read(dest/name, dtype='float32')
                previous, old_rate = sf.read(folder/'separator'/name, dtype='float32')
                assert rate == old_rate == 8000 and np.array_equal(current, previous)
                hashes.append(sha256(current.astype('<f4').tobytes()).hexdigest())
            replay[ds]=dict(case=i,session=c['session'],start=c['start'],duration=c['duration'],
                reference_float32_pcm_sha256=hashes,raw=hyps[0],separated=hyps[1:],reference=c['ref'],
                raw_errors=costs(c['ref'],hyps[:1]),separated_errors=costs(c['ref'],hyps[1:]))
            assert hyps==[saved['scores']['raw']['hyp']['0'],*saved['scores']['oracle']['hyp'].values()]
    args.output.write_text(json.dumps(dict(protocol=digest(old/'protocol.json'),release_graph=totals,
                                          replay=replay,asr_sha256=plan['asr']),indent=2)+'\n')


if __name__=='__main__':
    main()
