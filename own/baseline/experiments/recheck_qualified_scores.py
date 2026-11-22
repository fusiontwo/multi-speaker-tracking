"""Read archived predictions and reference annotations; independently recount qualification scores."""
from collections import Counter
from itertools import permutations
from pathlib import Path
import json
import math
from statistics import mean

import numpy as np
from meeteval.wer.wer.cp import cp_word_error_rate
from rapidfuzz.distance.Levenshtein import distance

from evaluation.io import digest, read_jsonl
from evaluation.metrics import diarization

ROOT = Path('results/metrics')
METHOD = ROOT / 'method_reliability'
FOUR = ROOT / 'four_model_validation'
OUTPUT = ROOT / 'qualification_recheck'


def read(p):
    return json.loads(p.read_text())


def same(a, b):
    if not math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-10):
        raise ValueError(f'Score differs: {a} vs {b}')


def beyond():
    original = ROOT/'baseline_qualification/beyond_der'
    locked = read(original/'protocol.json')
    ids = set(locked['test'])
    manifest = [s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='notsofar' and s['split']=='test']
    assert {s['session'] for s in manifest} == ids and len(ids)==129
    archived = {r['session']:r for r in read(FOUR/'beyond/decoupled/sessions.json')['historical']}
    counts = Counter()
    totals = Counter()
    for s in manifest:
        session = s['session']
        folder = original/'test'/session
        pred = read(folder/'prediction.json')
        assert pred['threshold']==.25
        with np.load(folder/'posterior.npz') as z:
            assert str(z['protocol'])==digest(original/'protocol.json')
            counts[int(z['count'])] += 1
        row = diarization(s['utterances'],pred['segments'],s['uem'],collar=0.,skip_overlap=False)
        for k in ('miss_seconds','false_alarm_seconds','confusion_seconds','reference_speaker_seconds','DER','JER'):
            same(row[k],archived[session][k])
            if k.endswith('_seconds'):totals[k]+=row[k]
    den=totals['reference_speaker_seconds']
    parts={k:totals[x]/den for k,x in [('MI','miss_seconds'),('FA','false_alarm_seconds'),('CF','confusion_seconds')]}
    return dict(meetings=len(ids),counts=dict(counts),DER=sum(parts.values()),**parts,
        oracle_5s_confusion=sum(r['confusion_5s_oracle_frames'] for r in archived.values())/sum(r['reference_frames'] for r in archived.values()),
        oracle_scope='Reaggregated archived five-second oracle counts; all session DER and JER components rescored from segments and UEM.')


def phase():
    historical = read(METHOD/'phasecoder/summary.json')['original']['groups']
    scores = {}
    for gain,folder in [('raw',ROOT/'phasecoder_locata/eval'),('common',ROOT/'phasecoder_locata_transfer/eval/shared_gain8')]:
        recordings = sorted(folder.glob('task*.npz'))
        assert len(recordings)==26
        for p in recordings:
            frames = read_jsonl(p.with_suffix('.jsonl'))
            with np.load(p) as z:
                idx = np.argmax(z['azimuth'],axis=1)
            assert len(frames)==len(idx)
            for r,k in zip(frames,idx,strict=True):
                assert k == r['azimuth_bin']
                refs = [s['azimuth_degrees'] for s in r['sources'] if s['activity_fraction']>=.5]
                if not refs:continue
                for decoder in ('colab','signed'):
                    group='/'.join([gain,decoder,'single' if len(refs)==1 else 'multiple'])
                    agg=scores.setdefault(group,Counter())
                    agg['frames']+=1
                    agg['sources']+=len(refs)
                    if k==37:continue
                    angle=k*360/37 if decoder=='colab' else k*10-180
                    error=min(abs(math.remainder(float(angle-t),360.)) for t in refs)
                    agg['covered']+=1
                    agg['correct']+=int(error<=10)
        for group,agg in scores.items():
            for name in ('correct','frames','sources','covered'):
                assert agg[name]==historical[group][name],(group,name)
    controls=read_jsonl(METHOD/'phasecoder/known_bearings.jsonl')
    known={}
    for r in controls:
        if r['decoder']!='signed':continue
        c=known.setdefault(r['profile'],Counter())
        c['frames']+=1
        c['correct']+=int(r['bin']!=37 and abs(math.remainder(r['bin']*10-180-r['expected_deg'],360.))<=10)
    return dict(groups=scores,direct_path_signed=known)


def array():
    met={}
    for case in sorted((FOUR/'arraydps').glob('case_*/score.json')):
        row=read(case)
        refs=row['ref']
        for name in ('raw','oracle'):
            hyp=row['scores'][name]['hyp']
            score=cp_word_error_rate(refs,hyp)
            # Independent exhaustive two-source word edit distance for the invariant total.
            hyps=[s.split() for s in hyp.values()]
            hyps.extend([[] for _ in range(len(refs)-len(hyps))])
            best=min(sum(distance(r.split(),h) for r,h in zip(refs.values(),perm,strict=True)) for perm in permutations(hyps))
            assert best==score.errors
            c=met.setdefault(row['dataset']+'/'+name, Counter())
            for k in ('errors','length','insertions','deletions','substitutions'):
                value=getattr(score,k)
                assert value==row['scores'][name]['score'][k]
                c[k]+=value
            c['crops']+=1
    for c in met.values():
        assert c['crops']==18
        c['cpWER']=c['errors']/c['length']
    images=read_jsonl(METHOD/'arraydps/source_images.jsonl')
    matched={}
    for n in (4,7):
        g={k:[r for r in images if r['channels']==n and r['target']=='early_plus_late' and r['method']==k] for k in ('mixture','iva_fcp','posterior400')}
        for k,rows in g.items():
            assert len(rows)==13 and {(x['crop'],x['slot']) for x in rows}=={(x['crop'],x['slot']) for x in g['mixture']}
            matched[str(n)+'/'+k]={m:mean(r[m] for r in rows) for m in ('si_sdr','official_sdr','waveform_sdr')}
            for m,value in matched[str(n)+'/'+k].items():
                same(value,read(METHOD/'arraydps/summary.json')['source_images'][f'{n}/early_plus_late/{k}'][m])
    return dict(transcripts=met,full_reference_target_scores_dB=matched)


def main():
    result=dict(script_sha256=digest(__file__),sealed_release_sha256=digest('results/logs/method_reliability_delivery.json'),
                beyond=beyond(),phasecoder=phase(),arraydps=array())
    OUTPUT.mkdir(exist_ok=True,parents=True)
    dest=OUTPUT/'rescored.json'
    data=json.dumps(result,indent=2,ensure_ascii=False)+'\n'
    if dest.exists() and dest.read_text()!=data:raise ValueError('The rescored values changed')
    if not dest.exists():dest.write_text(data)
    print(dest)

if __name__=='__main__':main()
