"""Rescore frozen real-data emissions. SpatialNet alone requires fresh separated PCM and ASR batches."""
import argparse
from collections import Counter
from itertools import permutations
import json
from pathlib import Path
from experiments.independent_paths import AUDIT
import numpy as np
from rapidfuzz.distance import Levenshtein
from evaluation.io import digest,read_jsonl
from evaluation.metrics import diarization

M=Path('results/metrics');OUT=AUDIT
def read(path):return json.loads(path.read_text())

def meetings():
    from experiments.mca_rttm_error_audit import scored_tokens,duplicate_pairs
    import pandas as pd
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='notsofar' and s['split']=='test'}
    mca=[]
    for sid in read(M/'paper_qualification/mca/cohort.json')['order']:
        folder=M/'baseline_qualification/mca_spatial_repair'/sid/'rttm_asr'
        plan=read(folder/'protocol.json');base=read(folder/'summary.json')
        assert digest(folder/'estimated.rttm')==plan['rttm']
        truth=pd.DataFrame(read(Path(sessions[sid]['utterances'][0]['annotation_source'])))
        truth['session_id']=sid+'_'+plan['recording']
        bounds=[]
        for name in ('raw','separated'):
            arc=folder/name
            assert digest(arc/'words.jsonl')==base[name]['words']
            inp=read_jsonl(arc/'inputs.jsonl')
            bounds.append([(r['speaker'],r['start_sample'],r['end_sample']) for r in inp])
            counts,tokens,assignment=scored_tokens(arc,truth,base[name])
            mca.append(dict(session=sid,stage=name,words=base[name]['reference_words'],edits=dict(counts),duplicate_pairs=len(duplicate_pairs(tokens)),rttm_sha256=plan['rttm'],recognizer=plan['recognizer'],crop_count=len(inp)))
        assert bounds[0]==bounds[1]
    beyond=[]
    for sid,s in sessions.items():
        folder=M/'baseline_qualification/beyond_der/test'/sid
        p=read(folder/'prediction.json')
        assert p['threshold']==.25
        with np.load(folder/'posterior.npz') as z:
            count=int(z['count']);extent=float(z['length'])
            turns=[]
            for i,col in enumerate(z['probs'][:,:count].T):
                edges=np.diff(np.pad((col>.25).astype('int8'),1))
                for lo,hi in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1),strict=True):
                    turns.append(dict(speaker=f'spk{i}',start=min(extent,lo*.01),end=min(extent,hi*.01)))
        score=diarization(s['utterances'],turns,s['uem'])
        beyond.append(dict(session=sid,count=count,**{k:score[k] for k in ('reference_speaker_seconds','miss_seconds','false_alarm_seconds','confusion_seconds','reference_count','JER')}))
    array=[]
    for f in sorted((M/'four_model_validation/arraydps').glob('case_*/score.json')):
        d=read(f);ref=[s.split() for s in d['ref'].values()]
        for name in ('raw','oracle'):
            h=[s.split() for s in d['scores'][name]['hyp'].values()]
            n=max(len(ref),len(h));r=ref+[[]]*(n-len(ref));h+=[[]]*(n-len(h))
            cost=min(sum(Levenshtein.distance(t,h[i]) for t,i in zip(r,p,strict=True)) for p in permutations(range(n)))
            assert cost==d['scores'][name]['score']['errors']
            array.append(dict(dataset=d['dataset'],id=d['case'],group=d['group'],name=name,reference_words=sum(map(len,ref)),errors=cost))
    (OUT/'real_rescores.json').write_text(json.dumps(dict(beyond=beyond,mca=mca,array=array),indent=2))

def spatial():
    inputs=read_jsonl(M/'libricss_original_asr_test/inputs.jsonl')
    raw={r['utterance_id']:r for r in read_jsonl(M/'libricss_original_asr_test/predictions.jsonl')}
    lock=read(M/'paper_qualification/spatialnet/test_complete.json')
    rows=[];seen=set()
    for i in range(0,len(inputs),112):
        path=OUT/'spatialnet'/f'{i:04}.json'
        batch=read(path)
        old=M/'paper_qualification/spatialnet/test/10000'/path.name
        assert digest(old)==lock['files'][str(old)] and read(old)['rows']==batch['rows']
        for x,r in zip(inputs[i:i+112],batch['rows'],strict=True):
            uid=x['utterance_id'];ref=x['reference'];idx=int(np.argmax(r['energy']))
            assert uid not in seen and r['uid']==uid and r['slot']==idx and r['source_sha256']==x['audio_sha256']
            seen.add(uid);hs=r['hypotheses']
            edits={}
            for k,hyp in [('raw',raw[uid]['hypothesis']),('selected',hs[idx]),('oracle',min(hs,key=lambda h:Levenshtein.distance(ref,h)))]:
                ops=Counter(op.tag for op in Levenshtein.editops(ref,hyp))
                edits[k]=[ops[key] for key in ('insert','delete','replace')]
            rows.append((len(ref),edits))
    assert len(seen)==4479
    w=sum(r[0] for r in rows)
    (OUT/'spatial_test.json').write_text(json.dumps(dict(utterances=len(rows),words=w,
        batch_files={p.name:digest(p) for p in sorted((OUT/'spatialnet').glob('*.json'))},
        metrics={k:dict(zip(('I','D','S'),map(int,np.sum([r[1][k] for r in rows],axis=0)))) for k in rows[0][1]}),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['meetings','spatial']);a=p.parse_args()
    (meetings if a.stage=='meetings' else spatial)()
