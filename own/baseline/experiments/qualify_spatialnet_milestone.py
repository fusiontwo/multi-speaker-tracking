"""Paired real speech evaluation of the strongest development-tested Small milestone."""
from pathlib import Path
import json
import tempfile
from unittest.mock import patch
import time
import numpy as np
import pandas as pd
import torch
import soundfile as sf
from baselines.spatialnet.infer_milestone import load,extract
from evaluation import libricss_original_asr as native
from evaluation.io import digest,read_jsonl
from experiments.spatialnet_partial_cohort import ASSETS
from scripts.serial_experiments import save

OUT=Path('results/metrics/baseline_qualification/spatialnet')
CK=Path('results/metrics/spatialnet_full_source_recovery/milestone_2100.json')
OLD=Path('results/metrics/spatialnet_thousand_updates_libricss/all/utterances.jsonl')


def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.manual_seed(2026)
    raw={r['native_utterance_id']:r for r in read_jsonl(OLD)}
    inputs=native.original_inputs('test')
    chosen=[]
    for sess in sorted({x['session'] for x in inputs}):
        group=[v for v in inputs if v['session']==sess]
        chosen.extend(group[int(len(group)*q)] for q in (.125,.375,.625,.875))
    assert len({x['utterance_id'] for x in chosen})==216
    cfg=json.loads(Path('results/metrics/libricss_original_asr_dev/summary.json').read_text())['corrected_dev_min']
    grid=[(cfg['lmwt'],cfg['word_insertion_penalty'])]
    plan=dict(weights=digest(CK),raw_hash=digest(OLD),grid=[list(x) for x in grid],input_ids=[r['utterance_id'] for r in chosen],
              selection='Fixed fractional ordinal positions in each of 54 held-out recordings, four per recording. Already studied test split. Both streams decoded; energetic stream chosen without reference, best stream selected with transcript. Original utterance boundaries are oracle.',code=digest(__file__))
    path=OUT/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Changed qualification protocol')
    save(path,plan)
    model,proof=load(CK,'cuda'); rows=[]
    for start in range(0,len(chosen),32):
        part=chosen[start:start+32];out=OUT/f'batch_{start:03}.json'
        if out.exists():
            j=json.loads(out.read_text());assert j['protocol']==digest(path);rows.extend(j['rows']);continue
        streams={}; energy={};begin=time.perf_counter()
        for r in part:
            key=r['utterance_id']
            if digest(r['path'])!=r['audio_sha256']:raise ValueError('Input changed')
            w,sr=sf.read(r['path'],dtype='float32',always_2d=True);y,_=extract(model,w,sr,'cuda')
            if start==0 and r==part[0]:
                for k in range(2):sf.write(OUT/f'example_{k}.wav',y[k],sr,subtype='FLOAT')
            energy[key]=int(np.argmax(np.sum(np.square(y,dtype=np.float64),axis=1)))
            for k in range(2):streams[f'{key}_{k}']=y[k]
        sep=time.perf_counter()-begin
        with tempfile.TemporaryDirectory(dir=OUT) as tmp,patch.object(native,'GRID',grid):
            hyp,info=native.decode([dict(decode_id=k) for k in streams],ASSETS,Path(tmp)/'decode',device='cpu',provider=lambda r:streams[r['decode_id']])
        scored=native.score_grid(part,hyp,2)[0]['utterances'];group=[]
        for v in scored:
            k=v['utterance_id'];old=raw[k]
            assert old['reference_words']==v['reference_words']
            group.append(dict(uid=k,parent=old['leakage_group'],group=old['session'],source_seen_in_dev=old['source_seen_in_dev'],
                words=v['reference_words'],raw=old['raw_errors'],earlier_1000=old['word_errors'],best_stream=v['word_errors'],
                energetic_stream=v['stream_errors'][energy[k]],energy_slot=energy[k],stream_edits=v['stream_errors'],
                hypotheses=[hyp[0]['hypotheses'][k+'_'+str(i)] for i in range(2)]))
        rows.extend(group);save(out,dict(protocol=digest(path),rows=group,separator_s=sep,stage_s=time.perf_counter()-begin,asr=info))
        print(start,len(rows),flush=True)
    df=pd.DataFrame(rows);df.to_csv(OUT/'test.csv',index=False)
    result={}
    for name,g in [('paired',df),('source_disjoint',df[~df.source_seen_in_dev])]:
        scores={k:float(g[k].sum()/g.words.sum()) for k in ('raw','earlier_1000','best_stream','energetic_stream')}
        pairs=g.groupby('parent')[['raw','best_stream','energetic_stream','words']].sum().to_numpy()
        rnd=np.random.default_rng(2026).integers(len(pairs),size=(4000,len(pairs)));b=pairs[rnd].sum(1)
        result[name]=dict(n=len(g),parents=len(pairs),words=int(g.words.sum()),WER=scores,
            gain_vs_raw_CI={k:np.quantile((b[:,0]-b[:,i])/b[:,-1],[.025,.975]).tolist() for i,k in [(1,'best_stream'),(2,'energetic_stream')]})
    save(OUT/'summary.json',dict(results=result,protocol=digest(path),test_sha256=digest(OUT/'test.csv'),weight=proof['checkpoint_sha256']))


if __name__=='__main__':main()
