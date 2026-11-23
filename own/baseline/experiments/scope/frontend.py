"""Frozen Community-1 on audio available at each deadline, matched to immutable past."""
from time import perf_counter
from scipy.optimize import linear_sum_assignment
import torch
from .common import *

def align(source, past, used, prefix):
    keys=sorted({t['speaker'] for t in source})
    ids=sorted({t['speaker'] for t in past})
    matrix=np.zeros((len(keys),len(ids)))
    for t in source:
        for h in past:
            dt=min(t['end'],h['end'])-max(t['start'],h['start'])
            if dt>0:matrix[keys.index(t['speaker']),ids.index(h['speaker'])]+=dt
    ix,jx=linear_sum_assignment(-matrix)
    match={keys[i]:ids[j] for i,j in zip(ix,jx) if matrix[i,j]>.10}
    for k in keys:
        if k not in match:
            j=0
            while f'{prefix}{j}' in used or f'{prefix}{j}' in match.values():j+=1
            match[k]=f'{prefix}{j}'
    return [dict(**(t|{'speaker':match[t['speaker']]})) for t in source]

def main():
    os.environ['PYANNOTE_METRICS_ENABLED']='0'
    from pyannote.audio import Pipeline
    torch.set_num_threads(2);torch.manual_seed(2026);np.random.seed(2026)
    pipe=Pipeline.from_pretrained(str(MODEL/'community1')).to(torch.device('cuda'))
    for s in read(ROOT/'protocol.json')['roster']:
        dest=ROOT/'frontend'/f"{s['session']}.json"
        if dest.exists():continue
        data=waves(s);past=[];rows=[]
        for i in range(COUNT):
            a=i*BLOCK;b=a+BLOCK;arms={}
            for arm in ARMS if i>=WARM else ('raw',):
                start=perf_counter()
                x=data[:b*SR,0].copy()
                if arm!='raw':x[a*SR:]=sf.read(SCRATCH/key(s,i)/(arm+'.wav'),dtype='float32')[0]
                result=pipe(dict(waveform=torch.from_numpy(x[None]),sample_rate=SR))
                spans=[dict(start=t.start,end=t.end,speaker=k) for t,_,k in result.speaker_diarization.itertracks(yield_label=True)]
                reference=past if arm=='raw' else past+arms['raw']['turns']
                # Past dominates the alignment for recurring identities. The current raw
                # estimate anchors otherwise arbitrary names for newly observed arm tracks.
                mapped=align(spans,reference,{z['speaker'] for z in reference},'S' if arm=='raw' else f'N{i}_')
                turns=sorted([dict(start=max(a,t['start']),end=min(b,t['end']),speaker=t['speaker']) for t in mapped
                              if min(b,t['end'])>max(a,t['start'])],key=lambda t:(t['start'],t['end'],t['speaker']))
                torch.cuda.synchronize()
                arms[arm]=dict(turns=turns,seconds=perf_counter()-start)
                if arm=='raw':
                    feat_start=perf_counter(); embeddings=[]
                    for t in turns:
                        z=x[round(t['start']*SR):round(t['end']*SR)]
                        if len(z)<.25*SR:embeddings.append(None);continue
                        z=np.pad(z,(0,max(0,SR-len(z))))
                        with torch.inference_mode():v=pipe._embedding(torch.from_numpy(z.copy()[None,None]))
                        embeddings.append(norm(v[0]).tolist() if np.isfinite(v).all() else None)
                    torch.cuda.synchronize()
                    arms[arm].update(embeddings=embeddings,feat_seconds=perf_counter()-feat_start)
            past+=arms['raw']['turns'];rows.append(arms)
        save(dest,rows);print('diar',s['session'],flush=True)
if __name__=='__main__':main()
