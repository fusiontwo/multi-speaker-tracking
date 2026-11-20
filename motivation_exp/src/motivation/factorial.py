"""VAD × speaker oracle intervention using the same WPE+GSS+ASR backend."""
import json
import time
import numpy as np
import soundfile as sf
from .common import ROOT,dump,provenance
from .models import Models,gss_extract
from .metrics import cpwer,diarization_metrics

def union(intervals):
    merged=[]
    for s in sorted(intervals,key=lambda v:v['start']):
        if merged and s['start']<=merged[-1]['end']:merged[-1]['end']=max(merged[-1]['end'],s['end'])
        else:merged.append(dict(start=s['start'],end=s['end']))
    return merged

def split(segments):
    out=[]
    for s in segments:
        for t in np.arange(s['start'],s['end'],12.):
            if min(t+12,s['end'])-t>=.2:out.append(dict(s,start=float(t),end=float(min(t+12,s['end']))))
    return out

def main():
    model=Models();scenes=json.loads((ROOT/'data/icsi/scenes.json').read_text())
    for scene in scenes:
        base=json.loads((ROOT/'results/real'/f'{scene["id"]}_baseline.json').read_text())
        x,sr=sf.read(scene['audio'],dtype='float32',always_2d=True)
        for cell in ['pred_pred','oracle_vad','oracle_speaker','oracle_both']:
            dest=ROOT/'results/factorial'/f'{scene["id"]}_{cell}.json'
            if dest.exists():continue
            t0=time.perf_counter()
            if cell=='pred_pred':diar=base['diar'];dt=base['diar_seconds']
            elif cell=='oracle_vad':diar,_,dt=model.diarize(x[:,0],union(scene['segments']))
            elif cell=='oracle_speaker':
                diar=[];dt=0.
                for s in scene['segments']:
                    for v in base['vad']:
                        a=max(s['start'],v['start']);b=min(s['end'],v['end'])
                        if b-a>=.2:diar.append(dict(start=a,end=b,speaker=s['speaker']))
            else:diar=scene['segments'];dt=0.
            diar=split(diar);words=[];times=[]
            for s in diar:
                y,c=gss_extract(x,diar,s['speaker'],s['start'],s['end'],wpe=True)
                r=model.transcribe(y)
                for w in r['words']:w['start']+=s['start'];w['end']+=s['start'];w['speaker']=s['speaker']
                words.extend(r['words']);times.append(c+r['seconds'])
            result=dict(scene=scene['id'],cell=cell,provenance=provenance({'cell':cell,'wpe':True,'context':10,'bss_iterations':20}),
                cpwer=cpwer(scene['segments'],words),diar=diar,diar_metrics=diarization_metrics(scene['segments'],diar,scene['duration']),
                words=words,backend_seconds=sum(times),diar_seconds=dt,action_seconds=times,wall_seconds=time.perf_counter()-t0)
            dump(dest,result);print(scene['id'],cell,result['cpwer']['cpwer'],flush=True)

if __name__=='__main__':main()
