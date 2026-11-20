"""Full-input inference with global IDs; paired raw/GSS uses identical predicted intervals."""
import argparse,json,resource,sys,time
from pathlib import Path
import numpy as np
import soundfile as sf
R=Path(__file__).resolve().parents[1];B=R.parents[1];sys.path.insert(0,str(B/'src'))
from motivation.models import Models,gss_extract
from motivation.real import assign_words,match_words
from motivation.metrics import errors,diarization_metrics,vad_metrics,cpwer,activity

def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2))

def score(scene,diar,words):
    refs=scene['segments'];duration=scene['duration'];dm=diarization_metrics(refs,diar,duration);texts=match_words(refs,words,dm['mapping'])
    ar,rs=activity(refs,duration);ah,hs=activity(diar,duration);rows=[]
    for u in refs:
        a=max(0,int(u['start']*100));b=min(ah.shape[1],int(np.ceil(u['end']*100)))
        cov=float(ah[:,a:b].any(0).mean()) if b>a else 0
        own=[j for j,h in enumerate(hs) if dm['mapping'].get(h)==u['speaker']]
        speaker_cov=float(ah[own,a:b].any(0).mean()) if own and b>a else 0
        rows.append(dict(**u,coverage=cov,speaker_coverage=speaker_cov,hypothesis=texts[u['id']],**errors(u['text'],texts[u['id']])) )
    # Utterance matching is diagnostic; corpus cpWER includes ALL hypothesis words/insertions.
    return dict(diar_metrics=dm,rows=rows,cpwer=cpwer(refs,words),vad=vad_metrics(refs,diar,duration),
        reference_boundary_count=sum(s.get('boundary_clipped',False) for s in refs),
        boundary_policy='Full contiguous input and all reference segments retained; clipped boundary transcripts have uncertain word timing.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--scenes',default=str(R/'data/natural_scenes.json'));p.add_argument('--variants',default='single_full,raw_segments,gss_all');a=p.parse_args()
    scenes=json.loads(Path(a.scenes).read_text());scenes=scenes if isinstance(scenes,list) else [scenes]
    t=time.perf_counter();model=Models(diarize=False);load_seconds=time.perf_counter()-t
    for scene in scenes:
        x,sr=sf.read(scene['audio'],dtype='float32',always_2d=True);assert sr==16000
        dd=json.loads((R/f'results/diarization/{scene["id"]}.json').read_text());diar=dd['diar']
        segments=[]
        for i,d in enumerate(diar):
            for j,start in enumerate(np.arange(max(0,d['start']),min(scene['duration'],d['end']),20)):
                segments.append(dict(start=float(start),end=float(min(start+20,d['end'],scene['duration'])),speaker=d['speaker'],parent=i,index=len(segments)))
        for variant in a.variants.split(','):
            folder=R/'results/baselines';folder.mkdir(exist_ok=True);dest=folder/f'{scene["id"]}_{variant}.json'
            if dest.exists():continue
            trace=folder/f'{scene["id"]}_{variant}.jsonl';words=[];rows=[];total_start=time.perf_counter()
            if variant=='single_full':
                rec=model.transcribe(x[:,0],vad=True,no_repeat_ngram_size=3)
                words=assign_words(rec['words'],diar);rows=[dict(asr=rec,enhance_seconds=0)]
            else:
                cached=[json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
                for row in cached:rows.append(row);words.extend(row['asr']['words'])
                with trace.open('a',buffering=1) as f:
                    for seg in segments[len(cached):]:
                        t=time.perf_counter();start,end=seg['start'],seg['end'];lo,hi=int(start*16000),int(end*16000)
                        cost=0.;error=None;chosen=None
                        try:
                            if variant=='raw_segments':y=x[lo:hi,0];chosen=[0]
                            else:
                                if variant in ['gss_all','gss_wpe_all']:chosen=list(range(x.shape[1]))
                                elif variant=='gss_fixed4':chosen=np.linspace(0,x.shape[1]-1,4,dtype=int).tolist()
                                elif variant=='gss_fixed8':chosen=np.linspace(0,x.shape[1]-1,8,dtype=int).tolist()
                                elif variant=='gss_energy4':chosen=np.argsort(np.mean(x[lo:hi]**2,axis=0))[-4:].tolist()
                                else:raise ValueError(variant)
                                y,cost=gss_extract(x[:,chosen],diar,seg['speaker'],start,end,context=10,iterations=20,wpe=variant=='gss_wpe_all')
                            rec=model.transcribe(y,no_repeat_ngram_size=3,max_new_tokens=160) if len(y)>=1600 else dict(text='',words=[],seconds=0,avg_logprob=-10,no_speech_prob=1)
                        except Exception as exc:
                            error=f'{type(exc).__name__}: {exc}';rec=dict(text='',words=[],seconds=0,avg_logprob=-10,no_speech_prob=1)
                        for w in rec['words']:w.update(start=w['start']+start,end=w['end']+start,speaker=seg['speaker'])
                        row=dict(**seg,asr=rec,enhance_seconds=cost,wall_seconds=time.perf_counter()-t,channels=chosen,error=error)
                        rows.append(row);words.extend(rec['words']);f.write(json.dumps(row)+'\n')
                        if seg['index']%50==0:print(scene['id'],variant,seg['index'],len(segments),flush=True)
            total_cost=dd['seconds']+sum(r['asr']['seconds']+r['enhance_seconds'] for r in rows)
            result=dict(scene=scene['id'],variant=variant,input_audio=scene['audio'],channel_count=x.shape[1],diar=diar,words=words,
                segments=rows,baseline_seconds=total_cost,rtf=total_cost/scene['duration'],wall_this_invocation=time.perf_counter()-total_start,
                model_load_seconds=load_seconds,peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                segmentation='global diarizer, max20s internal ASR chunks; persistent global speaker labels',
                model='Systran/faster-whisper-large-v3-turbo local snapshot',gss='desh2608/gss cACGMM 20+1, MVDR',wpe=variant=='gss_wpe_all',**score(scene,diar,words))
            dump(dest,result);print('BASELINE_COMPLETE',variant,result['cpwer']['cpwer'],total_cost,flush=True)

if __name__=='__main__':main()
