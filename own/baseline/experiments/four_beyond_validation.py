"""Freeze TA hybrid loss thresholds on NOTSOFAR development, then evaluate cached and fresh corpora."""
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from baselines.beyond_der.data import features
from baselines.beyond_der.losses import first_stop
from baselines.beyond_der.run import load_checkpoint
from baselines.beyond_der.train import select_recording
from evaluation.io import digest, read_jsonl, load_audio
from evaluation.intervals import by_speaker
from evaluation.metrics import diarization
from evaluation.locata import table
from experiments.qualify_beyond_activity import GRID, components, occupancy, tracks, MANIFEST
from scripts.serial_experiments import save

OUT=Path('results/metrics/four_model_validation/beyond')
OLD=Path('results/metrics/baseline_qualification/beyond_der')
WEIGHTS=Path('checkpoints/beyond_der_local_hybrid_alpha2/averaged.pt')

def fixed(path, obj):
    if path.exists() and json.loads(path.read_text())!=obj:raise ValueError(f'Changed {path}')
    save(path,obj)

def locata(folder):
    x,sr=sf.read(folder/'audio_array_benchmark2.wav',dtype='float32',always_2d=True)
    if sr!=48000 or x.shape[1]!=12:raise ValueError('Array mismatch')
    turns=[]
    for p in sorted(folder.glob('VAD_benchmark2_*.txt')):
        v=table(p).iloc[:,0].to_numpy()
        if len(v)!=len(x) or not np.isin(v,[0,1]).all():raise ValueError('Clock or VAD')
        edge=np.diff(np.r_[0,v,0].astype('i1'))
        turns.extend(dict(speaker=p.stem.split('benchmark2_')[-1],start=a/sr,end=b/sr) for a,b in zip(np.flatnonzero(edge==1),np.flatnonzero(edge==-1)))
    if not turns:raise ValueError('Missing source VAD')
    return resample_poly(x,1,3,axis=0),turns,[[0,len(x)/sr]]

def score(prob,count,duration,turns,uem,q):
    t=(np.arange(len(prob))+.5)*.01
    gt=by_speaker(turns,uem)
    ref=np.stack([occupancy(t,r) for r in gt.values()],axis=1)
    valid=occupancy(t,uem)
    acts=prob[:,:count]>q
    sums=np.zeros(4)
    for i in range(0,len(t),500):
        use=valid[i:i+500]
        sums+=components(acts[i:i+500][use],ref[i:i+500][use])
    fixed_map=components(acts[valid],ref[valid])
    pred=tracks(acts,duration)
    return dict(**diarization(turns,pred,uem),first_stop_count=count,
                confusion_session_frames=float(fixed_map[2]),confusion_5s_oracle_frames=float(sums[2]),
                reference_frames=float(sums[3]),clock_residual_s=abs(len(t)*.01-duration)),pred

def aggregate(rows):
    ref=sum(r['reference_speaker_seconds'] for r in rows)
    parts={key:sum(r[col] for r in rows)/ref for key,col in [('MI','miss_seconds'),('FA','false_alarm_seconds'),('CF','confusion_seconds')]}
    err=np.array([r['first_stop_count']-r['reference_count'] for r in rows])
    return dict(**parts,DER=sum(parts.values()),JER=sum(r['JER']*r['reference_count'] for r in rows)/sum(r['reference_count'] for r in rows),
        recordings=len(rows),first_stop_count_mae=float(abs(err).mean()),first_stop_count_bias=float(err.mean()),first_stop_count_exact=float((err==0).mean()),
        active_slot_count_mae=float(np.mean([abs(r['count_error']) for r in rows])),
        confusion_5s_oracle_fraction=sum(r['confusion_5s_oracle_frames'] for r in rows)/sum(r['reference_frames'] for r in rows),
        confusion_session_frame_fraction=sum(r['confusion_session_frames'] for r in rows)/sum(r['reference_frames'] for r in rows),
        max_clock_residual_s=max(r['clock_residual_s'] for r in rows))

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2);torch.manual_seed(2026);torch.backends.mha.set_fastpath_enabled(False)
    model,front,_=load_checkpoint(WEIGHTS,'cpu')
    roster={s['session']:s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar'}
    folders=sorted(p.parent for p in Path('data_external/locata').glob('**/benchmark2/audio_array_benchmark2.wav') if '/eval/' in str(p) and p.parents[2].name in {'task1','task2'})
    assert len(folders)==26
    dev=sorted(s for s in roster if roster[s]['split']=='dev');test=sorted(s for s in roster if roster[s]['split']=='test')
    assert len(dev)==36 and len(test)==129
    fixed(OUT/'protocol.json',dict(weights=digest(WEIGHTS),frontend='published local 23-mel mean downmix',code=digest(__file__),manifest=digest(MANIFEST),dev=dev,historical_test=test,
        independent_locata=[str(p) for p in folders],activity_grid=GRID,threshold_rule='lowest pooled 10ms frame Dev DER; ties nearest 0.5',
        static_locata='all eval task1/task2 benchmark2 native source-specific array VAD; downsample full array synchronously; no tuning on LOCATA',
        scoring='zero collar, overlap included, full session mapping; 5s remapping ground-truth diagnostic only; JER macro over reference speakers'))
    grid=np.zeros((len(GRID),4))
    result={};q=None
    for split,ids in [('dev',dev),('historical_test',test),('independent_locata',folders)]:
        rows=[];native=[]
        for i,key in enumerate(ids):
            sid=key if isinstance(key,str) else '_'.join(key.parts[-3:-1])
            dest=OUT/split/sid;dest.mkdir(parents=True,exist_ok=True)
            if split!='dev' and (dest/'score.json').exists():
                saved=json.loads((dest/'score.json').read_text());rows.append(saved['dev_fixed']);native.append(saved['native']);continue
            if split=='independent_locata':
                wave,turns,uem=locata(key)
            else:
                s=roster[key];wave,sr=load_audio(select_recording(s));assert sr==16000
                turns=s['utterances'];uem=s['uem']
            feat=features(wave,16000,front);dur=len(wave)/16000
            with torch.inference_mode():out=model(feat[None])
            prob=out['activity_logits'][0].sigmoid().numpy();count=first_stop(out['existence_logits'][0],.5)
            assert abs(len(prob)*.01-dur)<.0051
            if split=='dev':
                t=(np.arange(len(prob))+.5)*.01;valid=occupancy(t,uem)
                ref=np.stack([occupancy(t,v) for v in by_speaker(turns,uem).values()],axis=1)[valid]
                for j,th in enumerate(GRID):grid[j]+=components((prob[:,:count]>th)[valid],ref)
            else:
                row,pred=score(prob,count,dur,turns,uem,q);base,_=score(prob,count,dur,turns,uem,.5) if q!=.5 else (row,pred)
                save(dest/'prediction.json',dict(segments=pred,count=count,existence=out['existence_logits'][0].sigmoid().tolist(),threshold=q))
                save(dest/'score.json',dict(dev_fixed=row,native=base));rows.append(row);native.append(base)
            if i%10==0:print(split,i,flush=True)
        if split=='dev':
            rates=grid[:,:3].sum(1)/grid[:,3];j=min(range(len(GRID)),key=lambda k:(rates[k],abs(GRID[k]-.5)));q=GRID[j]
            fixed(OUT/'dev.json',dict(threshold=q,pooled_frame_der=list(rates),grid=GRID,meetings=len(ids)))
        else:
            result[split]=dict(dev_fixed=aggregate(rows),native=aggregate(native))
            save(OUT/'summary.json',result)
if __name__=='__main__':main()
