"""Change only physical target direction. Partition single-target projection residual by activity."""
import csv
import json
from pathlib import Path
from experiments.independent_paths import AUDIT
import numpy as np
from scipy import signal
import soundfile as sf
import torch
from evaluation.io import digest,read_jsonl
from evaluation.metrics import si_sdr
from evaluation.locata import table
from experiments.locata_recovery_analysis import shifted,estoi
from experiments.four_patse_transfer import extraction,PILOT, COHORT
from experiments.patse_target_validation import OUT as TRAIN, PLAN, SCRATCH
from baselines.patse.training import configure
from baselines.patse.supervised_inference import load_supervised

OUT=AUDIT/'patse.json'

def residual(y,a,silent):
    y=y.astype(float)-y.mean();a=a.astype(float)-a.mean()
    target=y*(y@a)/(y@y)
    err=a-target
    return {key:float((err[mask]@err[mask])/(target@target)) for key,mask in [('active',~silent),('silent',silent)]}

def main():
    torch.set_num_threads(2);configure(2026)
    info=json.loads((TRAIN/'selected.json').read_text());weight=Path(info['weight']);assert digest(weight)==info['sha256']
    model,_=load_supervised(weight,'cuda');rows=[];real=[]
    plan=json.loads(PLAN.read_text())
    for sid in plan['rooms']['test']:
        room = json.loads((TRAIN / (sid + '_render.json')).read_text())
        tags = [sid, sid + '_single'] if len(room['positions']) == 2 else [sid]
        for tag in tags:
            p = SCRATCH / (tag + '.npz')
            if not p.is_file():
                raise FileNotFoundError(f'Missing registered PATSE evaluation input: {p}')
            meta=json.loads((TRAIN/(tag+'_render.json')).read_text())
            with np.load(p) as data:
                assert str(data['plan'])==digest(PLAN)
                x,y,silent=data['x'],data['y'],data['m'].astype(bool)
            assert np.max(np.abs(y[silent]),initial=0)<2e-5
            out=extraction(model,x,meta['microphones'],meta['positions'])
            for i,v in enumerate(out):
                cross=[si_sdr(r,v) for r in y]
                row=dict(room=sid,count=len(y),index=i,cross=cross,raw=si_sdr(y[i],x[0]),correct=int(np.argmax(cross))==i)
                if len(y)==1:
                    row['raw_residual']=residual(y[0],x[0],silent[0])
                    row['output_residual']=residual(y[0],v,silent[0])
                    # The lag sweep diagnoses a common clock offset; does not modify the metric.
                    corr=signal.correlate(v,y[0],mode='full',method='fft')
                    row['lag_samples_within_5ms']=int(np.argmax(abs(corr[len(v)-81:len(v)+80]))-80)
                rows.append(row)
    pilot={(r['session'],r['speaker']):r for r in csv.DictReader(PILOT.open())}
    s=next(v for v in read_jsonl(COHORT) if v['split'] in ('test','eval')) if any(v['split'] in ('test','eval') for v in read_jsonl(COHORT)) else read_jsonl(COHORT)[0]
    path=Path(s['recordings'][0]['audio_paths'][0]); assert digest(path)==s['audio_sha256']
    x,sr=sf.read(path,always_2d=True,dtype='float32');assert sr==48000
    geo=table(path.parent/'position_array_benchmark2.txt')[[f'mic{i}_{a}' for i in range(1,5) for a in 'xyz']].iloc[0].to_numpy().reshape(4,3)
    pos=sorted(path.parent.glob('position_source_*.txt'))
    out=extraction(model,signal.resample_poly(x[:,:4],1,3,axis=0).T,geo,[table(p)[list('xyz')].iloc[0].to_numpy() for p in pos])
    for k,p in enumerate(pos):
        who=p.stem.removeprefix('position_source_');r=pilot[s['session'],who];dry,rate=sf.read(path.parent/f'audio_source_{who}.wav');assert rate==48000
        raw=float(r['raw']);dry=shifted(dry,int(r['delay_samples']))
        val=estoi(dry,signal.resample_poly(out[k],1,2))
        real.append(dict(session=s['session'],speaker=who,raw_estoi_archived=raw,replayed_estoi=val))
    OUT.write_text(json.dumps(dict(weight=digest(weight),rooms=rows,locata=real),indent=2))
if __name__=='__main__':main()
