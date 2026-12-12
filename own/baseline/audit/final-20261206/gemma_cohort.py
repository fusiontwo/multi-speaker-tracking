"""Measure the information in the archived native 6M head across the actual T1 training cohort."""
from collections import Counter
import json
from pathlib import Path
import random
import time
import numpy as np

here=Path(__file__).resolve().parent
data=here.parents[1]/'.artifacts/outputs/phasecoder-llm-20261202/data'
start=time.monotonic()
result={}
for split in ('train','val'):
    index=json.loads((data/f'index-{split}.json').read_bytes())
    scenes={s['id']:s for s in map(json.loads,(data/f'specs-{split}.jsonl').read_bytes().splitlines())}
    pool=[(sid,i) for sid,s in scenes.items() for i,q in enumerate(s['qa']) if q['task']=='T1']
    cohort=random.Random(20261202).sample(pool,2500) if split=='train' else pool
    native=np.load(data/f'enc-{split}.npy',mmap_mode='r')
    groups={label:Counter() for label in ('azimuth','distance','elevation')}
    errors={name:[] for name in groups}
    for sid,_ in cohort:
        s=scenes[sid];entry=index[sid]
        k,o=entry['K'],entry['offset']
        t=np.arange(k)*2560
        outputs=native[o:o+k]
        for src in s['sources']:
            if src['dropped']:continue
            mask=(t>=src['start']) & (t+4000<=min(src['start']+src['n'],s['n_samples']))
            for other in s['sources']:
                if other is not src and not other['dropped']:
                    mask &= (t+4000<=other['start'])|(t>=other['start']+other['n'])
            if not mask.any():continue
            a,di,el=outputs[mask].T
            a=a.astype(int);di=di.astype(int);el=el.astype(int)
            az_error=np.abs(((10*a-180-src['az']+180)%360)-180)
            dist_error=np.abs(.1+di*(6.-.1)/11-src['dist'])
            el_error=np.abs(-90+el*(180./16)-src['elev'])
            for name,ids,abstain,err,nearest in (
                ('azimuth',a,37,az_error,(10*a-180)%360==(round(src['az']/10)*10)%360),
                ('distance',di,12,dist_error,di==np.abs(np.linspace(.1,6.,12)-src['dist']).argmin()),
                ('elevation',el,17,el_error,el==np.abs(np.linspace(-90,90,17)-src['elev']).argmin())):
                g=groups[name]
                emitted=ids!=abstain
                hitt=emitted & nearest
                g.update(sources=1,windows=len(ids),emitted=int(emitted.sum()),correct_grid=int(hitt.sum()),
                         majority_grid_all=int(2*hitt.sum()>len(ids)),without_output=int(not emitted.any()))
                if name=='azimuth':
                    good=(err<=10)&emitted
                    g.update(within10=int(good.sum()),majority_within10_all=int(2*good.sum()>len(ids)))
                    if emitted.any():
                        counts=np.bincount((ids[emitted]*10-180)%360,minlength=360)
                        modes=np.flatnonzero(counts==max(counts))
                        g['unique_mode_within10']+=int(len(modes)==1 and abs((modes[0]-src['az']+180)%360-180)<=10)
                errors[name].extend(err[emitted].tolist())
    result[split]=dict(cohort=len(cohort),unique_scenes=len(set(k for k,i in cohort)),heads={
        name:dict(**g,coverage=g['emitted']/g['windows'],conditional_mae=float(np.mean(errors[name])),
                  all_frame_grid_accuracy=g['correct_grid']/g['windows']) for name,g in groups.items()})
result.update(seconds=time.monotonic()-start,source_window='250 ms complete, single non-dropped source interval; includes pauses inside utterance',scope='archived encoder hard outputs; latent token may retain information missed by readout; no test access')
(here/'gemma-cohort.json').write_text(json.dumps(result,indent=1))
