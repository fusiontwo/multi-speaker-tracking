"""Isolate missing history of the extra microphones while retaining every available core pair."""
from decimal import Decimal, ROUND_CEILING
import time
import json
from collections import defaultdict

import numpy as np
import pandas as pd
from common.data_adapters.audio_features import Array, circular, distance, load, notsofar
from study import KEY, ROOT, csv, dump, out

dst = out(14)
folder = dst / 'retained_core_traces'
folder.mkdir(exist_ok=True)
gate = pd.read_csv(dst/'causal_policy_predictions.csv').query("policy=='unbuffered'")
targets = pd.read_csv(ROOT/'manifests/S/evaluation.csv').merge(gate[KEY+['trigger']],on=KEY,validate='one_to_one')
references = pd.read_csv(ROOT/'manifests/S/enrollment.csv')
assert len(targets)==616
rate, hop, window = 16000, 256, 512
full_engine = notsofar()
all_pairs = list(zip(full_engine.i,full_engine.j))
def num_frames(samples):
    return max(1,1+(samples-window)//hop)

def bench(operation):
    wall,cpu=[],[]
    for _ in range(3):
        w,c=time.perf_counter(),time.process_time()
        result=operation()
        wall.append(1000*(time.perf_counter()-w))
        cpu.append(1000*(time.process_time()-c))
    return result,float(np.median(wall)),float(np.median(cpu))

for meeting,group in targets.groupby('meeting_id'):
    path=folder/(meeting+'.csv')
    if path.exists():
        continue
    masks=pd.read_csv(out(13)/'notsofar_masks'/(meeting+'.csv'))
    core=list(map(int,masks.query("k==4 and strategy=='distributed'").iloc[0]['mask'].split()))
    extra=sorted(set(range(7))-set(core))
    core_engine=Array(full_engine.xy[core])
    core_pairs=np.array([all_pairs.index((core[i], core[j])) for i,j in zip(core_engine.i,core_engine.j)])
    extra_pairs=np.ones(len(all_pairs),dtype=bool)
    extra_pairs[core_pairs]=False
    enroll=defaultdict(list)
    for row in references[references.meeting_id.eq(meeting)].itertuples():
        wave=load([ROOT/'data'/f for f in json.loads(row.channels)],row.start_time,row.end_time)
        enroll[row.speaker].append(full_engine(wave))
    centers={speaker:circular(values) for speaker,values in enroll.items()}
    def identify(angle):
        return min(centers,key=lambda s:distance(angle,centers[s]))
    traces=pd.read_csv(dst/'causal_channel_traces'/(meeting+'.csv')).set_index('utterance_id')
    rows=[]
    checked=False
    for row in group.itertuples():
        trace=traces.loc[row.utterance_id]
        result=dict(meeting_id=meeting,utterance_id=row.utterance_id,trigger=row.trigger,
                    fixed4=trace.fixed4,fixed6=trace.fixed6,fixed7=trace.fixed7)
        if not row.trigger:
            rows.append(result)
            continue
        paths=[ROOT/'data'/f for f in json.loads(row.channels)]
        start=(Decimal(str(row.start_time))*rate).to_integral_value(rounding=ROUND_CEILING)/rate
        end=Decimal(str(row.end_time))
        first_hop=int(np.ceil(round(trace.switch_offset_s*rate)/hop))*hop
        def observe_extra(first_sample):
            # This path opens the extra three recordings only from the first eligible FFT frame.
            wave=load([paths[k] for k in core],start,end)
            total=num_frames(len(wave))
            observed=0
            phat=np.zeros((len(all_pairs),len(full_engine.freq)),dtype=np.complex64)
            phat[core_pairs]=core_engine.phat(wave)
            if len(wave)-first_sample>=window:
                added=load([paths[k] for k in extra],start+Decimal(first_sample)/rate,end)
                suffix=np.empty((len(added),7),dtype=np.float32)
                suffix[:,core]=wave[first_sample:];suffix[:,extra]=added
                observed=num_frames(len(suffix))
                phat[extra_pairs]=full_engine.phat(suffix)[extra_pairs]*(observed/total)
            angle=int(full_engine.spectrum(phat).argmax())
            return identify(angle),angle,total,observed,phat
        if not checked:
            # Access to all channel history must recover the ordinary seven-channel SRP spectrum.
            control_wave=load(paths,start,end)
            np.testing.assert_allclose(observe_extra(0)[-1],full_engine.phat(control_wave),rtol=1e-5,atol=2e-6)
            checked=True
        for mode,first in [('retained4',first_hop),('matched_buffer',0)]:
            (speaker,angle,total,observed,_),wall,cpu=bench(lambda:observe_extra(first))
            result.update({mode:speaker,mode+'_angle':angle,mode+'_wall_ms':wall,mode+'_cpu_ms':cpu,
                           mode+'_extra_frames':observed})
        assert result['matched_buffer']==trace.fixed7
        result.update(full_frames=total,aligned_start_samples=first_hop,suffix_only=trace.suffix7 if trace.can_switch else trace.fixed4)
        rows.append(result)
    csv(pd.DataFrame(rows),path)
    print(meeting,len(rows),sum(r['trigger'] for r in rows),flush=True)
dump(dict(trigger_source='same existing dev-frozen pilot and 394 held-out requests',
          frame_samples=window,hop=hop,core_pairs=6,extra_pairs=15,estimator='sum observed PHAT over original aligned frame-pairs; common denominator total frame count',
          gate_cost='same original pilot for both arms',timing='matched warmed three-repeat CPU and wall with WAV reads; conditional on triggered cases; includes reconstruction of common four-channel contribution for both arms',
          design='the only evidence removed in retained4 versus matched_buffer is early three-channel and cross-channel pair history; no pre-activation extra-channel samples are opened'),dst/'retained_core_ready.json')
