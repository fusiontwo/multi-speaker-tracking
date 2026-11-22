"""Project device-level inference work from the measured roster and the first paired recordings."""
from pathlib import Path
import json

from evaluation.io import digest
from scripts.serial_experiments import save


M=Path('results/metrics')
SC=M/'notsofar_challenge_sc_nsd/test'
DEST=M/'notsofar_device_adaptation/first_pair_inference_cost.json'


def read(p):
    return json.loads(p.read_text())


def main():
    roster=SC/'completion.json';all_inputs=read(roster)['receipts']
    oracle=M/'notsofar_adapted_separation/test/scores_first_pair/summary.json'
    initial=read(oracle)['receipts']
    if len(all_inputs)!=160 or len(initial)!=2:raise ValueError('Unexpected source cohort')
    spans={};sources={}
    for key,sha in all_inputs.items():
        rec=SC/key/'complete.json';d=read(rec)
        meta=SC/key/'frontend_metadata.json'
        if digest(rec)!=sha or digest(meta)!=d['files'][meta.name]:
            raise ValueError('Changed physical device or enrollment')
        spans[key]=dict(source_s=d['source_seconds'],estimated_slots=len(read(meta)['speakers']))
    obs=[]
    for key in initial:
        wp=M/'notsofar_native_whisper/test'/key/'complete.json'
        sp=M/'notsofar_challenge_nsd_spatial/test'/key/'complete.json'
        ep=M/'notsofar_adapted_separation/test'/key/'complete.json'
        w,s,e=map(read,(wp,sp,ep))
        if digest(ep)!=initial[key] or e['streams']!=spans[key]['estimated_slots']:
            raise ValueError('Different model streams')
        if not w['source_seconds']==s['source_seconds']==e['source_seconds']==spans[key]['source_s']:
            raise ValueError('Different source clock')
        obs.append(dict(key=key,source_s=w['source_seconds'],streams=e['streams'],raw_whisper=w['seconds'],
            spatial=s['spatial_seconds']+s['interleave_verify_seconds'],separation=e['separator_seconds'],stream_whisper=sum(e['ASR_stream_seconds'])))
        sources.update({str(p):digest(p) for p in (wp,sp,ep)})
    rows=[]
    rest=[v for k,v in spans.items() if k not in initial]
    for stage in ('raw_whisper','spatial','separation','stream_whisper'):
        streamwise=stage=='stream_whisper'
        observed=sum(r[stage] for r in obs)
        denom=sum(r['source_s']*(r['streams'] if streamwise else 1) for r in obs)
        work=sum(r['source_s']*(r['estimated_slots'] if streamwise else 1) for r in rest)
        rates=[r[stage]/(r['source_s']*(r['streams'] if streamwise else 1)) for r in obs]
        rows.append(dict(stage=stage,sampled_seconds=observed,sampled_work_seconds=denom,remaining_work_seconds=work,
            work_unit='enrolled stream-seconds' if streamwise else 'recording-seconds',
            projected_remaining_seconds=work*observed/denom,first_device_rates_range_s=[work*min(rates),work*max(rates)]))
    save(DEST,dict(devices=len(spans),meetings=len({k.split('/')[0] for k in spans}),first_pair=obs,
        total_source_hours=sum(v['source_s'] for v in spans.values())/3600,remaining_devices=len(rest),stages=rows,
        roster_sha256=digest(roster),first_pair_sha256=digest(oracle),sources=sources,code_sha256=digest(__file__),
        scope='Conditional workload estimate for 158 devices after the first paired meeting. Inference only. The two timing samples share the same speech, '
              'and throughput can change across conditions, utterance lengths and hardware contention. Range is sensitivity to the two observed rates, not a confidence interval. '
              'Per-stream ASR assumes all original estimated speakers qualify for adaptation. Handoffs, scoring, candidate synthesis, training, feature fusion, load and queue waits are excluded.'))


if __name__=='__main__':
    main()
