"""Recording-level word-error and compute policies on paired original-domain predictions."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from evaluation.io import digest, write_jsonl
from experiments.figures import plt, save
from experiments.replay_channel_quality import CONFIG, OUT
from experiments.replay_phase_calibration import ROOT


def take(order, costs, capacity):
    picked=[]
    for i in order:
        if costs[i]<=capacity:
            picked.append(i)
            capacity-=costs[i]
    return np.array(picked,dtype=int)


def knapsack(costs, gains, capacity):
    positive=np.flatnonzero(gains>0)
    values=np.zeros(capacity+1,dtype=np.int32)
    traces=[]
    for i in positive:
        cost=costs[i]
        trace=np.zeros(capacity+1,dtype=bool)
        if cost<=capacity:
            proposed=values[:-cost]+gains[i]
            trace[cost:]=proposed>values[cost:]
            values[cost:]=np.maximum(values[cost:],proposed)
        traces.append(np.packbits(trace,bitorder='little'))
    result=[]
    for i,t in zip(positive[::-1],traces[::-1]):
        if (int(t[capacity//8])>>(capacity%8)) & 1:
            result.append(int(i));capacity-=costs[i]
    return np.array(result,dtype=int)


def main():
    cfg=json.loads(CONFIG.read_text())
    receipt=json.loads((OUT/'quality_complete.json').read_text())
    summary=json.loads((ROOT/'summary.json').read_text())
    scores=pd.read_csv('results/tables/replay_patse_recordings.csv')
    if receipt['config']!=digest(CONFIG) or scores.recording.duplicated().any() or len(scores)!=summary['recordings'] or len(scores)!=260:
        raise ValueError('Full identical cohort required')
    entries=[]
    for rec in scores.itertuples():
        name=Path(rec.recording).stem+'.json'
        wave=ROOT/'recordings'/name; q=OUT/'quality'/name
        if digest(q)!=receipt['receipts'][name]:raise ValueError('Changed input measurements')
        p=json.loads(wave.read_text());feature=json.loads(q.read_text())
        if p['input_sha256']!=feature['audio_sha256'] or p['recorded_path']!=rec.recording:
            raise ValueError('Original mixture identity differs')
        raw=p['asr']['raw']
        live_s=sum(x['end']-x['start'] for x in raw['segments'])
        base_s=raw['asr_seconds']+raw['vad_seconds']
        ext_s=sum(v['seconds'] for v in p['targets'].values())
        target_s=sum(v['asr_seconds']+v['vad_seconds'] for k,v in p['asr'].items() if k!='raw')
        entries.append(dict(recording=rec.recording,session=rec.session,sha=p['input_sha256'],words=rec.words,raw_errors=rec.raw_cp_errors,
            processed_errors=rec.cp_errors,saved_edits=rec.raw_cp_errors-rec.cp_errors,feature_seconds=feature['compute_seconds'],
            ref_coherence=feature['quality'],raw_words_per_active_second=len(raw['hypothesis'])/live_s if live_s>0 else 0.,
            source_seconds=p['duration'],raw_seconds=base_s,extraction_seconds=ext_s,target_decode_seconds=target_s,additional_seconds=ext_s+target_s,
            extraction_peak_GPU_bytes=max(v['peak_bytes'] for v in p['targets'].values()),native_windows=sum(v['windows'] for v in p['targets'].values()),
            inference_receipt_sha256=digest(wave)))
    frame=pd.DataFrame(entries).sort_values('sha').reset_index(drop=True)
    if frame.words.sum()!=summary['reference_words'] or frame.sha.duplicated().any():raise ValueError('Wrong corpus denominator')
    ledger=OUT/'recordings.csv';frame.to_csv(ledger,index=False)
    quantum=cfg['cost_quantum_seconds']
    costs=np.ceil(frame.additional_seconds.to_numpy()/quantum).astype(int)
    gains=frame.saved_edits.to_numpy(dtype=int)
    total=costs.sum();base=float(frame.raw_seconds.sum());feature=float(frame.feature_seconds.sum())
    if np.any(costs<=0):raise ValueError('Positive action cost required')
    by_method={'Raw channel':np.array([],dtype=int),'Fixed order':np.arange(len(frame)),
        'Channel quality':np.argsort(frame.ref_coherence,kind='stable'),'Transcript density':np.argsort(frame.raw_words_per_active_second,kind='stable')}
    rng=np.random.default_rng(cfg['seed']);perms=[rng.permutation(len(frame)) for _ in range(cfg['random_permutations'])]
    rows=[]; selections=[]
    cluster_id,levels=pd.factorize(frame.session,sort=True)
    draw=np.random.default_rng(cfg['seed']).multinomial(len(levels),np.full(len(levels),1/len(levels)),size=2000)
    ref_boot=draw@np.bincount(cluster_id,weights=frame.words)
    raw_by_cluster=np.bincount(cluster_id,weights=frame.raw_errors)
    def record(method,fraction,trial,picked,rank_s=0.):
        selected=frame.iloc[picked]
        gain=int(selected.saved_edits.sum())
        extra=float(selected.additional_seconds.sum())+(feature if method=='Channel quality' else 0.)
        saved_by_cluster=np.bincount(cluster_id[picked],weights=selected.saved_edits,minlength=len(levels))
        ci=np.quantile((draw@(raw_by_cluster-saved_by_cluster))/ref_boot,[.025,.975])
        rows.append(dict(cpWER_conditional_CI95_low=ci[0],cpWER_conditional_CI95_high=ci[1],method=method,fraction=fraction,seed_index=trial,selected=len(picked),
            raw_cpWER=summary['raw_single_output_cpWER'],cpWER=(frame.raw_errors.sum()-gain)/frame.words.sum(),
            reference_words=int(frame.words.sum()),saved_edits=gain,improved_recordings=int((selected.saved_edits>0).sum()),
            damaged_recordings=int((selected.saved_edits<0).sum()),added_edits_on_damaged=int(-selected.saved_edits.clip(upper=0).sum()),
            equal_recordings=int((selected.saved_edits==0).sum()),extra_seconds=extra,raw_seconds=base,
            warm_serial_RTF=(base+extra)/frame.source_seconds.sum(),offline_selection_seconds=rank_s))
        if trial in (-1,0):selections.append(dict(method=method,fraction=fraction,replicate=trial,selected_native_sha256=selected.sha.tolist()))
    for frac in cfg['budgets_fraction_of_all_additional_work']:
        budget=int(np.floor(frac*(total+int(np.ceil(feature/quantum)))))
        for method,order in by_method.items():
            feat_ticks=int(np.ceil(feature/quantum)) if method=='Channel quality' else 0
            if budget<feat_ticks:continue
            tick=perf_counter();sel=take(order,costs,budget-feat_ticks)
            record(method,frac,-1,sel,perf_counter()-tick)
        for j,order in enumerate(perms):
            tick=perf_counter();sel=take(order,costs,budget);record('Random',frac,j,sel,perf_counter()-tick)
        tick=perf_counter();sel=knapsack(costs,gains,budget);record('Reference oracle',frac,-1,sel,perf_counter()-tick)
        if budget>=total:record('Full processing',frac,-1,np.arange(len(frame)))
        if any(v['extra_seconds']>budget*quantum+.000001 for v in rows if v['fraction']==frac):raise ValueError('Actual stage cost exceeds matched budget')
    out=pd.DataFrame(rows)
    for _,g in out.groupby('fraction'):
        if g[g.method=='Reference oracle'].saved_edits.iloc[0]<g.saved_edits.max():raise ValueError('Inconsistent cost or oracle traceback')
    table=OUT/'policies.csv';out.to_csv(table,index=False)
    write_jsonl(OUT/'selections.jsonl',selections)
    fig,(a,b)=plt.subplots(1,2,figsize=(7.35,2.85),layout='constrained')
    palette={'Raw channel':'#596775','Fixed order':'#487e9c','Channel quality':'#478071','Transcript density':'#866a95',
        'Random':'#a49575','Reference oracle':'#b84f32','Full processing':'#272e35'}
    styles=['o','v','s','P','^','D','*']
    for (method,color),mark in zip(palette.items(),styles):
        data=out[out.method==method].groupby('fraction').mean(numeric_only=True)
        a.plot(100*data.index,100*data.cpWER,marker=mark,markersize=3.3,color=color,label=method,lw=1.2)
        b.plot(100*data.index,data.added_edits_on_damaged,marker=mark,markersize=3.3,color=color,lw=1.2)
    for ax in (a,b):
        ax.set_xlabel('Additional stage-time budget (% of full)');ax.grid(axis='y',alpha=.16)
    a.set_ylabel('Pooled cpWER (%)');b.set_ylabel('Extra edits on harmed recordings')
    fig.legend(*a.get_legend_handles_labels(),loc='outside upper center',ncols=4,frameon=False,fontsize=7)
    save(fig,'replay_budget_word_errors','All 260 arrays from 65 held-out dialogues. Each action processes all supplied targets in one recording using a 28-update PATSE checkpoint and fixed Whisper/Silero decoding. Lines show exact recording-level cpWER edit counts under the same incremental stage-time budget. Random is the mean of 100 orders. The oracle uses reference words and a binary knapsack. The right panel sums added edits only on recordings where processing increased errors. All points represent offline timing replay with supplied target rosters. Full cost and per-recording values accompany the figure.',out)
    totals=dict(recordings=len(frame),dialogues=frame.session.nunique(),reference_words=int(frame.words.sum()),
        improved=int((frame.saved_edits>0).sum()),tied=int((frame.saved_edits==0).sum()),harmed=int((frame.saved_edits<0).sum()),
        full_saved_edits=int(frame.saved_edits.sum()),harm_edits=int(-frame.saved_edits.clip(upper=0).sum()),
        raw_stage_seconds=base,full_extra_stage_seconds=float(frame.additional_seconds.sum()),quality_seconds=feature,
        input_seconds=float(frame.source_seconds.sum()),quantum=quantum,ledger_sha256=digest(ledger),policy_sha256=digest(table),
        selected_sha256=digest(OUT/'selections.jsonl'),computation_sha256=digest(__file__),config_sha256=digest(CONFIG),native_summary_sha256=digest(ROOT/'summary.json'),
        scope=cfg['scope'])
    (OUT/'summary.json').write_text(json.dumps(totals,indent=2)+'\n')
    print(totals,flush=True)


if __name__=='__main__':
    main()
