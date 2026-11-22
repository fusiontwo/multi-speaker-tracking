"""Post-generation GT audit; labels never enter sampling or waveform synthesis."""
from pathlib import Path
import bisect
import json
import numpy as np
import pandas as pd
from evaluation.io import digest,read_jsonl,write_jsonl
from evaluation.intervals import by_speaker,activity_segments
from experiments.spatial_channel_uncertainty import paired_rates
from experiments.figures import plt,save

ROOT=Path('results/metrics/mca_adaptation_synthesis')
CATEGORIES=['correct_solo','target_present_overlap','wrong_identity','silence','outside_uem']


def quality(row, pieces, ends, mapping):
    start,end=row['start_sample']/16000,row['end_sample']/16000
    result={k:0. for k in CATEGORIES};result['outside_uem']=end-start
    for a,b,active in pieces[bisect.bisect_right(ends,start):]:
        if a>=end:break
        width=max(0.,min(b,end)-max(a,start))
        if width==0:continue
        target=mapping.get(row['speaker_id'])
        category=('silence' if not active else 'wrong_identity' if target not in active
                  else 'correct_solo' if len(active)==1 else 'target_present_overlap')
        result[category]+=width;result['outside_uem']-=width
    if abs(result['outside_uem'])<1e-8:result['outside_uem']=0.
    assert min(result.values())>=0 and abs(sum(result.values())-(end-start))<1e-7
    return result


def main():
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss'}
    records=[];executions=[];slots=[];hashes={}
    for split in ['dev','test']:
        complete=json.loads((ROOT/split/'completion.json').read_text())
        assert complete['recordings']==(6 if split=='dev' else 54)
        scores={s['session']:s for s in read_jsonl(f'results/metrics/espnet_libricss_sc_{split}/evaluation/metrics.jsonl')}
        for folder in sorted((ROOT/split).glob('[0-9]*')):
            summary=json.loads((folder/'summary.json').read_text());name=summary['session']
            session=sessions[name];sc=scores[name]
            pieces=activity_segments(by_speaker(session['utterances'],sc['scored_uem']),sc['scored_uem'])
            ends=[p[1] for p in pieces]
            selected={r['segment_id'] for r in read_jsonl(folder/'selected_segments.jsonl')}
            candidates=read_jsonl(folder/'candidates.jsonl')
            for row in candidates:
                records.append(dict(**row,dataset='libricss',session=name,recording='array',split=split,
                    leakage_group=session['leakage_group'],selected=row['segment_id'] in selected,
                    duration=(row['end_sample']-row['start_sample'])/16000,
                    **quality(row,pieces,ends,sc['mapping'])))
            prior=json.loads((Path('results/metrics/adaptation_full_cohort')/split/folder.name/'summary.json').read_text())
            for speaker in prior['speakers']:
                durations=np.array([(r['end_sample']-r['start_sample'])/16000 for r in candidates if r['speaker_id']==speaker])
                slots.append(dict(session=name,split=split,leakage_group=session['leakage_group'],speaker_id=speaker,
                    candidates=len(durations),selected=sum(r['segment_id'] in selected for r in candidates if r['speaker_id']==speaker),
                    max_duration=float(durations.max(initial=0)),ten_at_least_25ms=bool((durations>=.025).sum()>=10),
                    ten_at_least_100ms=bool((durations>=.1).sum()>=10),ten_at_least_1s=bool((durations>=1).sum()>=10)))
            executions.append(dict(split=split,leakage_group=session['leakage_group'],**summary))
            hashes[str(folder/'summary.json')]=digest(folder/'summary.json')
    data=pd.DataFrame(records);slot=pd.DataFrame(slots)
    write_jsonl(ROOT/'candidate_quality.jsonl',records);write_jsonl(ROOT/'speaker_pool_audit.jsonl',slots)
    pd.DataFrame(executions).drop(columns=['source_hashes','artifact_hashes']).to_csv('results/tables/mca_synthesis_sessions.csv',index=False)
    aggregates=[]
    for split in ['dev','test']:
        stages=[]
        for name,frame in [('all_candidates',data[data.split==split]),('selected_pool',data[(data.split==split)&data.selected])]:
            grouped=frame.groupby('leakage_group')[CATEGORIES+['duration']].sum()
            ratios=paired_rates(grouped[CATEGORIES],grouped.duration)
            stages.append(dict(stage=name,segments=len(frame),speaker_seconds=float(frame.duration.sum()),
                duration_quantiles={str(q):float(frame.duration.quantile(q)) for q in [0,.1,.25,.5,.75,.9,1]},
                shorter_than_25ms=int((frame.duration<.025).sum()),shorter_than_100ms=int((frame.duration<.1).sum()),
                shorter_than_1s=int((frame.duration<1).sum()),quality_seconds={k:float(frame[k].sum()) for k in CATEGORIES},
                quality_ratios=ratios))
        sub=slot[slot.split==split];runs=[r for r in executions if r['split']==split]
        aggregates.append(dict(split=split,recordings=len(runs),independent_parent_sessions=int(sub.leakage_group.nunique()),
            estimated_speaker_slots=len(sub),zero_candidate_slots=int((sub.candidates==0).sum()),
            slots_with_ten_25ms=int(sub.ten_at_least_25ms.sum()),slots_with_ten_100ms=int(sub.ten_at_least_100ms.sum()),
            slots_with_ten_1s=int(sub.ten_at_least_1s.sum()),stages=stages,
            generated_seconds=sum(r['rendered_seconds'] for r in runs),mixtures=sum(r['mixtures'] for r in runs),
            render_and_hash_wall_seconds=sum(r['wall_seconds'] for r in runs),
            excluded_ambiguous_seconds=sum(r['excluded_ambiguous_seconds'] for r in runs)))
    result=dict(scope='Measured pseudo-clean-candidate and actual synthesis audit, not original MCA accuracy',
        recordings=60,generated_seconds=sum(r['rendered_seconds'] for r in executions),
        mixtures=sum(r['mixtures'] for r in executions),fully_rendered_float32_bytes=sum(r['fully_rendered_float32_bytes'] for r in executions),
        aggregate=aggregates,quality_categories=CATEGORIES,source_hashes=hashes,
        generator_sha256=digest(__file__),ground_truth='Post-generation audit only, initial SC session-global mapping frozen',
        qualification='No exact MCA sampling/confidence/distribution configuration was released; explicit local choices in config. Existing NSD is SC checkpoint branch, not verified RTM; no trained-paper failure attribution.',
        original_teacher_available=False,full_five_epoch_adaptation_executed=False)
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2))
    test=next(a for a in aggregates if a['split']=='test')
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.85),gridspec_kw={'width_ratios':[1.15,1]})
    table=[]
    for selected,label,color in [(False,'All candidates','#526779'),(True,'Sampled pool','#0072B2')]:
        values=np.sort(data[(data.split=='test')&(data.selected if selected else True)].duration.to_numpy())
        # Exact empirical steps; decimate only identical durations, not observations.
        unique,counts=np.unique(values,return_counts=True);cdf=np.cumsum(counts)/len(values)
        axes[0].step(unique,cdf,where='post',label=f'{label} (n={len(values):,})',color=color)
        table.extend(dict(panel='duration',stage=label,duration=x,cdf=y,n=len(values)) for x,y in zip(unique,cdf))
    axes[0].set(xscale='log',xlabel='Candidate segment duration (s)',ylabel='Empirical cumulative fraction',ylim=(0,1.02),title='(a) Fragmented pseudo-label segments')
    axes[0].legend(frameon=False,fontsize=7,loc='lower right');axes[0].grid(alpha=.18)
    colors=['#0072B2','#E69F00','#CC6677','#80929D','#EEEEEE']
    labels=['Correct solo','Target + overlap','Wrong identity','Silence','Outside UEM']
    bottom=np.zeros(2)
    for j,(key,label,color) in enumerate(zip(CATEGORIES,labels,colors)):
        values=[100*s['quality_ratios']['value'][j] for s in test['stages']]
        axes[1].bar(range(2),values,bottom=bottom,color=color,label=label,width=.58,edgecolor='white',linewidth=.3)
        for i,(v,stage) in enumerate(zip(values,test['stages'])):
            table.append(dict(panel='quality',stage=stage['stage'],category=key,percent=v,
                ci_low=100*stage['quality_ratios']['ci_low'][j],ci_high=100*stage['quality_ratios']['ci_high'][j],
                n=stage['segments'],speaker_seconds=stage['speaker_seconds']))
        bottom+=values
    axes[1].set(xticks=[0,1],xticklabels=['Candidates','Sampled pool'],ylabel='Candidate speaker-time (%)',ylim=(0,103),title='(b) GT audit after selection')
    for i,stage in enumerate(test['stages']):
        ratio=stage['quality_ratios'];value=100*ratio['value'][0]
        axes[1].errorbar(i,value,yerr=[[value-100*ratio['ci_low'][0]],[100*ratio['ci_high'][0]-value]],
                         fmt='none',ecolor='#222222',capsize=3,linewidth=1)
        axes[1].text(i,42,f'{value:.1f}%',ha='center',va='center',color='white',fontsize=9)
    axes[1].legend(frameon=False,fontsize=7,loc='upper center',bbox_to_anchor=(.5,-.17),ncol=2)
    fig.tight_layout()
    save(fig,'mca_adaptation_candidate_audit',
        'LibriCSS test-component audit after Eq.10–13 pseudo-label generation. Left: exact empirical duration distributions of mutually exclusive candidate runs and ten uniformly sampled runs per estimated speaker (without replacement; shortages retained). No length filter or ground-truth selection is applied. Right: disjoint label-quality categories using the initial session speaker assignment, scored only after generation. Error bars show correct-solo parent-bootstrap 95% intervals (nine parents, 2,000 draws); all category intervals are stored in the source table. Correct-solo means annotation-supported single-speaker activity, not an acoustically clean reference. All 60 recordings have at least four hours of actual seven-channel Eq.14 synthesis, with original JSALT timing defaults and explicitly local grouping choices. This is not completed MCA training or a failure claim about the paper-trained system.',pd.DataFrame(table))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
