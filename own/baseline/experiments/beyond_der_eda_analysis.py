"""Paired, held-out EDA versus TA first-stop and activity scores on identical recordings."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from evaluation.io import digest,read_jsonl
from experiments.figures import plt,save
from experiments.spatial_channel_uncertainty import paired_rates

ROOT=Path('results/metrics/beyond_der_local')
OUT=ROOT/'analysis_eda'


def main():
    OUT.mkdir(exist_ok=True)
    summaries=[]
    performance=[]
    inputs={}
    for dataset,expected in [('libricss',54),('notsofar',129)]:
        sessions={}
        recall={}
        for profile in ['baseline','eda_baseline']:
            path=ROOT/profile/dataset
            receipt=json.loads((path/'completion.json').read_text())
            if receipt['sessions']!=expected:raise ValueError('Incomplete paired evaluation')
            for file in ('metrics','predictions','utterances'):
                if digest(path/(file+'.jsonl'))!=receipt[file+'_sha256']:raise ValueError('Output integrity failure')
            inputs[str(path/'completion.json')]=digest(path/'completion.json')
            m=pd.DataFrame(read_jsonl(path/'metrics.jsonl')).set_index('session').sort_index()
            u=pd.DataFrame(read_jsonl(path/'utterances.jsonl')).set_index(['session','utterance_id']).sort_index()
            m['error_s']=m[['miss_seconds','false_alarm_seconds','confusion_seconds']].sum(axis=1)
            m['first_stop_hit']=m.first_stop_count_error==0
            m['jer_numerator']=m.JER*m.reference_count
            m['recordings']=1
            sessions[profile]=m
            recall[profile]=u.mapped_activity_recall
            g=m.groupby('leakage_group').sum(numeric_only=True)
            der=paired_rates(g[['error_s','miss_seconds','false_alarm_seconds','confusion_seconds']],g.reference_speaker_seconds)
            counting=paired_rates(g[['first_stop_hit','first_stop_count_absolute_error','first_stop_count_error']],g.recordings)
            s=dict(dataset=dataset,profile=profile,recordings=len(m),clusters=len(g),DER=der['value'][0],DER_components=der,
                exact_first_stop=int(m.first_stop_hit.sum()),first_stop_rates=counting,JER=float(m.jer_numerator.sum()/m.reference_count.sum()),
                reference_utterances=len(u),turn_misses=int((u.mapped_activity_recall<.05).sum()),RTF=float(m.runtime_seconds.sum()/m.audio_seconds.sum()),
                all_gpu_costs_uncontended=bool(m.uncontended_gpu_measurement.all()),peak_bytes=int(m.peak_gpu_allocated_bytes.max()))
            performance.append(s)
        ta,eda=sessions['baseline'],sessions['eda_baseline']
        if not ta.index.equals(eda.index) or not recall['baseline'].index.equals(recall['eda_baseline'].index):
            raise ValueError('Different session or utterance cohorts')
        if not np.allclose(ta.reference_speaker_seconds,eda.reference_speaker_seconds):raise ValueError('Different DER reference coverage')
        diff=pd.DataFrame({'diff':eda.error_s-ta.error_s,'denom':ta.reference_speaker_seconds,'group':ta.leakage_group}).groupby('group').sum()
        pair=pd.concat(recall,axis=1)
        missed=pair.baseline<.05
        good=pair.baseline>=.5
        pair.to_csv(OUT/(dataset+'_paired_coverage.csv'))
        summaries.append(dict(dataset=dataset,paired_DER_difference=paired_rates(diff[['diff']],diff.denom),
            initially_missed=int(missed.sum()),newly_covered=int((missed&(pair.eda_baseline>=.5)).sum()),
            initially_covered=int(good.sum()),lost_coverage=int((good&(pair.eda_baseline<.5)).sum())))
    result=dict(original_pretraining=False,performance=performance,comparisons=summaries,inputs=inputs,
                scope='Local 150-epoch architecture comparison with the same optimizer and data. Each system uses an independent session-global reference assignment for scoring. Activity recovery and damage are thresholded; ASR recovery was not measured here.')
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    rows=[]
    for r in performance:
        for name,index in [('Exact first-stop rate',0),('Count MAE',1)]:
            v=r['first_stop_rates']
            rows.append(dict(dataset=r['dataset'],model='TA' if r['profile']=='baseline' else 'EDA',metric=name,
                             value=v['value'][index],lower=v['ci_low'][index],upper=v['ci_high'][index],recordings=r['recordings']))
    frame=pd.DataFrame(rows)
    fig,axes=plt.subplots(1,2,figsize=(6.8,2.65),layout='constrained')
    for ax,label in zip(axes,['Exact first-stop rate','Count MAE']):
        for offset,model,color in [(-.13,'TA','#316e8d'),(.13,'EDA','#bd7840')]:
            z=frame[(frame.metric==label)&(frame.model==model)].set_index('dataset').loc[['libricss','notsofar']]
            values=z.value.to_numpy();x=np.arange(2)+offset
            ax.errorbar(x,values,yerr=[np.maximum(0,values-z.lower),np.maximum(0,z.upper-values)],fmt='o',label=model,color=color,capsize=3)
        ax.set_xticks([0,1],['LibriCSS','NOTSOFAR']);ax.set_ylabel(label);ax.grid(axis='y',alpha=.2)
    axes[1].legend(frameon=False)
    save(fig,'beyond_der_attractor_count','First-stop count accuracy and absolute error for EEND-TA and EEND-EDA trained on the same 128 local recordings. Model selection used 61 development recordings. The two held-out panels use all 54 LibriCSS and 129 NOTSOFAR sessions. Uncertainty resamples parent sessions; original 80,000-hour pretraining is unavailable.',frame)
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':main()
