"""Measured failure characterization of the cited SC initializer (not full MCA)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluation.io import read_jsonl, write_jsonl, digest
from experiments.figures import plt, save, ci


def bootstrap_ratio(frame, numerator, denominator):
    groups=frame.groupby('leakage_group')[[numerator,denominator]].sum().to_numpy(float)
    value=float(groups[:,0].sum()/groups[:,1].sum())
    if len(groups)<2:return value,None,None
    rng=np.random.default_rng(2026)
    totals=groups[rng.integers(len(groups),size=(2000,len(groups)))].sum(1)
    low,high=np.quantile(totals[:,0]/totals[:,1],[.025,.975])
    return value,float(low),float(high)


def condition(session):
    return '0L' if 'sil2.9' in session else '0S' if 'ratio_0.0_' in session else 'OV'+session.split('_')[2].split('.')[0]


def main():
    manifest={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss'}
    rows=[];utterances=[];summaries=[]
    for split,count in [('dev',6),('test',54)]:
        root=Path(f'results/metrics/espnet_libricss_sc_{split}')
        preds=read_jsonl(root/'predictions.jsonl');metrics=read_jsonl(root/'evaluation/metrics.jsonl')
        assert len(preds)==len(metrics)==count
        for index,(pred,metric) in enumerate(zip(preds,metrics)):
            assert pred['session']==metric['session'] and pred['conditioning']=='estimated'
            meta=json.loads((root/f'{index:03d}/metadata.json').read_text())
            assert meta['estimated_speakers']==metric['predicted_count']
            r=dict(metric,split=split,condition=condition(metric['session']),
                   leakage_group=manifest[metric['session']]['leakage_group'],
                   seconds=meta['seconds'],audio_seconds=meta['input']['duration'],rtf=meta['rtf'])
            r['error_seconds']=r['miss_seconds']+r['false_alarm_seconds']+r['confusion_seconds']
            rows.append(r)
        bysession={r['session']:r for r in rows if r['split']==split}
        for r in read_jsonl(root/'evaluation/utterances.jsonl'):
            r.update(channel_subset=[0],runtime=bysession[r['session']]['seconds'],
                runtime_scope='Whole recording CPU inference; not additive across utterances',
                compute_cost=None,annotation_kind='lexical',experiment_profile='Original cited SC initializer; not full MCA')
            utterances.append(r)
    frame=pd.DataFrame(rows);records=pd.DataFrame(utterances)
    for split,g in frame.groupby('split',sort=False):
        der,low,high=bootstrap_ratio(g,'error_seconds','reference_speaker_seconds')
        u=records[records.split==split]
        speakers=u.drop_duplicates(['session','ground_truth_speaker'])
        summaries.append(dict(split=split,recordings=len(g),independent_parents=g.leakage_group.nunique(),
            reference_utterances=len(u),reference_speaker_instances=len(speakers),DER=der,
            DER_ci_low=low,DER_ci_high=high,mean_JER=float(g.JER.mean()),
            MI=float(g.miss_seconds.sum()/g.reference_speaker_seconds.sum()),
            FA=float(g.false_alarm_seconds.sum()/g.reference_speaker_seconds.sum()),
            CF=float(g.confusion_seconds.sum()/g.reference_speaker_seconds.sum()),
            count_MAE=float(g.count_absolute_error.mean()),exact_count_recordings=int(g.exact_count.sum()),
            predicted_count_histogram=g.predicted_count.value_counts().sort_index().to_dict(),
            speaker_level_misses=int(speakers.speaker_level_miss.sum()),
            paper_missed_speakers=int(speakers.paper_missed_speaker.sum()),
            utterance_level_misses=int(u.utterance_level_miss.sum()),
            overlapping_utterances=int((u.overlap_ratio>0).sum()),
            overlap_induced_miss_utterances=int(u.overlap_induced_miss.sum()),
            CPU_seconds=float(g.seconds.sum()),audio_seconds=float(g.audio_seconds.sum()),
            CPU_RTF=float(g.seconds.sum()/g.audio_seconds.sum())))
    out=Path('results/metrics/initial_clustering_analysis');out.mkdir(exist_ok=True)
    write_jsonl('results/failure_analysis/sc_initializer_utterances.jsonl',utterances)
    frame.to_csv('results/tables/sc_initializer_sessions.csv',index=False)
    test=frame[frame.split=='test'];u=records[records.split=='test'];binned=[]
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.65),gridspec_kw={'width_ratios':[1.35,1]})
    conditions=['0L','0S','OV10','OV20','OV30','OV40']
    bottom=np.zeros(6)
    for name,color,label in [('miss_seconds','#D55E00','Miss'),('confusion_seconds','#0072B2','Confusion'),('false_alarm_seconds','#009E73','False alarm')]:
        vals=[]
        for c in conditions:
            g=test[test.condition==c];value,lo,hi=bootstrap_ratio(g,name,'reference_speaker_seconds');vals.append(100*value)
            binned.append(dict(condition=c,metric=label,value=value,ci_low=lo,ci_high=hi,n=len(g),parents=g.leakage_group.nunique()))
        axes[0].bar(range(6),vals,bottom=bottom,width=.66,color=color,label=label,edgecolor='white',linewidth=.4)
        bottom+=vals
    for i,c in enumerate(conditions):
        g=test[test.condition==c];value,lo,hi=bootstrap_ratio(g,'error_seconds','reference_speaker_seconds')
        axes[0].vlines(i,100*lo,100*hi,color='#222222',lw=1)
        axes[0].plot([i-.06,i+.06],[100*hi]*2,color='#222222',lw=1)
        binned.append(dict(condition=c,metric='DER',value=value,ci_low=lo,ci_high=hi,n=len(g),parents=g.leakage_group.nunique()))
    axes[0].set(xticks=range(6),xticklabels=conditions,ylabel='Diarization error (%)',xlabel='Released overlap condition')
    axes[0].legend(frameon=False,ncol=3,fontsize=7,loc='upper left');axes[0].margins(y=.2)
    counts=test.predicted_count.value_counts().sort_index()
    axes[1].bar(counts.index,counts.values,width=.65,color='#656D78')
    axes[1].axvline(8,color='#0072B2',ls='--',lw=1.2,label='Reference count = 8')
    axes[1].set(xticks=counts.index,xlabel='Estimated speaker count',ylabel='Recordings (n = 54)')
    axes[1].legend(frameon=True,facecolor='white',edgecolor='none',framealpha=1,fontsize=7,loc='upper left');axes[1].margins(y=.2)
    for ax in axes:ax.grid(axis='y',alpha=.17)
    fig.tight_layout()
    save(fig,'sc_initializer_overlap_count','Estimated-prior x-vector/NME spectral-clustering initializer on all 54 LibriCSS test recordings, nine parent sessions. Left: zero-collar, overlap-including DER components; vertical intervals show 95% parent-session bootstrap intervals for total DER (2,000 resamples). Each released condition has nine recordings; 0L and 0S denote long- and short-silence zero-overlap conditions. Right: inferred counts; every reference recording has eight speakers, so this corpus cannot establish degradation with increasing true speaker count. No reference activity or speaker count is supplied to inference. These are precursor component results, not trained MCA-DCF-DS results.',pd.DataFrame(binned))
    # All bins are prespecified descriptive ranges, not fitted thresholds.
    fig,axes=plt.subplots(1,3,figsize=(7.05,2.65));distributions=[]
    sp=u.drop_duplicates(['session','ground_truth_speaker'])
    specifications=[(sp,'speaker_total_speaking_duration','paper_missed_speaker',[0,30,60,90,120,np.inf],
        ['<30','30–60','60–90','90–120','≥120'],'Total speaker speech (s)','Missed speakers (%)'),
        (u,'duration','utterance_level_miss',[0,2,5,10,20,np.inf],
        ['<2','2–5','5–10','10–20','≥20'],'Utterance duration (s)','Missed utterances (%)'),
        (u,'overlap_ratio','utterance_level_miss',[-1e-9,0,.25,.5,1.],
        ['0','(0,.25]','(.25,.5]','(.5,1]'],'Utterance overlap ratio','Missed utterances (%)')]
    for panel,(data,field,error,bins,labels,xlabel,ylabel) in enumerate(specifications):
        ax=axes[panel]
        for i,label in enumerate(labels):
            if field=='overlap_ratio':g=data[(data[field]>bins[i])&(data[field]<=bins[i+1])]
            else:g=data[(data[field]>=bins[i])&(data[field]<bins[i+1])]
            if not len(g):continue
            val,lo,hi=ci(g,value=error)
            ax.scatter(i,100*val,color='#0072B2',s=24,zorder=3)
            if lo is not None:ax.vlines(i,100*lo,100*hi,color='#0072B2',lw=1.3)
            ax.annotate(f'n={len(g)}',(i,100*(hi if hi is not None else val)),xytext=(0,5),textcoords='offset points',ha='center',fontsize=6)
            distributions.append(dict(panel=panel,bin=label,field=field,metric=error,value=val,ci_low=lo,ci_high=hi,n=len(g),parents=g.leakage_group.nunique()))
        ax.set(xticks=range(len(labels)),xticklabels=labels,xlabel=xlabel,ylabel=ylabel,xlim=(-.5,len(labels)-.5))
        ax.tick_params(axis='x',labelsize=6.5,rotation=25)
        ax.set_ylim(-.5,max(8,ax.get_ylim()[1]*1.35));ax.grid(axis='y',alpha=.17)
    fig.tight_layout(w_pad=1)
    save(fig,'sc_initializer_duration_misses','Failure distributions for the estimated-prior SC initializer on all LibriCSS test recordings. Speaker and utterance misses use mapped activity recall below 5%; exact-zero speaker misses are separately retained in the summary. Speaker speech duration is measured within each recording. Nonempty bins show sample counts and 95% bootstrap intervals resampling the nine parent sessions, not individual utterances. Blank bins are unobserved, not zero-error estimates. Single-output SC cannot represent simultaneous speech. Duration and overlap associations do not establish causation or failures of the full MCA system.',pd.DataFrame(distributions))
    summary=dict(status='complete_cited_initializer_test_evaluation_not_full_MCA',aggregate=summaries,
        protocol_sha256=digest('configs/evaluation.json'),test_lock_sha256=digest('results/logs/espnet_sc_test_protocol_lock.json'),
        source='ESPnet v.202402 LibriCSS recipe and its specified Kaldi model0012',
        limitations=['All true counts are eight; no varying-count trend can be inferred',
            'A single output track cannot represent overlapping speech by construction',
            'No target MCA separator, independent RTM, adaptation, ASR or KD evaluated here',
            'Earlier independent experiments already exposed this test corpus; no claim of untouched overall test data',
            'No test tuning of this component; original settings fixed before its test inference',
            'Nine independent test parents; development has one, so no dev population interval'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
