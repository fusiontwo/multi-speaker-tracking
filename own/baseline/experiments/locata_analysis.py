"""Measured localization error and source coverage; no silent abstention removal."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from evaluation.io import read_jsonl,write_jsonl,digest
from evaluation.locata import angular_error
from experiments.figures import plt,save


def bootstrap(frame,field,denominator=None):
    """Paired recording-cluster bootstrap; each row is one measured frame."""
    usable=frame[frame[field].notna()]
    if not len(usable):return dict(mean=None,low=None,high=None,n=0,recordings=0)
    pairs=[]
    for _,g in usable.groupby('recording'):
        pairs.append([g[field].sum(),g[denominator].sum() if denominator else len(g)])
    pairs=np.array(pairs,float);rng=np.random.default_rng(2026)
    totals=pairs[rng.integers(len(pairs),size=(2000,len(pairs)))].sum(1)
    values=totals[:,0]/totals[:,1]
    low,high=np.quantile(values,[.025,.975]) if len(pairs)>1 else (None,None)
    return dict(mean=float(pairs[:,0].sum()/pairs[:,1].sum()),low=None if low is None else float(low),
        high=None if high is None else float(high),n=len(usable),recordings=len(pairs))


def score_records(records):
    output=[]
    for r in records:
        for vad in ['majority','any']:
            active=[s for s in r['sources'] if s['activity_fraction']>=.5] if vad=='majority' else [s for s in r['sources'] if s['activity_fraction']>0]
            for decode in ['paper_eq11','official_colab']:
                predicted=None if r['azimuth_bin']==37 else float(np.linspace(0,360,37,endpoint=decode=='paper_eq11')[r['azimuth_bin']])
                errors=[] if predicted is None else [float(angular_error(predicted,s['azimuth_degrees'])) for s in active]
                closest=int(np.argmin(errors)) if errors else None
                error=min(errors) if errors else None
                correct=bool(error is not None and error<=10)
                single_distance={}
                for name,count in [('readme_eq11',12),('official_colab',13)]:
                    value=None if r['distance_bin']==12 else float(np.linspace(.1,6,count)[r['distance_bin']])
                    single_distance[name+'_distance_error_m']=abs(value-active[0]['distance_m']) if value is not None and len(active)==1 else None
                angles=[s['azimuth_degrees'] for s in active]
                separation=min([float(angular_error(a,b)) for i,a in enumerate(angles) for b in angles[i+1:]],default=None)
                output.append(dict(**r,vad_profile=vad,decoder=decode,active_source_count=len(active),
                    predicted_azimuth_degrees=predicted,nearest_active_source_error_degrees=error,
                    single_source_error_degrees=error if len(active)==1 else None,
                    abstention=predicted is None,correct_at_10=correct,
                    penalized_error_degrees=(error if error is not None else 180.) if active else None,
                    source_true_positives=int(correct),false_detection_on_silence=not active and predicted is not None,
                    nearest_source_id=active[closest]['speaker'] if closest is not None else None,
                    minimum_active_angular_separation=separation,
                    matching_scope='single predicted direction, closest active source by GT only; at most one true positive',
                    **single_distance))
    return output


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',default='results/metrics/phasecoder_locata');args=parser.parse_args()
    root=Path(args.input);records=[];costs=[];provenance=[]
    for split in ['dev','eval']:
        provenance.append(json.loads((root/split/'provenance.json').read_text()))
        costs.extend(json.loads((root/split/'costs.json').read_text()))
        for path in sorted((root/split).glob('task*.jsonl')):records.extend(read_jsonl(path))
    rows=score_records(records);frame=pd.DataFrame(rows);summaries=[]
    for keys,g in frame.groupby(['split','task','vad_profile','decoder']):
        speech=g[g.active_source_count>0];silence=g[g.active_source_count==0]
        for scope,subset in [('any_speech',speech),('single_active',speech[speech.active_source_count==1]),
                             ('multiple_active',speech[speech.active_source_count>1])]:
            summaries.append(dict(zip(['split','task','vad_profile','decoder'],keys),scope=scope,
                n=len(subset),recordings=subset.recording.nunique(),
                MAE_conditional=bootstrap(subset,'nearest_active_source_error_degrees'),
                Acc_at_10=bootstrap(subset,'correct_at_10'),abstention=bootstrap(subset,'abstention'),
                MAE_abstention180=bootstrap(subset,'penalized_error_degrees'),
                source_recall_at_10=bootstrap(subset,'source_true_positives','active_source_count'),
                silence_frames=len(silence),false_detection_on_silence_rate=None if not len(silence) else float(silence.false_detection_on_silence.mean()),
                readme_distance_MAE_single_active=bootstrap(subset,'readme_eq11_distance_error_m'),
                colab_distance_MAE_single_active=bootstrap(subset,'official_colab_distance_error_m')))
    output=root/'analysis';output.mkdir(exist_ok=True)
    write_jsonl(output/'frame_scores.jsonl',rows)
    summary=dict(status='measured_pretrained_localization_explicit_protocol',exact_paper_table_reproduction=False,
        frames=len(records),recordings=len(costs),native_audio_seconds=sum(c['duration'] for c in costs),
        selected_audio_seconds=len(records)*.25,tail_seconds=sum(c['unscored_tail_seconds'] for c in costs),
        summaries=summaries,costs=costs,model_provenance=provenance,
        source_config_sha256=provenance[0]['config_sha256'],analysis_sha256=digest(__file__),
        limits=['31 public NAO task1/2 recordings versus 30 stated in paper; no unexplained removal',
                'Official array VAD selects scoring only; paper detector is not specified',
                'Distance bounds reconstructed from README; elevation physical label bounds unresolved',
                'Multiple-source nearest-target association is oracle; one head cannot count all active sources',
                'Source coverage, abstentions and conditional MAE reported together; no calibration to GT'])
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    # Task-wise main-protocol accuracy, including abstentions as errors. Alternate
    # decoder is displayed alongside, never selected from observed performance.
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.7),sharey=True);table_rows=[]
    for ax,task in zip(axes,['task1','task2']):
        for k,(decoder,color,marker) in enumerate([('paper_eq11','#0072B2','o'),('official_colab','#D55E00','s')]):
            for j,split in enumerate(['dev','eval']):
                s=next(s for s in summaries if (s['task'],s['split'],s['decoder'],s['vad_profile'],s['scope'])==(task,split,decoder,'majority','any_speech'))
                m=s['Acc_at_10'];x=j+(k-.5)*.16
                ax.errorbar(x,100*m['mean'],yerr=[[100*(m['mean']-m['low'])],[100*(m['high']-m['mean'])]],
                    color=color,marker=marker,capsize=3,label=('Eq. 11 grid' if k==0 else 'Colab grid') if j==0 else None)
                table_rows.append(dict(task=task,split=split,decoder=decoder,**m))
        counts=[next(s for s in summaries if (s['task'],s['split'],s['decoder'],s['vad_profile'],s['scope'])==(task,sp,'paper_eq11','majority','any_speech'))['n'] for sp in ['dev','eval']]
        ax.set(xticks=[0,1],xticklabels=[f'Dev\nn={counts[0]}',f'Eval\nn={counts[1]}'],ylim=(-3,103),title=task.replace('task','Task '),xlabel='Official split');ax.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('Nearest-source Acc@10° (%)');axes[1].legend(loc='best',frameon=False)
    fig.tight_layout()
    save(fig,'phasecoder_locata_localization',
        'Published PhaseCoder checkpoint on every available LOCATA NAO task1/2 recording, first eight ordered microphones with measured coordinates. '
        'All complete 250 ms frames are inferred; scoring selects frames with at least one source active for >=50% according to the official propagation-delay-adjusted array VAD. '
        'No-source predictions count as errors. Each single predicted angle is compared to the closest active source; this is oracle association, not complete multi-source localization. '
        'Both frozen azimuth decoders are shown because Appendix B Eq.11 and the released Colab differ in endpoint inclusion. '
        'Whiskers are 95% recording-cluster bootstrap intervals (2,000 resamples). The precise paper VAD/matching and 30-recording subset are unavailable; these are qualified measurements, not a claim to reproduce Table1.',pd.DataFrame(table_rows))
    primary=frame[(frame.vad_profile=='majority')&(frame.decoder=='paper_eq11')]
    buckets=[]
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.7))
    for split,color,marker in [('dev','#0072B2','o'),('eval','#D55E00','s')]:
        for n,g in primary[(primary.split==split)&(primary.active_source_count>0)].groupby('active_source_count'):
            for ax,metric in zip(axes,['correct_at_10','source_recall']):
                b=bootstrap(g,'correct_at_10') if metric=='correct_at_10' else bootstrap(g,'source_true_positives','active_source_count')
                if b['low'] is not None:ax.errorbar(n+(-.04 if split=='dev' else .04),100*b['mean'],yerr=[[100*(b['mean']-b['low'])],[100*(b['high']-b['mean'])]],fmt=marker,color=color,capsize=2,label=split.capitalize() if n==1 else None)
                else:ax.plot(n,100*b['mean'],marker,color=color)
                buckets.append(dict(split=split,active_sources=int(n),metric=metric,**b))
    for ax in axes:ax.set(xlabel='Active GT sources per 250 ms frame',xticks=sorted(primary.active_source_count.unique()[primary.active_source_count.unique()>0]),ylim=(-3,103));ax.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('Nearest-source Acc@10° (%)');axes[1].set_ylabel('Active-source recall@10° (%)');axes[0].legend(frameon=False)
    fig.tight_layout()
    save(fig,'phasecoder_locata_source_coverage',
        'A single accurate direction does not imply coverage of simultaneous speakers. Left: at least one active source localized within 10 degrees. '
        'Right: true-positive directions divided by the number of active GT sources, with at most one match for the single azimuth head per frame. '
        'Majority official array VAD and Eq.11 azimuth grid are fixed. Whiskers are recording-cluster bootstrap intervals; cells with one recording have no estimable cluster interval. '
        'The observation concerns the released single-source encoder head, not the separate unreleased multi-speaker Gemma integration.',pd.DataFrame(buckets))
    print(json.dumps(dict(frames=len(records),recordings=len(costs),output=str(output))))


if __name__=='__main__':main()
