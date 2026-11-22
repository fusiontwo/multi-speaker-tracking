"""All-recording count intervention: per-reference coverage and harm audit."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluation.io import read_jsonl,write_jsonl,digest
from evaluation.intervals import by_speaker,subtract,merge,intersect,duration
from experiments.figures import plt,save
from experiments.initial_clustering_analysis import bootstrap_ratio,condition

ROOT=Path('results/metrics/sc_count_oracle')


def main():
    assert json.loads((ROOT/'completion.json').read_text())['recordings']==60
    manifest={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss'}
    session_rows=[];utterances=[];speakers=[];summary=[];cluster_rows=[]
    for split in ['dev','test']:
        initial=Path(f'results/metrics/espnet_libricss_sc_{split}')
        before={m['session']:m for m in read_jsonl(initial/'evaluation/metrics.jsonl')}
        old_u={u['utterance_id']:u for u in read_jsonl(initial/'evaluation/utterances.jsonl')}
        after={m['session']:m for m in read_jsonl(ROOT/split/'evaluation/metrics.jsonl')}
        new_predictions={p['session']:p for p in read_jsonl(ROOT/split/'predictions.jsonl')}
        new_u=read_jsonl(ROOT/split/'evaluation/utterances.jsonl')
        for u in new_u:
            b=old_u[u['utterance_id']]
            u.update(initial_recall=b['mapped_activity_recall'],
                oracle_count_coverage_gain=b['mapped_activity_recall']<.05 and u['mapped_activity_recall']>=.5,
                oracle_count_coverage_damage=b['mapped_activity_recall']>=.5 and u['mapped_activity_recall']<.5,
                mapping_scope='Independent optimal mappings after reclustering; not fixed-ID recovery')
            utterances.append(u)
        for index,(session,b) in enumerate(before.items()):
            a=after[session];meta=json.loads((ROOT/split/f'{index:03d}/run.json').read_text())
            error0=b['miss_seconds']+b['false_alarm_seconds']+b['confusion_seconds']
            error1=a['miss_seconds']+a['false_alarm_seconds']+a['confusion_seconds']
            assert abs(b['reference_speaker_seconds']-a['reference_speaker_seconds'])<1e-7
            session_rows.append(dict(split=split,session=session,leakage_group=manifest[session]['leakage_group'],
                condition=condition(session),initial_count=b['predicted_count'],oracle_count=a['predicted_count'],
                before_DER=b['DER'],after_DER=a['DER'],before_JER=b['JER'],after_JER=a['JER'],
                before_error_seconds=error0,after_error_seconds=error1,error_delta_seconds=error1-error0,
                reference_speaker_seconds=a['reference_speaker_seconds'],
                identical_control=meta['identical_labels_if_count_unchanged'],
                clustering_seconds=meta['clustering_and_rttm_seconds']))
        oldsp={}
        for u in old_u.values():oldsp[(u['session'],u['ground_truth_speaker'])]=u
        newsp={}
        for u in new_u:newsp[(u['session'],u['ground_truth_speaker'])]=u
        for key,b in oldsp.items():
            a=newsp[key]
            session=manifest[key[0]]
            reference=by_speaker(session['utterances'],session['uem'])
            hypothesis=by_speaker(new_predictions[key[0]]['segments'],session['uem'])
            solo=subtract(reference[key[1]],merge([iv for who,ivs in reference.items() if who!=key[1] for iv in ivs]))
            solo_seconds=duration(solo)
            per_cluster={h:duration(intersect(solo,ivs)) for h,ivs in hypothesis.items()}
            best_cluster=max(sorted(per_cluster),key=per_cluster.get) if per_cluster else None
            for h,ivs in hypothesis.items():
                cluster_rows.append(dict(split=split,session=key[0],speaker=key[1],hypothesis_cluster=h,
                    mapped_to_reference=after[key[0]]['mapping'].get(h)==key[1],
                    reference_seconds=duration(reference[key[1]]),solo_reference_seconds=solo_seconds,
                    overlap_seconds=duration(intersect(reference[key[1]],ivs)),solo_overlap_seconds=per_cluster[h]))
            speakers.append(dict(split=split,session=key[0],speaker=key[1],
                leakage_group=manifest[key[0]]['leakage_group'],initial_count=before[key[0]]['predicted_count'],
                duration=b['speaker_total_speaking_duration'],before_recall=b['speaker_recall'],after_recall=a['speaker_recall'],
                before_exact_miss=b['speaker_level_miss'],after_exact_miss=a['speaker_level_miss'],
                before_paper_miss=b['paper_missed_speaker'],after_paper_miss=a['paper_missed_speaker'],
                solo_reference_seconds=solo_seconds,best_solo_cluster=best_cluster,
                best_solo_cluster_seconds=per_cluster.get(best_cluster,0),
                best_solo_cluster_recall=per_cluster.get(best_cluster,0)/solo_seconds if solo_seconds else None,
                best_solo_cluster_assigned_reference=after[key[0]]['mapping'].get(best_cluster)))
    frame=pd.DataFrame(session_rows);sp=pd.DataFrame(speakers);ut=pd.DataFrame(utterances)
    for split,g in frame.groupby('split',sort=False):
        s=sp[sp.split==split];u=ut[ut.split==split]
        summary.append(dict(split=split,recordings=len(g),parents=g.leakage_group.nunique(),
            before_DER=bootstrap_ratio(g,'before_error_seconds','reference_speaker_seconds'),
            after_DER=bootstrap_ratio(g,'after_error_seconds','reference_speaker_seconds'),
            paired_DER_delta=bootstrap_ratio(g,'error_delta_seconds','reference_speaker_seconds'),
            before_mean_JER=float(g.before_JER.mean()),after_mean_JER=float(g.after_JER.mean()),
            before_exact_misses=int(s.before_exact_miss.sum()),after_exact_misses=int(s.after_exact_miss.sum()),
            initially_missed_now_nonzero=int((s.before_exact_miss&~s.after_exact_miss).sum()),
            initially_missed_now_at_least_half=int((s.before_exact_miss&(s.after_recall>=.5)).sum()),
            newly_exact_missed=int((~s.before_exact_miss&s.after_exact_miss).sum()),
            before_paper_misses=int(s.before_paper_miss.sum()),after_paper_misses=int(s.after_paper_miss.sum()),
            before_utterance_misses=int((u.initial_recall<.05).sum()),after_utterance_misses=int(u.utterance_level_miss.sum()),
            coverage_gains=int(u.oracle_count_coverage_gain.sum()),coverage_damage=int(u.oracle_count_coverage_damage.sum()),
            byte_identical_unchanged_count_controls=int(g.identical_control.sum()),
            newly_exact_missed_initial_count_histogram={str(k):int(v) for k,v in s[(~s.before_exact_miss)&s.after_exact_miss].initial_count.value_counts().items()},
            count_strata=[dict(initial_count=int(k),recordings=len(z),paired_DER_delta=bootstrap_ratio(z,'error_delta_seconds','reference_speaker_seconds'),
                              improved=int((z.error_delta_seconds < -1e-7).sum()),worsened=int((z.error_delta_seconds > 1e-7).sum()))
                          for k,z in g.groupby('initial_count')] ))
    frame.to_csv('results/tables/sc_count_oracle_sessions.csv',index=False)
    sp.to_csv('results/tables/sc_count_oracle_speakers.csv',index=False)
    pd.DataFrame(cluster_rows).to_csv('results/tables/sc_count_oracle_cluster_assignment.csv',index=False)
    write_jsonl('results/failure_analysis/sc_count_oracle_utterances.jsonl',utterances)
    write_jsonl('results/failure_analysis/sc_count_oracle_speakers.jsonl',speakers)
    test=frame[frame.split=='test'];missed=sp[(sp.split=='test')&sp.before_exact_miss].copy()
    fig,axes=plt.subplots(1,2,figsize=(7.05,3),gridspec_kw={'width_ratios':[1,1.35]})
    rows=[]
    for i,k in enumerate(sorted(test.initial_count.unique())):
        g=test[test.initial_count==k]
        for j,(field,label,color) in enumerate([('before_error_seconds','Estimated count','#656D78'),('after_error_seconds','Oracle count','#0072B2')]):
            val,lo,hi=bootstrap_ratio(g,field,'reference_speaker_seconds')
            axes[0].bar(i+(j-.5)*.32,100*val,width=.3,color=color,label=label if i==0 else None)
            if lo is not None:axes[0].errorbar(i+(j-.5)*.32,100*val,yerr=[[max(0,100*(val-lo))],[max(0,100*(hi-val))]],fmt='none',ecolor='#222',capsize=2,lw=.8)
            rows.append(dict(panel='DER',initial_count=k,stage=label,value=val,ci_low=lo,ci_high=hi,n=len(g)))
    axes[0].set(xticks=range(3),xticklabels=[f'{k}\n(n={sum(test.initial_count==k)})' for k in [7,8,9]],xlabel='Initially estimated speaker count',ylabel='Diarization error (%)')
    axes[0].legend(frameon=False,fontsize=7,loc='upper left');axes[0].margins(y=.23)
    y=np.arange(len(missed))
    axes[1].barh(y,missed.after_recall*100,color='#0072B2',height=.62)
    for i,value in enumerate(missed.after_recall*100):
        axes[1].text(value+1.1,i,f'{value:.1f}',va='center',fontsize=6)
    labels=[]
    for _,r in missed.iterrows():
        labels.append(r.session.split('_session')[1].split('_')[0]+' / '+condition(r.session)+' / '+r.speaker)
        rows.append(dict(panel='Missed speaker',session=r.session,speaker=r.speaker,initial_count=r.initial_count,value=r.after_recall,n=1))
    axes[1].set(yticks=y,yticklabels=labels,xlabel='Mapped speech recall with oracle count (%)',xlim=(0,105))
    axes[1].tick_params(axis='y',labelsize=6.5);axes[1].invert_yaxis();axes[1].axvline(50,color='#999',ls=':',lw=.8)
    for ax in axes:ax.grid(axis='x' if ax is axes[1] else 'y',alpha=.16)
    fig.tight_layout()
    save(fig,'sc_count_oracle_intervention','Post-hoc count-only intervention with the original x-vector/NME clustering code on all 54 LibriCSS test recordings (nine parent sessions). The correct count of eight is explicitly supplied as oracle information; VAD, embeddings, cosine matrices, neighbor selection and clustering seed are unchanged. Left: pooled DER by initially inferred count, with 95% parent-cluster bootstrap intervals (2,000 resamples); every originally eight-count recording is a byte-identical negative control. Right: all nine initially completely missed speaker-recording instances; baseline recall is zero. Speaker labels use parent / overlap condition / reference ID; the dotted vertical line marks the50% speech-coverage criterion. Independent session-optimal assignments are necessary after reclustering, so changes are reference coverage diagnostics rather than fixed-ID recovery. Correct-count enforcement is not a deployable scheduler or full MCA reproduction.',pd.DataFrame(rows))
    result=dict(status='completed_posthoc_count_only_oracle',aggregate=summary,speaker_instances=len(sp),utterance_records=len(ut),
        protocol_sha256=digest(ROOT/'protocol.json'),analysis_sha256=digest(__file__),
        limitations=['All true counts are eight; no increasing-true-count generalization',
            'GT count is supplied; not an inference policy','Reclustering labels require independent optimal mapping',
            'Post-hoc intervention motivated by observed failures; not a new untouched test',
            'No speech extraction or word recognition is evaluated'])
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
