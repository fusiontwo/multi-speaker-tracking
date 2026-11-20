"""Long-form diagnostics, retaining global mapping and explicitly ambiguous failure causes."""
import collections,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];B=R.parents[1];sys.path.insert(0,str(B/'src'))
from motivation.metrics import activity

def aggregate(rows):
    n=sum(x['n_words'] for x in rows)
    return dict(utterances=len(rows),words=n,matched_wer_diagnostic=sum(x['substitutions']+x['deletions']+x['insertions'] for x in rows)/max(n,1),
        matched_deletion_rate=sum(x['deletions'] for x in rows)/max(n,1),empty_rate=sum(x['empty'] for x in rows)/max(len(rows),1),
        activity_recall50=sum(x['coverage']>=.5 for x in rows)/max(len(rows),1),speaker_activity_recall50=sum(x['speaker_coverage']>=.5 for x in rows)/max(len(rows),1))

def main():
    summaries=[];spkrows=[];time_rows=[];conditions=[];failures=[];tracking=[];paired=[];grouped=collections.defaultdict(dict)
    for p in sorted((R/'results/baselines').glob('*.json')):
        x=json.loads(p.read_text());grouped[x['scene']][x['variant']]=x;rows=x['rows'];duration=max(s['end'] for s in x['diar'])
        refs=rows;ar,rs=activity(refs,duration);ah,hs=activity(x['diar'],duration)
        costs=[r.get('wall_seconds',r['asr']['seconds']+r['enhance_seconds']) for r in x['segments']]
        summaries.append(dict(scene=x['scene'],method=x['variant'],cpwer=x['cpwer']['cpwer'],der=x['diar_metrics']['der'],jer=x['diar_metrics']['jer'],
            inventory_recall=x['diar_metrics']['speaker_inventory_recall'],reference_speakers=len(rs),predicted_speakers=len(hs),speaker_count_error=len(hs)-len(rs),
            total_seconds=x['baseline_seconds'],rtf=x['rtf'],p95_offline_segment_s=float(np.percentile(costs,95)),p99_offline_segment_s=float(np.percentile(costs,99)),
            processing_errors=sum(r.get('error') is not None for r in x['segments']),**aggregate(rows)))
        for sp in rs:
            rr=sorted([r for r in rows if r['speaker']==sp],key=lambda r:r['start']);spkrows.append(dict(scene=x['scene'],method=x['variant'],speaker=sp,**aggregate(rr)))
            dominant=[];reentry=[]
            for i,u in enumerate(rr):
                a=int(u['start']*100);b=min(ah.shape[1],int(np.ceil(u['end']*100)));overlap=ah[:,a:b].sum(1)
                label=hs[int(overlap.argmax())] if len(overlap) and overlap.max()>=max(1,(b-a)*.2) else None
                dominant.append(label)
                if i and u['start']-rr[i-1]['end']>=30:reentry.append(u)
            seq=[v for v in dominant if v is not None]
            tracking.append(dict(scene=x['scene'],method=x['variant'],speaker=sp,distinct_dominant_labels=len(set(seq)),
                dominant_label_switches=sum(a!=b for a,b in zip(seq,seq[1:])),uncovered_turns=dominant.count(None),
                returns_after_30s=len(reentry),return_empty=sum(u['empty'] for u in reentry),
                definition='Diagnostic dominant temporal-overlap label per reference turn; not a standardized identity-switch metric.'))
        for k in range(3):
            rr=[r for r in rows if min(2,int(r['start']/max(duration,1)*3))==k];time_rows.append(dict(scene=x['scene'],method=x['variant'],time_third=k,**aggregate(rr)))
        for label,select in [('short_le1s',lambda u:u['end']-u['start']<=1),('long_ge10s',lambda u:u['end']-u['start']>=10),
                             ('any_overlap',lambda u:u.get('overlap_fraction',0)>0),('no_overlap',lambda u:u.get('overlap_fraction',0)==0)]:
            conditions.append(dict(scene=x['scene'],method=x['variant'],condition=label,**aggregate([r for r in rows if select(r)])))
        for u in rows:
            if u['coverage']<.5:cat='activity_or_segmentation_miss'
            elif u['speaker'] not in x['diar_metrics']['mapping'].values():cat='missing_speaker_inventory'
            elif u['speaker_coverage']<.5:cat='speaker_attribution_or_local_activity_error'
            elif u['empty']:cat='ambiguous_separation_or_ASR_deletion'
            elif not u['success']:cat='lexical_or_attribution_error'
            else:cat='matched_success'
            failures.append(dict(scene=x['scene'],method=x['variant'],utterance=u['id'],speaker=u['speaker'],start=u['start'],end=u['end'],
                category=cat,reference=u['text'],hypothesis=u['hypothesis'],wer=u['wer'],empty=u['empty'],coverage=u['coverage'],speaker_coverage=u['speaker_coverage']))
    for scene,variants in grouped.items():
        base=variants.get('raw_segments')
        if base is None:continue
        lookup={u['id']:u for u in base['rows']}
        for method,x in variants.items():
            if method in ['raw_segments','single_full']:continue
            recovered=harmed=0;delta=0
            for u in x['rows']:
                b=lookup[u['id']];recovered+=int(not b['success'] and u['success']);harmed+=int(b['success'] and not u['success'])
                delta+=(b['substitutions']+b['deletions']+b['insertions'])-(u['substitutions']+u['deletions']+u['insertions'])
            paired.append(dict(scene=scene,base='raw_segments',method=method,recovered=recovered,harmed=harmed,net_recovery=recovered-harmed,
                matched_word_errors_removed=delta,cpwer_delta=x['cpwer']['cpwer']-base['cpwer']['cpwer'],success_definition='matched utterance WER <= 0.2; diagnostic time/speaker matching'))
    for name,data in [('baseline_summary',summaries),('per_speaker',spkrows),('by_time',time_rows),('by_condition',conditions),('failure_taxonomy',failures),('speaker_tracking',tracking),('enhancement_harm',paired)]:
        pd.DataFrame(data).to_csv(R/f'results/{name}.csv',index=False)
    if summaries:
        df=pd.DataFrame(summaries);fig,ax=plt.subplots(figsize=(10,4));labels=(df.scene+' / '+df.method).tolist();ax.bar(np.arange(len(df)),df.cpwer*100);ax.set_xticks(np.arange(len(df)),labels,rotation=70,ha='right');ax.set_ylabel('Full-input cpWER (%)');fig.tight_layout();fig.savefig(R/'plots/longform_baselines.png',dpi=150);plt.close(fig)
    print('SCORED',[(x['scene'],x['method'],x['cpwer']) for x in summaries],flush=True)

if __name__=='__main__':main()
