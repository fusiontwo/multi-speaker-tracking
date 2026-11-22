"""Measure how much granularity of channel selection matters on identical LibriCSS turns."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluation.io import digest
from experiments.figures import plt,save

SOURCE=Path('results/failure_analysis/spatial_channel_utterances.jsonl')
CFG=Path('configs/speaker_channel_choice.json')
OUT=Path('results/metrics/speaker_channel_choice')
ACT=['bypass','channel2','channel4','channel7']
NAMES=['Development fixed','Test fixed','By recording','By speaker in recording','By utterance','Earlier verified turns']


def best(gain,loss):
    return min(range(len(gain)),key=lambda a:(-int(gain[a]),int(loss[a]),a))


def choose_groups(sets,good,bad):
    out=np.zeros(len(good),dtype=int)
    for indices in sets:
        ix=np.asarray(indices)
        out[ix]=best(good[ix].sum(0),bad[ix].sum(0))
    return out


def history_choice(frame,good,bad,fixed):
    out=np.full(len(frame),fixed)
    for _,part in frame.groupby(['session','ground_truth_speaker']):
        closed=part.sort_values(['end','utterance_id'])
        ends=closed.end.to_numpy()
        ordered=closed.index.to_numpy()
        recovered=np.zeros(4,dtype=int);damage=np.zeros(4,dtype=int);seen=0;misses=0
        for row in part.sort_values(['start','utterance_id']).itertuples():
            while seen<len(ends) and ends[seen]<=row.start:
                i=ordered[seen];seen+=1
                recovered+=good[i];damage+=bad[i];misses+=int(frame.initial_miss.iat[i])
            if misses:
                out[row.Index]=best(recovered,damage)
    return out


def main():
    config=json.loads(CFG.read_text());OUT.mkdir(exist_ok=True)
    raw=pd.read_json(SOURCE,lines=True,dtype={'ground_truth_speaker':str})
    source_hash=digest(SOURCE)
    if len(raw)!=15069 or set(raw.action)!=set(ACT[1:]) or raw.duplicated(['utterance_id','action']).any():
        raise ValueError('Unexpected matched subsets')
    def population(which):
        group=raw[raw.split.eq(which)]
        cols=['utterance_id','session','ground_truth_speaker','leakage_group','start','end','initial_miss','initial_mapped_activity_recall','overlap_ratio']
        frame=group[group.action.eq('channel2')][cols].sort_values('utterance_id').reset_index(drop=True)
        result=[]
        for value in ('recovery_success','damaged_previous_activity'):
            pivot=group.pivot(index='utterance_id',columns='action',values=value).loc[frame.utterance_id,ACT[1:]]
            if pivot.isna().any().any():raise ValueError('Incomplete action matrix')
            result.append(np.column_stack([np.zeros(len(frame),dtype=bool),pivot.to_numpy(bool)]))
        return frame,*result
    dev,dg,db=population('dev');test,good,bad=population('test')
    if set(dev.leakage_group)&set(test.leakage_group) or len(dev)!=544 or len(test)!=4479 or test.initial_miss.sum()!=301:
        raise ValueError('Registered split mismatch')
    fixed=best(dg.sum(0),db.sum(0))
    choices=[np.full(len(test),fixed),np.full(len(test),best(good.sum(0),bad.sum(0))),
        choose_groups(test.groupby('session').indices.values(),good,bad),
        choose_groups(test.groupby(['session','ground_truth_speaker']).indices.values(),good,bad),
        np.array([best(g,b) for g,b in zip(good,bad)]),history_choice(test,good,bad,fixed)]
    cost=raw[raw.split.eq('test')].groupby(['session','action']).runtime
    if cost.nunique().max()!=1:raise ValueError('Full-recording times disagree')
    cost=cost.first()
    decisions=[];totals=[];rows=np.arange(len(test));cube={}
    for name,selection in zip(config['levels'],choices):
        table=test.copy();table['level']=name;table['action']=np.asarray(ACT)[selection]
        table['recovered']=good[rows,selection];table['damaged']=bad[rows,selection]
        used={(sid,act) for sid,act in zip(table.session,table.action) if act!='bypass'}
        totals.append(dict(level=name,turns=len(test),initially_missed=int(test.initial_miss.sum()),
            initially_covered=int(test.initial_mapped_activity_recall.ge(.5).sum()),recoveries=int(table.recovered.sum()),
            damages=int(table.damaged.sum()),recording_actions=len(used),offline_union_recording_cost_s=float(sum(cost.loc[key] for key in sorted(used)))))
        cube[name]=table.groupby('leakage_group').recovered.sum().to_numpy()
        decisions.append(table)
    by_speaker=[]
    misses=test[test.initial_miss]
    for (session,speaker),group in misses.groupby(['session','ground_truth_speaker']):
        gains=good[group.index,1:].sum(0);leaders=np.flatnonzero(gains==gains.max())
        by_speaker.append(dict(session=session,speaker=speaker,parent=group.leakage_group.iat[0],misses=len(group),**dict(zip(ACT[1:],map(int,gains))),
            unique_leader=(ACT[1+int(leaders[0])] if len(leaders)==1 else None),sole_upper_bound=int(gains.max())))
    speaker=pd.DataFrame(by_speaker);speaker.to_csv(OUT/'speaker_subset_success.csv',index=False)
    pd.concat(decisions).to_csv(OUT/'turn_decisions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    table=pd.DataFrame(totals);table.to_csv(OUT/'selection.csv',index=False)
    diff=cube['recording_speaker_oracle']-cube['recording_oracle']
    den=misses.groupby('leakage_group').size().to_numpy()
    if len(den)!=9 or (diff<0).any():raise ValueError('Nested choice should preserve recovered turns')
    ix=np.random.default_rng(config['seed']).integers(0,len(diff),(3000,len(diff)))
    ci=np.quantile(diff[ix].sum(1)/den[ix].sum(1),[.025,.975]).tolist()
    fig,axes=plt.subplots(1,2,figsize=(6.6,2.9),sharey=True,layout='constrained')
    y=np.arange(len(table))
    for ax,key,label,color in zip(axes,['recoveries','damages'],['Initially missed turns recovered','Previously covered turns lost'],['#176582','#A94A2B']):
        ax.hlines(y,0,table[key],color=color,lw=1.1,alpha=.6)
        ax.scatter(table[key],y,c=color,s=25,zorder=3)
        for i,val in enumerate(table[key]):ax.annotate(str(val),(val,i),xytext=(5,0),textcoords='offset points',va='center',fontsize=8)
        ax.set(xlabel=label,yticks=y,yticklabels=NAMES,ylim=(len(y)-.5,-.5),xlim=(-1,max(4,table[key].max()*1.2)))
        ax.grid(axis='x',lw=.6,color='.9')
    save(fig,'libricss_speaker_channel_choice','Channel-subset actions on all 4,479 LibriCSS test utterances using a fixed session speaker mapping. Recovery requires at least 50% coverage after an initial miss below 5%. Damage crosses below 50% from an initially covered turn. Test-fixed, recording, speaker and utterance choices are retrospective upper bounds for recovery with damage as a tiebreaker. Earlier verified turns use privileged prior outcomes of the same speaker. Subset actions process complete recordings.',table)
    result=dict(source_sha256=source_hash,config_sha256=digest(CFG),source=digest(__file__),profiles=totals,dev_fixed=ACT[fixed],
        speaker_recordings_with_misses=len(speaker),with_multiple_misses=int(speaker.misses.ge(2).sum()),
        unique_leaders_repeated=speaker[speaker.misses.ge(2)].unique_leader.value_counts().to_dict(),
        extra_recoveries_speaker_vs_record=int(diff.sum()),paired_parent_CI95_fraction_of_misses=ci,
        evidence={p.name:digest(p) for p in [OUT/'speaker_subset_success.csv',OUT/'turn_decisions.csv.gz',OUT/'selection.csv']})
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(table.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
