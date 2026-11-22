"""Measure recovery across the two challenge arrays with predicted speaker identities held fixed."""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from evaluation.intervals import by_speaker, duration, intersect
from evaluation.io import digest, read_jsonl
from evaluation.metrics import diarization
from evaluation.records import ground_truth_records
from experiments.figures import plt, save as save_figure
from scripts.notsofar_challenge_roster import MANIFEST, OUT as DEVICES
from scripts.serial_experiments import save

OUT = Path('results/metrics/notsofar_device_identity')
LABEL = {'baseline':'TA', 'hybrid_alpha1':'TA hybrid α=1', 'hybrid_alpha2':'TA hybrid α=2', 'eda_baseline':'EDA'}


def read(path):
    return json.loads(path.read_text())


def summarize(frame, sessions, draws):
    rows=[]
    for name, group in frame.groupby('profile'):
        strata = {
            'all': group,
            'speaker <10 s': group[group.speaker_seconds < 10],
            'speaker ≥10 s': group[group.speaker_seconds >= 10],
            'zero overlap': group[group.overlap_ratio <= 1e-8],
            'partial overlap': group[group.overlap_ratio.between(1e-8,1-1e-8,inclusive='neither')],
            'full overlap': group[group.overlap_ratio >= 1-1e-8],
            'first appearance': group[group.first_appearance],
            'reappearance': group[~group.first_appearance],
        }
        for condition, subset in strata.items():
            for choice, coverage in [('independent','rockfall'), ('predicted','fixed_identity')]:
                a,b=subset.plaza,subset[coverage]
                flags=pd.DataFrame(dict(session=subset.session, turns=1,missed=a.lt(.05),recovered=a.lt(.05)&b.ge(.5),
                    covered=a.ge(.5),damaged=a.ge(.5)&b.lt(.5),same_good=a.ge(.5)&b.ge(.5)))
                base=flags.groupby('session').sum().reindex(sessions,fill_value=0)
                counts=base.sum();boot=base[['recovered','missed']].to_numpy()[draws].sum(1)
                eligible=boot[:,1]>0
                interval=np.quantile(boot[eligible,0]/boot[eligible,1],[.025,.975]).tolist() if eligible.any() and (base.missed>0).sum()>=2 else [None,None]
                rows.append(dict(profile=name,condition=condition,identity=choice,**counts.astype(int).to_dict(),
                    affected_meetings=int((base.missed>0).sum()),recovery_rate=counts.recovered/counts.missed if counts.missed else None,
                    interval_low=interval[0],interval_high=interval[1]))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    source=DEVICES/'summary.json'
    paired=DEVICES/'paired_activity.csv.gz'
    if read(source)['turns_sha256']!=digest(paired):raise ValueError('Paired device data changed')
    parent=DEVICES/'diarization_complete.json'
    sessions={s['session']:s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar' and s['split']=='test'}
    roster={}
    for k in read(parent)['devices']:
        sid,device=k.split('/')
        roster.setdefault(sid,[]).append(device)
    ids=sorted(roster)
    if len(ids)!=80:raise ValueError('Incomplete original challenge roster')
    protocol=dict(source_sha256=digest(source),recordings_sha256=digest(parent),code_sha256=digest(__file__),
        miss_threshold=.05,recovery_threshold=.5,bootstrap_meetings=2000,seed=2026,
        choices='Predict Rockfall-to-Plaza identity by maximum positive overlap of native full-clock predictions. Compose with the fixed Plaza evaluation mapping. No new ID. The independently reference-matched comparison has access to truth. Pairwise UEM and reference turn boundaries are used in evaluation.',
        strata='Exploratory follow-up of scored data. All four profiles. First appearance is the first reference turn of that speaker. <10 s total union speech follows Yamaguchi, arXiv:2611.19160. No test tuning, alignment or system parameter changes.')
    pp=OUT/'protocol.json'
    if pp.is_file() and read(pp)!=protocol:raise ValueError('Different registered analysis')
    save(pp,protocol)
    comparisons=pd.read_csv(paired).set_index(['session','baseline_prediction','utterance_id'],verify_integrity=True).sort_index()
    records=[];matches=[]
    for sid in ids:
        devices=sorted(roster[sid]);plaza,rock=devices
        if plaza!='mc_plaza_0' or not rock.startswith('mc_rockfall_'):raise ValueError('Unexpected assigned device')
        loc=DEVICES/'predictions'/sid
        a,b=[read(loc/d/'profiles.json') for d in devices]
        am,bm=[read(loc/d/'metrics.json') for d in devices]
        session=sessions[sid];turns=ground_truth_records(session)
        for name in LABEL:
            # Only the two predictions and their common recording clock enter this assignment.
            t=time.perf_counter()
            span=[[0.,min(am[name]['audio_seconds'],bm[name]['audio_seconds'])]]
            mapping=diarization(a[name]['segments'],b[name]['segments'],span)['mapping']
            matching_seconds=time.perf_counter()-t
            linked={k:am[name]['mapping'][v] for k,v in mapping.items() if v in am[name]['mapping']}
            hyp=by_speaker(b[name]['segments'],session['uem'])
            inverse={gt:hyp[k] for k,gt in linked.items()}
            if len(inverse)!=len(linked):raise ValueError('Conflicting speaker identities')
            matches.append(dict(session=sid,profile=name,device=rock,predicted_mapping=mapping,fixed_scoring_map=linked,
                plaza_reference_map=am[name]['mapping'],rockfall_reference_map=bm[name]['mapping'],mapping_seconds=matching_seconds))
            cohort=comparisons.loc[(sid,name)]
            for u in turns:
                key=u['utterance_id'];cor=cohort.loc[key]
                intervals=intersect([[u['start'],u['end']]],session['uem'])
                cov=duration(intersect(intervals,inverse.get(u['ground_truth_speaker'],[])))/u['scored_duration']
                records.append(dict(session=sid,profile=name,device=rock,utterance_id=key,speaker=u['ground_truth_speaker'],
                    speaker_seconds=u['speaker_total_speaking_duration'],overlap_ratio=u['overlap_ratio'],first_appearance=u['first_appearance'],
                    plaza=cor.mapped_activity_recall_plaza,rockfall=cor.mapped_activity_recall_rockfall,fixed_identity=cov))
    frame=pd.DataFrame(records)
    if len(frame)!=len(comparisons) or frame.duplicated(['session','profile','utterance_id']).any():raise ValueError('Turn mismatch')
    save(OUT/'mappings.json',matches)
    links=OUT/'turns.csv.gz';frame.to_csv(links,index=False,compression={'method':'gzip','mtime':0})
    draws=np.random.default_rng(2026).integers(0,80,(2000,80))
    stats=summarize(frame,ids,draws);tab=OUT/'conditions.csv';stats.to_csv(tab,index=False)
    allrows=stats[stats.condition.eq('all')]
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.65),layout='constrained')
    for i,name in enumerate(LABEL):
        for choice,shift,col,mark in [('independent',-.12,'#7b7784','s'),('predicted',.12,'#206b79','o')]:
            row=allrows[allrows.profile.eq(name)&allrows.identity.eq(choice)].iloc[0]
            v=100*row.recovery_rate
            axes[0].hlines(i+shift,100*row.interval_low,100*row.interval_high,color=col,lw=1.4)
            axes[0].scatter(v,i+shift,color=col,marker=mark,s=17,label=({'independent':'Reference rematch','predicted':'Predicted ID link'}[choice]) if i==0 else None)
            axes[1].scatter(100*row.damaged/row.covered,i+shift,color=col,marker=mark,s=17)
    for ax,title in zip(axes,['Initially missed turns recovered','Initially covered turns lost']):
        ax.set(yticks=range(len(LABEL)),yticklabels=list(LABEL.values()) if ax is axes[0] else [],xlabel='Share of eligible turns (%)',title=title)
        ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    axes[0].legend(frameon=False,fontsize=6.4,loc='best')
    save_figure(fig,'notsofar_cross_device_identity','Same 80 NOTSOFAR meetings and four locally trained diarizers. A Plaza turn is missed below 5% mapped activity recall and covered at 50% or higher. Left, the fraction of Plaza misses covered by Rockfall. Right, the fraction of covered Plaza turns falling below 50% after replacement. Squares match each device independently to the reference. Circles link Rockfall predictions to existing Plaza output IDs using only their temporal overlap; the Plaza reference mapping is fixed for scoring. Error bars on recovery resample paired meetings. The analysis uses complete recording timelines.',allrows)
    save(OUT/'summary.json',dict(meetings=80,profiles=len(LABEL),turns_per_profile=frame.utterance_id.nunique(),
        all_conditions=allrows.to_dict('records'),ledger_sha256=digest(links),table_sha256=digest(tab),mappings_sha256=digest(OUT/'mappings.json'),
        protocol_sha256=digest(pp),scope=protocol['choices']))


if __name__=='__main__':main()
