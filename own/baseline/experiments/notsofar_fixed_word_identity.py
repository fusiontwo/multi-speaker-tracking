"""Score frozen continuous ASR with the initial speaker identities held across diarizers."""
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest, read_jsonl
from experiments.figures import plt, save as figure
from experiments.libricss_identity_recovery import align_to_initial
from experiments.notsofar_native_actions import fixed_words
from experiments.notsofar_word_attribution import timed_reference
from scripts.serial_experiments import save


ROOT=Path('results/metrics')
BASE=ROOT/'notsofar_timed_asr/test'
PRIOR=ROOT/'notsofar_word_failure'
OUT=Path('results/recovery_oracle/notsofar_fixed_word_identity')
MODELS=('baseline','hybrid_alpha1','hybrid_alpha2','eda_baseline')
RULES=('anchored','attributed_only')


def grade(s, native, predictions, existing, insertions):
    sid=s['session']
    folder=BASE/sid
    receipt=json.loads((folder/'word_scores.json').read_text())
    path=folder/'assigned_words.jsonl.gz'
    if digest(path)!=receipt['files'][path.name] or digest(folder/'word_scores.json')!=native['receipts'][sid]:
        raise ValueError('Changed time-aligned ASR input')
    words=defaultdict(list)
    with gzip.open(path,'rt') as file:
        for line in file:
            row=json.loads(line)
            profile=row.pop('profile')
            if profile in MODELS:
                words[profile].append(row)
    anchor={h:r for r,h in receipt['conditions']['baseline']['tcpWER']['assignment'] if r is not None and h is not None}
    initial=predictions['baseline'][sid]
    ref=timed_reference(s)
    results=existing[['utterance','session','reference_speaker','recording','start','end','reference_words','overlap_ratio']].copy().set_index('utterance')
    counts=[]
    links={}
    for action in MODELS:
        pred=predictions[action][sid]
        if pred['recording']!=initial['recording'] or pred['audio_seconds']!=initial['audio_seconds']:
            raise ValueError('Activity predictions do not share the recording')
        base_words=[(r['words'],r['start_time'],r['end_time']) for r in words['baseline']]
        if base_words!=[(r['words'],r['start_time'],r['end_time']) for r in words[action]]:
            raise ValueError('Hypothesis words or times differ')
        if action=='baseline':
            association={r['speaker']:r['speaker'] for r in initial['segments']}
            mapping=anchor.copy()
        else:
            association,mapping=align_to_initial(initial['segments'],pred['segments'],[[0.,initial['audio_seconds']]],anchor)
        if 'unassigned' in anchor:
            mapping['unassigned']=anchor['unassigned']
        links[action]=dict(predicted_to_baseline=association,scoring_map=mapping,initial_lexical_assignment=anchor)
        for rule in RULES:
            ids={k:v for k,v in mapping.items() if rule=='anchored' or k!='unassigned'}
            per,extra=fixed_words(ref,words[action],ids,5.)
            if set(per)!=set(results.index):
                raise ValueError('Timed reference turn set changed')
            totals=pd.DataFrame.from_dict(per,orient='index').reindex(columns=['correct','del','sub']).fillna(0).astype(int)
            if not totals.sum(axis=1).reindex(results.index).equals(results.reference_words):
                raise ValueError('Timed word denominator changed')
            label=rule+'_'+action
            results[label]=totals.correct.eq(totals.sum(axis=1))
            results[label+'_correct_words']=totals.correct
            errors=int(totals['del'].sum()+totals['sub'].sum()+len(extra))
            if rule=='anchored' and action=='baseline':
                old=existing.set_index('utterance').baseline
                if errors!=receipt['conditions']['baseline']['tcpWER']['errors'] or not results[label].eq(old).all():
                    raise ValueError('Baseline does not reproduce independent native word alignment')
            counts.append(dict(session=sid,rule=rule,action=action,reference_words=len(ref),recognized_words=len(words[action]),
                correct=int(totals.correct.sum()),deletions=int(totals['del'].sum()),substitutions=int(totals['sub'].sum()),
                insertions=len(extra),unassigned=sum(w['speaker']=='unassigned' for w in words[action]),errors=errors))
            for item in extra:
                insertions.write(json.dumps(dict(rule=rule,action=action,**item))+'\n')
    return results.reset_index(),counts,links


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    native=json.loads((BASE/'summary.json').read_text())
    previous=json.loads((PRIOR/'summary.json').read_text())
    data=PRIOR/'per_utterance.csv.gz'
    if native['meetings']!=129 or digest(data)!=previous['matrix_sha256']:
        raise ValueError('Complete source cohort required')
    matrix=pd.read_csv(data)
    manifests=Path('results/manifests/sessions.jsonl')
    sessions={s['session']:s for s in read_jsonl(manifests) if s['dataset']=='notsofar' and s['split']=='test'}
    paths={a:ROOT/'beyond_der_local'/a/'notsofar/predictions.jsonl' for a in MODELS}
    preds={a:{p['session']:p for p in read_jsonl(path)} for a,path in paths.items()}
    if any(set(p)!=set(native['receipts']) for p in preds.values()):
        raise ValueError('Incomplete fixed-model predictions')
    tables=[]; scores=[]; mappings={}
    igz=OUT/'insertions.jsonl.gz'
    with gzip.open(igz.with_suffix('.tmp'),'wt') as extra:
        for sid,rows in matrix.groupby('session',sort=True):
            out,summary,links=grade(sessions[sid],native,preds,rows,extra)
            tables.append(out);scores.extend(summary);mappings[sid]=links
    igz.with_suffix('.tmp').replace(igz)
    df=pd.concat(tables,ignore_index=True)
    if len(df)!=previous['utterances'] or len(mappings)!=129:
        raise ValueError('Incomplete fixed-assignment evaluation')
    frame=OUT/'per_utterance.csv.gz'
    df.to_csv(frame,index=False,compression={'method':'gzip','mtime':0})
    save(OUT/'identity_links.json',mappings)
    pd.DataFrame(scores).to_csv(OUT/'meeting_word_errors.csv',index=False)
    summaries=[]
    for rule in RULES:
        first=df[rule+'_baseline']
        success=df[[rule+'_'+a for a in MODELS]].copy()
        success.columns=list(MODELS)
        gain=success.mul(~first,axis='index')
        meeting=gain.assign(union=gain.any(axis=1),initially_incomplete=~first,session=df.session).groupby('session').sum()
        boot=meeting.to_numpy()[np.random.default_rng(2026).integers(0,len(meeting),(4000,len(meeting)))].sum(1)
        gap=(boot[:,-2]-boot[:,:len(MODELS)].max(axis=1))/boot[:,-1]
        summaries.append(dict(rule=rule,initially_incomplete=int((~first).sum()),initially_covered=int(first.sum()),
            union=int(gain.any(axis=1).sum()),best_fixed=int(gain.sum().max()),extra_fraction_ci95=np.quantile(gap,[.025,.975]).tolist(),
            actions=[dict(action=a,recovered=int(gain[a].sum()),damaged=int((first&~success[a]).sum()),
                          unique=int((gain[a]&gain.sum(axis=1).eq(1)).sum())) for a in MODELS]))
    prior=[r for r in previous['conditions'] if r['condition']=='all' and r['action'] in MODELS]
    comparison=pd.DataFrame([dict(rule=rule,**{k:r[k] for k in ('action','recovered','damaged')})
        for rule,records in [('independent',prior)]+[(s['rule'],s['actions']) for s in summaries] for r in records])
    colors=['#73767e','#1e6777','#a4563c']
    fig,axes=plt.subplots(1,2,figsize=(6.6,2.95),layout='constrained',sharey=True)
    for ax,metric in zip(axes,['recovered','damaged']):
        for j,(rule,label) in enumerate([('independent','Rematch'),('anchored','Fixed ID'),('attributed_only','Fixed, assigned only')]):
            vals=comparison[comparison.rule==rule].set_index('action').loc[list(MODELS[1:]),metric]
            ax.plot(vals,np.arange(3)+(j-1)*.16,linestyle='none',marker=['o','s','^'][j],ms=5,color=colors[j],label=label)
        ax.set_xlabel('Reference turns');ax.set_title(metric.capitalize());ax.grid(axis='x',alpha=.2);ax.set_xlim(left=0)
    axes[0].set_yticks(range(3),['TA hybrid α=1','TA hybrid α=2','EDA']);axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(),ncols=3,loc='outside lower center',frameon=False,fontsize=7)
    name='notsofar_word_identity_alignment'
    figure(fig,name,'Reference turns gaining or losing complete timed-reference-word coverage on 129 NOTSOFAR meetings. Every action uses the same original microphone and Kaldi words. Rematch uses a separate optimal speaker permutation per action. Fixed ID uses overlap between predicted activities and freezes the baseline lexical assignment, including its unassigned stream. Assigned only also prevents unsupported words from receiving a speaker identity. Each rule uses its own baseline. Extra hypothesis words are counted separately.',comparison)
    save(OUT/'summary.json',dict(meetings=len(mappings),utterances=len(df),timed_words=int(df.reference_words.sum()),rules=summaries,figure=name,
        inputs={str(path):digest(path) for path in [BASE/'scoring_complete.json',PRIOR/'summary.json',manifests,*paths.values()]},
        outputs={p.name:digest(p) for p in [frame,igz,OUT/'identity_links.json',OUT/'meeting_word_errors.csv']},
        scope='Post-hoc association sensitivity. Reference speaker mapping is learned only for scoring the initial hypothesis. Alternative tracks are associated to predicted baseline activity using full recording times. A genuinely new speaker absent from the initial identity set has no path to recovery under this rule. Fixed IDs use future audio. Coverage excludes insertions, whose native timestamps are preserved. No audio or decoded token changes.',code_sha256=digest(__file__)))


if __name__=='__main__':
    main()
