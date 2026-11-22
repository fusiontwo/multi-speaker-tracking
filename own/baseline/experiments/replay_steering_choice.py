"""Compare complete overlap strata on matching target transcripts and a measured compute budget."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest,read_jsonl,write_jsonl
from experiments.figures import plt,save
from experiments.replay_patse_scoring import minimum_errors,count
from experiments.replay_processing_budget import take
from experiments.replay_verified_words import MIX,transcript
from experiments.replay_matched_actions import GEOM

CONFIG=Path('configs/replay_steering_choice.json')
BASE=Path('results/metrics/replay_steering_choice')
ACTIONS=('empirical','geometry')


def choose(cost,gain,capacity):
    """Multiple-choice integer knapsack with a no-op and one traceback byte per state."""
    cost=np.asarray(cost,dtype=int);gain=np.asarray(gain,dtype=int)
    if cost.shape!=gain.shape or cost.ndim!=2 or np.any(cost<=0) or capacity<0 or cost.shape[1]>254:
        raise ValueError('Positive costs and matched two-dimensional inputs required')
    old=np.zeros(capacity+1,dtype=np.int64)
    trace=[]
    for fees,rewards in zip(cost,gain):
        new=old.copy();options=np.zeros(capacity+1,dtype=np.uint8)
        for col,(fee,reward) in enumerate(zip(fees,rewards)):
            if fee>capacity or reward<=0:continue
            proposed=old[:-fee]+reward;better=proposed>new[fee:]
            new[fee:][better]=proposed[better];options[fee:][better]=col+1
        trace.append(options);old=new
    picks=[]
    for i in range(len(trace)-1,-1,-1):
        code=int(trace[i][capacity])
        if code:
            picks.append((i,code-1));capacity-=cost[i,code-1]
    return picks


def score(condition,expected,arrays,refs,verified,config):
    dest=BASE/condition;dest.mkdir(exist_ok=True,parents=True)
    recording_rows=[];utterances=[];evidence={}
    for key in sorted(arrays):
        name=Path(key).stem+'.json'
        path=MIX/'recordings'/name;gpath=GEOM/'recordings'/name
        old=json.loads(path.read_text());new=json.loads(gpath.read_text())
        if (old['input_sha256']!=new['input_sha256'] or old['asr']['raw']!=new['asr']['raw'] or
            new['raw_receipt_sha256']!=digest(path) or new['protocol_sha256']!=digest(GEOM/'inference_protocol.json')):
            raise ValueError('Unmatched original control or geometric input')
        evidence[key]=[digest(path),digest(gpath)]
        targets=refs[key]
        ordered=sorted(targets)
        truth=[targets[k]['reference'] for k in ordered]
        raw=minimum_errors(truth,[old['asr']['raw']['hypothesis']])
        entry=dict(recording=key,session=old['session'],sha=old['input_sha256'],words=sum(map(len,truth)),
                   raw_errors=raw,roster=len(ordered),seconds=old['duration'])
        for tag,r in zip(ACTIONS,(old,new)):
            entry[tag+'_errors']=minimum_errors(truth,[r['asr'][k]['hypothesis'] for k in ordered])
            entry[tag+'_extra_s']=sum(r['targets'][k]['seconds']+r['asr'][k]['vad_seconds']+
                                      r['asr'][k]['asr_seconds'] for k in ordered)
        recording_rows.append(entry)
        for u in verified.get(key,[]):
            slot=u['slot']
            hyp,ambiguous=transcript(new['asr'][slot]['segments'],u['start_s'],u['end_s'])
            ge=count(u['reference'],hyp)['errors']
            utterances.append(dict(session=old['session'],recording=key,speaker=u['speaker'],slot=slot,source_uid=u['utterance'],
                start_s=u['start_s'],end_s=u['end_s'],source_sha256=u['original_sha256'],reference=u['reference'],
                raw_words=u['raw_hypothesis'],empirical_words=u['extracted_hypothesis'],geometry_words=hyp,
                raw_errors=u['raw_errors'],empirical_errors=u['after_errors'],geometry_errors=ge,raw_exact=u['raw_errors']==0,
                empirical_exact=u['after_errors']==0,geometry_exact=ge==0,overlap_fraction=u['overlap_fraction'],
                raw_uncertain=u['raw_boundary_ambiguous'],empirical_uncertain=u['extracted_boundary_ambiguous'],
                geometry_uncertain=ambiguous,clear=u['unambiguous'] and not ambiguous))
    t=pd.DataFrame(recording_rows).sort_values('sha').reset_index(drop=True)
    if len(t)!=4*expected or t.session.nunique()!=expected:raise ValueError('Incomplete physical placements')
    t.to_csv(dest/'recordings.csv',index=False);write_jsonl(dest/'utterances.jsonl',utterances)
    source=dest/'recording_receipts.json';source.write_text(json.dumps(evidence,indent=2)+'\n')
    secs=t[[a+'_extra_s' for a in ACTIONS]].to_numpy()
    gains=t.raw_errors.to_numpy()[:,None]-t[[a+'_errors' for a in ACTIONS]].to_numpy()
    fees=np.ceil(secs/config['extra_time_quantum_s']).astype(int)
    maximal=int(fees.max(axis=1).sum());budgets=[];picked=[]
    def record(method,fraction,cap,picks):
        gain=int(sum(gains[i,j] for i,j in picks));used=int(sum(fees[i,j] for i,j in picks))
        if used>cap or len({i for i,j in picks})!=len(picks):raise ValueError('Invalid one-action-per-recording budget')
        cp=(t.raw_errors.sum()-gain)/t.words.sum()
        budgets.append(dict(method=method,fraction=fraction,capacity_ticks=cap,used_ticks=used,
            charged_s=used*config['extra_time_quantum_s'],actual_extra_s=sum(secs[i,j] for i,j in picks),
            saved_errors=gain,cpWER=cp,selected=len(picks),harmed=sum(gains[i,j]<0 for i,j in picks)))
        picked.append(dict(method=method,fraction=fraction,picks=[dict(recording=t.recording.iloc[i],action=ACTIONS[j]) for i,j in picks]))
    for fraction in config['budget_fractions']:
        cap=int(np.floor(fraction*maximal));record('Raw',fraction,cap,[])
        for j,tag in enumerate(ACTIONS):
            record('Fixed '+tag,fraction,cap,[(i,j) for i in take(range(len(t)),fees[:,j],cap)])
            solo=choose(fees[:,j:j+1],gains[:,j:j+1],cap)
            record('Oracle '+tag,fraction,cap,[(i,j) for i,_ in solo])
        record('Oracle both',fraction,cap,choose(fees,gains,cap))
    policies=pd.DataFrame(budgets);policies.to_csv(dest/'budgets.csv',index=False);write_jsonl(dest/'selected.jsonl',picked)
    for _,v in policies.groupby('fraction'):
        if v[v.method=='Oracle both'].saved_errors.iloc[0]!=v.saved_errors.max():raise ValueError('Suboptimal oracle')
    cohort=pd.DataFrame(utterances)
    lexical={}
    if len(cohort):
        clear=cohort[cohort.clear]
        lost=clear[~clear.raw_exact];good=clear[clear.raw_exact]
        lexical=dict(verified=len(cohort),clear=len(clear),initially_inexact=len(lost),initially_exact=len(good),
             unique_empirical=int((lost.empirical_exact & ~lost.geometry_exact).sum()),
             unique_geometry=int((lost.geometry_exact & ~lost.empirical_exact).sum()),both=int((lost.geometry_exact & lost.empirical_exact).sum()),
             neither=int((~lost.geometry_exact & ~lost.empirical_exact).sum()),damaged_empirical=int((~good.empirical_exact).sum()),
             damaged_geometry=int((~good.geometry_exact).sum()))
    pair=t.assign(delta=t.geometry_errors-t.empirical_errors).groupby('session')[['delta','words']].sum().to_numpy()
    boot=pair[np.random.default_rng(2026).integers(0,len(pair),(2000,len(pair)))].sum(axis=1)
    result=dict(condition=condition,dialogues=expected,recordings=len(t),reference_words=int(t.words.sum()),
          raw_cpWER=t.raw_errors.sum()/t.words.sum(),empirical_cpWER=t.empirical_errors.sum()/t.words.sum(),
          geometry_cpWER=t.geometry_errors.sum()/t.words.sum(),delta_geometry_minus_empirical_CI95=np.quantile(boot[:,0]/boot[:,1],[.025,.975]).tolist(),
          lexical=lexical,full_budget=policies[policies.fraction==1].to_dict('records'),
          geometry_reduces_errors_against_empirical=int((t.geometry_errors<t.empirical_errors).sum()),
          geometry_increases_errors_against_empirical=int((t.geometry_errors>t.empirical_errors).sum()),
          recorded_receipts_sha256=digest(source),rows_sha256=digest(dest/'recordings.csv'),budget_sha256=digest(dest/'budgets.csv'),
          utterances_sha256=digest(dest/'utterances.jsonl'),driver_sha256=digest(__file__),config_sha256=digest(CONFIG),
          scope='One limited checkpoint, two steering methods, shared raw channel. Source-dialogue bootstrap for paired corpus word edits. Exact utterances use the strict common time-boundary denominator. The oracle uses test references and retrospective stage costs.')
    if condition in ('75-100','all'):
        fig,ax=plt.subplots(figsize=(6.9,3),layout='constrained')
        for (name,v),color,mark in zip(policies.groupby('method',sort=False),['#66727b','#357186','#5e88aa','#b3763b','#c29b72','#9b4662'],['.','s','o','^','v','D']):
            ax.plot(v.fraction*100,v.cpWER*100,marker=mark,color=color,label=name,lw=1.35,ms=3.8)
        ax.set_xlabel('Additional stage-time budget (% of maximum)');ax.set_ylabel('Pooled cpWER (%)');ax.grid(axis='y',alpha=.18)
        fig.legend(*ax.get_legend_handles_labels(),loc='outside upper center',ncols=3,frameon=False,fontsize=7)
        save(fig,'replay_steering_budget_'+condition.replace('-','_'),f'Paired steering comparison on {expected} calibration-speaker-disjoint LibriReplay dialogues ({len(t)} physical recordings), overlap condition {condition}. Reference oracles can bypass extraction and maximize word-edit savings at the same measured stage-time budget. The two single-action oracles reveal how much additional value comes from choosing between steering methods. Fixed orders use the original audio SHA. The same partial checkpoint, Whisper recognizer and raw first pass are shared. Budgets exclude obtaining the supplied target directions and use retrospectively measured stage times.',policies)
    (dest/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(condition,expected,result['reference_words'],result['raw_cpWER'],result['empirical_cpWER'],result['geometry_cpWER'],lexical,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--ready',action='store_true');p.add_argument('--condition');a=p.parse_args()
    config=json.loads(CONFIG.read_text())
    if not a.ready and a.condition not in config['conditions']:p.error('Select --ready or a registered condition')
    refs={}
    for r in read_jsonl(MIX/'target_scores.jsonl'):refs.setdefault(r['recording'],{})[r['slot']]=r
    verified={}
    for u in read_jsonl('results/metrics/replay_verified_words/scored_utterances.jsonl'):
        if u['clock_s']==config['clock_seconds']:verified.setdefault(u['recording'],[]).append(u)
    for cond,n in zip(config['conditions'],config['dialogues_per_condition']):
        if a.condition and cond!=a.condition:continue
        items=[k for k,v in refs.items() if cond=='all' or next(iter(v.values()))['overlap_bracket']==cond]
        if len(items)!=4*n:raise ValueError('Unexpected registered stratum size')
        if not all((GEOM/'recordings'/(Path(k).stem+'.json')).exists() for k in items):
            if a.ready:continue
            raise ValueError('Incomplete original geometric output')
        old=BASE/cond/'summary.json'
        if old.exists():
            v=json.loads(old.read_text())
            if digest(CONFIG)!=v['config_sha256'] or digest(__file__)!=v['driver_sha256']:raise ValueError('Changed steering comparison')
            continue
        score(cond,n,items,refs,verified,config)


if __name__=='__main__':main()
