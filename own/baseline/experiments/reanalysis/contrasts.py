"""Paired outcome counts, meeting-cluster intervals and recording-budget replay."""
import json
import numpy as np
import pandas as pd

from evaluation.io import read_jsonl
from experiments.reanalysis.census import OUT,read
from experiments.reanalysis.observations import interval
from experiments.spatial_channel_budget import multiple_choice_oracle


def channel_replay():
    turn=pd.DataFrame(read_jsonl('results/failure_analysis/spatial_channel_utterances.jsonl')).query("split=='test'")
    grouped=turn.groupby(['session','action']).agg(gain=('recovery_success','sum'),damage=('damaged_previous_activity','sum'),
                          misses=('initial_miss','sum'),seconds=('runtime','first'))
    assert turn.groupby(['session','action']).runtime.nunique().max()==1
    signed=pd.read_csv('results/tables/spatial_channel_actions.csv').query("split=='test'").set_index(['session','profile']).sort_index()
    for a,b in [('gain','recovered_activity'),('damage','damage_utterances'),('misses','initial_misses'),('seconds','additional_wall_seconds')]:
        np.testing.assert_allclose(grouped[a],signed[b])
    g,d,t=(grouped[key].unstack().to_numpy() for key in ('gain','damage','seconds'))
    common=read('results/metrics/estimated_spatial_budget/completion.json')['total_feature_wall_seconds']
    rows=[]
    for f in (0,.1,.25,.5,.75,1):
        budget=t.max(1).sum()*f
        for name,indices in [('dynamic',[0,1,2]),('channel2',[0]),('channel4',[1]),('channel7',[2])]:
            picks=multiple_choice_oracle(t[:,indices],g[:,indices],d[:,indices],budget)
            picks=[(i,indices[j]) for i,j in picks]
            rows.append(dict(fraction=f,budget=budget+common+.1 if f else 0.,policy=name,
                        gain=sum(g[i,j] for i,j in picks),damage=sum(d[i,j] for i,j in picks),
                        charged_s=sum(t[i,j] for i,j in picks)+(common if f else 0.)))
    pd.DataFrame(rows).to_csv(OUT/'channel_budget_replay.csv',index=False)


def main():
    channel_replay()
    p=pd.read_csv(OUT/'matched_turns.csv.gz')
    c=pd.read_csv(OUT/'matched_cost.csv')
    out=[]
    for (dataset,a),v in p.groupby(['dataset','action']):
        m=c[(c.dataset==dataset)&(c.action==a)]
        r=interval(m,'errors','words')
        for cohort,g in [('all',v),('diarization miss',v[v.utterance_miss]),('diarization present',v[~v.utterance_miss])]:
            if g.empty:continue
            initially=g.before_edits.gt(0)
            rec=interval(g[initially],'recovery_success') if initially.any() else {}
            harm=interval(g[~initially],'damage') if (~initially).any() else {}
            out.append(dict(dataset=dataset,action=a,cohort=cohort,turns=len(g),initial_inexact=int(initially.sum()),
                       recovered=g.recovery_success.sum(),damaged=g.damage.sum(),changed_still_wrong=g.false_recovery.sum(),
                       recovery_low=rec.get('low'),recovery_high=rec.get('high'),damage_low=harm.get('low'),damage_high=harm.get('high'),
                       net=g.recovery_success.sum()-g.damage.sum(),cpWER_all=r['rate'],cpWER_low=r['low'],cpWER_high=r['high']))
    pd.DataFrame(out).to_csv(OUT/'matched_summary.csv',index=False)
    counts=[]
    for (dataset,scope),g in [( (ds,k),v if k=='all' else v[v.utterance_miss]) for ds,v in p.groupby('dataset') for k in ('all','diarization miss')]:
        v=g[g.before_edits.gt(0)&g.action.ne('raw')].pivot(index=['group','case','utterance_id'],columns='action',values='recovery_success')
        assert not v.isna().any().any()
        union=v.any(axis=1)
        for a in v:
            gain=v[a]
            stats=interval((union.astype(int)-gain).rename('gap').reset_index(),'gap')
            counts.append(dict(dataset=dataset,cohort=scope,action=a,eligible=len(v),gain=gain.sum(),unique=(gain & v.sum(axis=1).eq(1)).sum(),
                               union=union.sum(),oracle_gap=union.sum()-gain.sum(),gap_low=stats['low'],gap_high=stats['high']))
    pd.DataFrame(counts).to_csv(OUT/'complementarity.csv',index=False)
    energy=pd.read_csv(OUT/'libricss_asr.csv.gz')
    wide=energy.pivot(index=['utterance_id','group','utterance_miss'],columns='action',values='edits').reset_index()
    wide['before_correct']=wide.raw.eq(0)
    wide['recovered']=wide.raw.gt(0)&wide.energy.eq(0)
    wide['damaged']=wide.raw.eq(0)&wide.energy.gt(0)
    wide.groupby('utterance_miss').agg(turns=('raw','size'),raw_exact=('before_correct','sum'),lexical_gain=('recovered','sum'),
                                        lexical_damage=('damaged','sum')).to_csv(OUT/'identity_vs_lexical.csv')
    b=pd.read_csv(OUT/'bearing_sweep.csv').query('source==0')
    w=b.pivot(index='room',columns='angle',values='gain')
    gap=(w[120]-w[15]).rename('gain').reset_index()
    (OUT/'bearing_contrast.json').write_text(json.dumps(interval(gap,'gain',group='room'),indent=2)+'\n')


if __name__=='__main__':
    main()
