import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ROOT,dump
from .metrics import cpwer,budget_oracle,diarization_metrics

def save(name):
    plt.tight_layout();plt.savefig(ROOT/'plots'/f'{name}.png',dpi=170);plt.savefig(ROOT/'plots'/f'{name}.pdf');plt.close()

def bootstrap(rows,key,group='scene',seed=100,n=2000):
    rng=np.random.default_rng(seed);groups=rows[group].unique();vals=[]
    for _ in range(n):
        sample=pd.concat([rows[rows[group]==g] for g in rng.choice(groups,len(groups),replace=True)])
        vals.append(float(sample[key].mean()))
    return [float(x) for x in np.quantile(vals,[.025,.975])]

def main():
    scenes={s['id']:s for s in json.loads((ROOT/'data/icsi/scenes.json').read_text())}
    utterances=[];meeting_rows=[];speakers=[];actions=[]
    for p in sorted((ROOT/'results/real').glob('*_baseline.json')):
        base=json.loads(p.read_text())
        if 'rows' not in base:continue
        sid=base['scene'];scene=scenes[sid]
        dm=diarization_metrics(scene['segments'],base['diar'],scene['duration'])
        for method,words in [('raw',base['raw']['words']),('gss',[w for s in base['gss_segments'] for w in s['asr']['words']])]:
            c=cpwer(scene['segments'],words)
            meeting_rows.append(dict(scene=sid,meeting=scene['meeting'],method=method,count=scene['speaker_count'],
                overlap=scene['overlap_ratio'],cpwer=c['cpwer'],der=base['diar_metrics']['der'],jer=base['diar_metrics']['jer'],
                inventory_recall=base['diar_metrics']['speaker_inventory_recall'],estimated_speakers=len(set(s['speaker'] for s in base['diar'])),
                inventory_recall_coverage50=dm['speaker_inventory_recall_coverage50'],
                baseline_seconds=base['baseline_seconds'],extra_stream_insertions=c['extra_stream_insertions']))
            for s in c['per_speaker']:speakers.append(dict(scene=sid,method=method,**s))
        recovery=ROOT/'results/real'/f'{sid}_recovery.json'
        rec={r['id']:r for r in json.loads(recovery.read_text())['rows']} if recovery.exists() else {}
        for s in base['rows']:
            row=dict(scene=sid,meeting=scene['meeting'],count=scene['speaker_count'],id=s['id'],speaker=s['speaker'],
                duration=s['end']-s['start'],overlap=s['overlap_fraction'],vad_coverage=s['vad_coverage'],detected=s['detected'],
                failure_type=s['failure_type'],n_words=s['gss']['n_words'],baseline_wer=s['gss']['wer'],
                baseline_success=s['gss']['success'],baseline_empty=s['gss']['empty'],raw_wer=s['raw']['wer'])
            if s['id'] in rec:
                ac=rec[s['id']]['actions'];b=s['gss'];o1=ac['local_ch0'];o2=ac['oracle_speaker_gss']
                best=min([b]+list(ac.values()),key=lambda x:x['wer'])
                row.update(o1_success=b['success'] or o1['success'],o2_success=b['success'] or o2['success'],
                    o3_success=best['success'],o3_wer=best['wer'],o1_wer=b['wer'] if b['success'] else o1['wer'],
                    o2_wer=b['wer'] if b['success'] else o2['wer'],
                    gain_o1=int(not b['success'] and o1['success']),gain_o2=int(not b['success'] and o2['success']),
                    gain_o3=int(not b['success'] and best['success']))
                for name,r in ac.items():
                    actions.append(dict(id=s['id'],scene=sid,meeting=scene['meeting'],speaker=s['speaker'],
                        action=name,cost=r['seconds'],wer=r['wer'],success=r['success'],baseline_success=b['success'],
                        gain=int(not b['success'] and r['success']),harm=int(b['success'] and not r['success']),
                        confidence=r['avg_logprob'],n_words=r['n_words'],overlap=s['overlap_fraction']))
            utterances.append(row)
    u=pd.DataFrame(utterances);m=pd.DataFrame(meeting_rows);sp=pd.DataFrame(speakers);ac=pd.DataFrame(actions)
    u.to_csv(ROOT/'results/utterances.csv',index=False);m.to_csv(ROOT/'results/scenes.csv',index=False);sp.to_csv(ROOT/'results/speakers.csv',index=False);ac.to_csv(ROOT/'results/actions.csv',index=False)
    stats=dict(scenes=len(scenes),scenes_executed=len(m)//2,utterances=len(u),words=int(u.n_words.sum()),
        baseline_success=int(u.baseline_success.sum()),baseline_empty=int(u.baseline_empty.sum()),
        vad_misses=int((1-u.detected).sum()),cpwer_by_method=m.groupby('method').cpwer.mean().to_dict(),
        warning='cpWER averaged over scenes; utterance WER uses diagnostic temporal/speaker matching. All exploratory.')
    fig,ax=plt.subplots();g=u.groupby('count').agg(miss=('baseline_empty','mean'),n=('id','size'));ax.plot(g.index,g['miss'],'o-');ax.set(xlabel='Active speakers in natural 120 s window',ylabel='Empty matched transcript rate',title='Observed strata, not controlled speaker scaling');save('01_speaker_count_missed')
    fig,ax=plt.subplots();ax.boxplot([sp[sp.method==k].wer for k in ['raw','gss']],tick_labels=['Raw + diarization','GSS + diarization']);ax.set(ylabel='Speaker WER after cpWER matching',title='Level C; 4 meetings / 8 windows');save('02_speaker_wer')
    fig,ax=plt.subplots();bins=pd.cut(u.overlap,[-.001,.01,.25,.5,1]);g=u.groupby(bins,observed=True).baseline_empty.mean();g.plot.bar(ax=ax);ax.set(xlabel='Reference overlap fraction',ylabel='Empty matched transcript rate');save('03_overlap_missed')
    fig,ax=plt.subplots();bins=pd.cut(u.duration,[0,.5,1,2,5,100]);u.groupby(bins,observed=True).detected.mean().plot.bar(ax=ax);ax.set(ylabel='Utterance VAD detection recall',xlabel='Duration (seconds)');save('04_duration_detection')
    fig,ax=plt.subplots();u.failure_type.value_counts().plot.barh(ax=ax);ax.set(xlabel='Utterances',title='Diagnostic categories; causal attribution unresolved');save('07_failure_types')
    fig,ax=plt.subplots();g=sp.groupby(['scene','method']).wer.agg(['mean','max']).reset_index()
    for method in ['raw','gss']:
        z=g[g.method==method];ax.scatter(z['mean'],z['max'],label=method)
    ax.legend();ax.set(xlabel='Macro speaker WER',ylabel='Worst speaker WER');save('11_average_worst')
    if len(ac):
        complete=u.dropna(subset=['gain_o3']);stats['recovery_utterances']=len(complete)
        stats['recoveries']={k:int(complete[k].sum()) for k in ['gain_o1','gain_o2','gain_o3']}
        stats['baseline_failed_utterances']=int((1-complete.baseline_success).sum())
        stats['recovered_from_empty']=int(complete[complete.baseline_empty==1].gain_o3.sum())
        stats['recovery_among_failures_ci_scene']={k:bootstrap(complete[complete.baseline_success==0],k) for k in ['gain_o1','gain_o2','gain_o3']}
        stats['recovery_fraction_ci_scene']={k:bootstrap(complete,k) for k in ['gain_o1','gain_o2','gain_o3']}
        stats['recovery_fraction_ci_meeting']={k:bootstrap(complete,k,'meeting') for k in ['gain_o1','gain_o2','gain_o3']}
        stats['action_exploration_seconds']=float(ac.cost.sum())
        latency=ac.groupby('action').cost.agg(n='size',mean='mean',p50=lambda x:x.quantile(.5),p95=lambda x:x.quantile(.95),p99=lambda x:x.quantile(.99)).reset_index()
        latency.to_csv(ROOT/'results/action_latency.csv',index=False)
        fig,ax=plt.subplots();ac.groupby('action').gain.mean().plot.barh(ax=ax);ax.set(xlabel='Recovered / all scored utterances',title='Oracle intervals; fixed action, no GT-based acceptance');save('08_recovery_methods')
        fig,ax=plt.subplots();ax.bar(['Baseline','O1 timing','O2 speaker','O3 best action'],[complete.baseline_success.mean(),complete.o1_success.mean(),complete.o2_success.mean(),complete.o3_success.mean()]);ax.set(ylabel='Successful utterance fraction',ylim=(0,1));save('09_oracle_recovery')
        # Same candidate set and oracle speaker information for conditional policy screen.
        # The baseline here is local ch0 ASR on oracle intervals, eliminating matching/diarization differences.
        a0=ac[ac.action=='local_ch0'].set_index('id');ag=ac[ac.action=='oracle_speaker_gss'].set_index('id').loc[a0.index]
        gain=((a0.success==0)&(ag.success==1)).astype(int).values
        harm=((a0.success==1)&(ag.success==0)).astype(int).values
        basecost=float(a0.cost.sum());cost=ag.cost.values
        rows=[];rng=np.random.default_rng(222)
        pp=ROOT/'results/recoverability_predictions.csv'
        preds=pd.read_csv(pp).set_index('id').loc[a0.index] if pp.exists() else None
        for ratio in [0, .1,.25,.5,1,2,4]:
            budget=basecost*ratio
            for policy in ['chronological','random','low_confidence','overlap_oracle','oracle']+(['pred_failure','pred_recoverability','pred_net_gain'] if preds is not None else []):
                repeats=30 if policy=='random' else 1
                for seed in range(repeats):
                    t=time.perf_counter()
                    if policy=='oracle': chosen,spent=budget_oracle(cost[:,None],gain[:,None],budget);chosen=[i for i,j in chosen]
                    else:
                        if policy=='pred_failure':order=np.argsort(-preds.pred_risk.values)
                        elif policy=='pred_recoverability':order=np.argsort(-preds.pred_recoverable.values)
                        elif policy=='pred_net_gain':order=np.argsort(-(preds.pred_recoverable-preds.pred_harm).values)
                        else:order=np.arange(len(a0)) if policy=='chronological' else (rng.permutation(len(a0)) if policy=='random' else (np.argsort(a0.confidence.values) if policy=='low_confidence' else np.argsort(-a0.overlap.values)))
                        chosen=[];spent=0.
                        for i in order:
                            if spent+cost[i]<=budget:chosen.append(i);spent+=cost[i]
                            else:break
                    selection=time.perf_counter()-t
                    if budget==0:selection=0
                    while chosen and spent+selection>budget:spent-=cost[chosen.pop()]
                    # Runtime scheduler overhead is measured separately; avoid pretending cached future costs are predictions.
                    rows.append(dict(policy=policy,ratio=1+ratio,budget_seconds=budget,spent_seconds=spent,
                        scheduler_seconds=selection,total_spent_seconds=spent+selection,recovered=int(gain[chosen].sum()),harmed=int(harm[chosen].sum()),
                        net_success_gain=int((gain[chosen]-harm[chosen]).sum()),attempts=len(chosen),repeat=seed))
        b=pd.DataFrame(rows);b.to_csv(ROOT/'results/budget.csv',index=False)
        fig,ax=plt.subplots()
        for policy,z in b.groupby('policy'):
            zz=z.groupby('ratio').net_success_gain.mean();ax.plot(zz.index,zz.values,'o-',label=policy)
        ax.legend(fontsize=6);ax.set(xlabel='Total cost / oracle-interval local-ASR baseline cost',ylabel='Net additional successful utterances',title='Oracle candidates/actions; fixed-order deadline trace replay');save('10_compute_recovery')
        fig,ax=plt.subplots()
        for name,z in ac.groupby('action'):ax.scatter(z.cost.mean(),z.success.mean(),label=name)
        means=ac.groupby('action').agg(cost=('cost','mean'),success=('success','mean')).sort_values('cost');front=[];best=-1
        for _,row in means.iterrows():
            if row.success>best:front.append((row.cost,row.success));best=row.success
        if front:ax.plot(*np.array(front).T,'k--',linewidth=1,label='Empirical mean frontier')
        ax.legend(fontsize=7);ax.set(xlabel='Mean measured action wall time (s)',ylabel='Utterance success fraction',title='Oracle action trade-off; not online end-to-end latency');save('12_accuracy_action_time')
        stats['oracle_interval_local_success']=int(a0.success.sum());stats['oracle_interval_gss_success']=int(ag.success.sum())
        stats['gss_vs_local_recovered']=int(gain.sum());stats['gss_vs_local_harmed']=int(harm.sum())
    if (ROOT/'results/synthetic.csv').exists():
        sy=pd.read_csv(ROOT/'results/synthetic.csv');z=sy[sy.method!='digital_gain_2x']
        fig,ax=plt.subplots()
        for method,g in z.groupby('method'):v=g.groupby('k').sisdr.mean();ax.plot(v.index,v.values,'o-',label=method)
        ax.legend();ax.set(xlabel='Microphones',ylabel='Mean SI-SDR (dB)',title='Level A, oracle geometry; reflections/seed confounded');save('05a_microphones_sisdr')
        fig,ax=plt.subplots()
        for method,g in z.groupby('method'):v=g.groupby('k')[['processing_seconds','selection_seconds']].mean().sum(axis=1);ax.plot(v.index,v.values,'o-',label=method)
        ax.legend();ax.set(xlabel='Microphones',ylabel='Selection + DS wall time (s)');save('06_channels_cost')
        if sy.wer.notna().any():
            fig,ax=plt.subplots();g=sy.dropna(subset=['wer']).groupby('k').wer.mean();ax.plot(g.index,1-g.values,'o-');ax.set(xlabel='Microphones',ylabel='1 − WER (may be negative)',title='Prespecified Level A ASR subset; oracle target direction');save('05_microphones_asr')
        gain=sy[sy.method=='digital_gain_2x'];stats['digital_gain_max_sisdr_delta']=float((gain.sisdr-gain.sisdr_raw).abs().max())
    ps=ROOT/'results/audit/playback_scaling.json'
    if ps.exists():
        r=json.loads(ps.read_text());h=pd.DataFrame(r['rows']);h.to_csv(ROOT/'results/playback_scaling.csv',index=False)
        fig,ax=plt.subplots();g=h.groupby('group').agg(active=('concurrent','first'),detected=('detected','sum'));ax.plot(range(len(g)),g.active,'o-',label='Streams opened');ax.plot(range(len(g)),g.detected,'s-',label='Acoustically detected');ax.set(xticks=range(len(g)),xticklabels=[str(n) for n in g.active],xlabel='Simultaneous device count (last group reversed)',ylabel='Devices');ax.legend();save('13_playback_validity')
        stats['physical_concurrent_detection']=g.to_dict('records')
    dep=ROOT/'results/deployable_budget.csv'
    if dep.exists():
        db=pd.read_csv(dep)
        fig,ax=plt.subplots()
        for policy,z in db.groupby('policy'):
            g=z.groupby('ratio').cpwer.mean();ax.plot(g.index,g.values,'o-',label=policy)
        ax.legend();ax.set(xlabel='Total wall-time budget / baseline',ylabel='Mean scene cpWER',title='Predicted candidates; raw-channel fallback; fixed-order deadlines');save('14_deployable_budget')
        stats['deployable_policy_110']=db[db.ratio==1.1].groupby('policy')[['recovered','harmed','cpwer']].mean().to_dict('index')
        stats['deployable_all_fallback']=db[(db.ratio==5)&(db.policy=='chronological')][['recovered','harmed']].sum().to_dict()
    fact=[]
    for path in (ROOT/'results/factorial').glob('*.json'):
        r=json.loads(path.read_text());fact.append(dict(scene=r['scene'],cell=r['cell'],cpwer=r['cpwer']['cpwer'],der=r['diar_metrics']['der'],backend_seconds=r['backend_seconds'],diar_seconds=r['diar_seconds']))
    if fact:
        f=pd.DataFrame(fact);f.to_csv(ROOT/'results/factorial.csv',index=False)
        complete=f.groupby('scene').cell.nunique();complete=complete[complete==4].index;f=f[f.scene.isin(complete)]
        if len(f):
            fig,ax=plt.subplots();f.groupby('cell').cpwer.mean().reindex(['pred_pred','oracle_vad','oracle_speaker','oracle_both']).plot.bar(ax=ax);ax.set(ylabel='Mean scene cpWER',title='Matched WPE + GSS + ASR backend, VAD × speaker intervention');save('15_oracle_factorial')
            stats['factorial_scenes']=len(complete);stats['factorial_cpwer']=f.groupby('cell').cpwer.mean().to_dict()
    phy=ROOT/'results/physical_actions.json'
    if phy.exists():
        pr=pd.DataFrame(json.loads(phy.read_text()));pr.to_csv(ROOT/'results/physical_actions.csv',index=False)
        fig,ax=plt.subplots();z=pr[pr.action.str.startswith('gcc_ds_')].copy();z['k']=z.action.str.rsplit('_',n=1).str[-1].astype(int)
        g=z.groupby('k').wer.mean();ax.plot(g.index,1-g.values,'o-');ax.set(xlabel='Microphones',ylabel='1 − WER',title='Level B: sequential replay, GCC alignment, measured timing');save('16_physical_microphones_asr')
        stats['physical_mean_wer']=pr.groupby('action').wer.mean().to_dict()
    matched=ROOT/'results/audit/playback_matched.json'
    if matched.exists():
        r=json.loads(matched.read_text());stats['matched_playback']={k:sum(s['detected'] for s in r['rows'] if (s['concurrent']==1)==(k=='sequential')) for k in ['sequential','simultaneous']}
        fig,ax=plt.subplots();ax.bar(['Sequential','10 simultaneous'],[stats['matched_playback']['sequential'],stats['matched_playback']['simultaneous']]);ax.set(ylabel='Acoustically detected devices / 10',title='Same WAV and same device: matched physical control',ylim=(0,10));save('17_matched_playback')
    sl=ROOT/'results/spatial_limits.csv'
    if sl.exists():
        z=pd.read_csv(sl);fig,ax=plt.subplots()
        for k,g in z.groupby('k'):
            v=g.groupby('angle_deg').sir_db.mean();ax.plot(v.index,v.values,'o-',label=f'K={k}')
        ax.legend(fontsize=7);ax.set(xlabel='Source angular difference (degrees)',ylabel='Output target/interferer ratio (dB)',title='Free-field, known geometry; co-located source control');save('18_spatial_limits')
    dump(ROOT/'results/summary.json',stats);print(json.dumps(stats,indent=2))

if __name__=='__main__':
    import time
    main()
