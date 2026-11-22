"""Full-cohort Eq9-13 component failure and fixed-identity complementarity."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from evaluation.io import digest, read_jsonl, write_jsonl
from evaluation.records import attach_prediction
from evaluation.activity_change import identity_activity_ledger
from experiments.initial_clustering_analysis import condition
from experiments.spatial_channel_uncertainty import paired_rates
from experiments.figures import plt, save

ROOT = Path('results/metrics/nsd_initialized_spatial')
ACTION = 'NSD_then_spatial'


def main():
    sessions = {s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss'}
    records = []; actions = []; ledgers = []; sources = {}
    attempts = read_jsonl(ROOT/'execution/attempts.jsonl')
    costs = {r['ordinal']:sum(t['seconds'] for t in attempts if t['ordinal']==r['ordinal']) for r in attempts}
    for split, expected in [('dev',6),('test',54)]:
        completion = json.loads((ROOT/split/'completion.json').read_text())
        if completion['recordings'] != expected:
            raise ValueError('Full cohort required before analysis')
        initial = Path(f'results/metrics/espnet_libricss_sc_{split}')
        old = {r['session']:r for r in read_jsonl(initial/'evaluation/metrics.jsonl')}
        old_predictions = {r['session']:r for r in read_jsonl(initial/'predictions.jsonl')}
        old_utterances = {r['utterance_id']:r for r in read_jsonl(initial/'evaluation/utterances.jsonl')}
        metrics = {r['session']:r for r in read_jsonl(ROOT/split/'evaluation/metrics.jsonl')}
        for index, pred in enumerate(read_jsonl(ROOT/split/'predictions.jsonl')):
            session = pred['session']; s=sessions[session]
            before, after = old[session], metrics[session]
            path = ROOT/split/f'{index:03d}'/'run.json'
            run = json.loads(path.read_text());sources[str(path)]=digest(path)
            rows = attach_prediction(s,'array',pred['baseline'],pred['segments'],dict(after,mapping=before['mapping']),.05)
            ordinal = index if split=='dev' else index+6
            nsd_run = json.loads(Path(f'results/metrics/nsd_full_cohort/{split}/{index:03d}/run.json').read_text())
            cost = costs[ordinal]+nsd_run['seconds']
            for r in rows:
                previous = old_utterances[r['utterance_id']]
                a,b=previous['mapped_activity_recall'],r['mapped_activity_recall']
                r.update(action=ACTION,recovery_action=ACTION,initial_mapped_activity_recall=a,
                    initial_miss=a<.05,recovery_success=a<.05 and b>=.5,
                    damaged_previous_activity=a>=.5 and b<.5,channel_subset=list(range(7)),
                    recovery_identity_mapping='Initial SC session mapping frozen for all five actions',
                    runtime=cost,runtime_scope='Whole-recording NSD frontend/model plus spatial child attempts; not additive across utterances',
                    false_recovery=None,asr_error=None,compute_cost=None)
                records.append(r)
            ledger = identity_activity_ledger(s['utterances'],old_predictions[session]['segments'],pred['segments'],s['uem'],before['mapping'])
            ledgers.append(dict(session=session,split=split,leakage_group=s['leakage_group'],**ledger))
            row = dict(session=session,split=split,leakage_group=s['leakage_group'],condition=condition(session),
                profile=ACTION,channels=7,channel_subset='0,1,2,3,4,5,6',
                DER=after['DER'],JER=after['JER'],before_DER=before['DER'],
                reference_speaker_seconds=after['reference_speaker_seconds'],
                error_seconds=sum(after[k] for k in ['miss_seconds','false_alarm_seconds','confusion_seconds']),
                before_error_seconds=sum(before[k] for k in ['miss_seconds','false_alarm_seconds','confusion_seconds']),
                initial_misses=sum(r['initial_miss'] for r in rows),
                recovered_activity=sum(r['recovery_success'] for r in rows),
                damage_utterances=sum(r['damaged_previous_activity'] for r in rows),
                mapping_changed=before['mapping']!=after['mapping'],
                gained_correct_seconds=ledger['gained_correct_seconds'],lost_correct_seconds=ledger['lost_correct_seconds'],
                additional_wall_seconds=cost,spatial_child_seconds=costs[ordinal],
                nsd_frontend_model_seconds=nsd_run['seconds'],audio_seconds=run['entry']['input']['duration'])
            for key in ['miss_seconds','false_alarm_seconds','confusion_seconds']:
                row[key]=after[key]
            actions.append(row)
    frame=pd.DataFrame(actions); utterances=pd.DataFrame(records)
    if len(frame)!=60 or len(utterances)!=5023:
        raise ValueError('Cohort count mismatch')
    frame.to_csv('results/tables/nsd_initialized_spatial_sessions.csv',index=False)
    write_jsonl('results/failure_analysis/nsd_initialized_spatial_utterances.jsonl',records)
    write_jsonl(ROOT/'speaker_time_ledgers.jsonl',ledgers)
    aggregates=[]
    for split,g in frame.groupby('split'):
        grouped=g.groupby('leakage_group').sum(numeric_only=True)
        aggregates.append(dict(split=split,recordings=len(g),parents=len(grouped),
            DER=paired_rates(grouped[['before_error_seconds','error_seconds']],grouped.reference_speaker_seconds),
            initial_misses=int(g.initial_misses.sum()),recovered=int(g.recovered_activity.sum()),
            damage=int(g.damage_utterances.sum()),additional_seconds=float(g.additional_wall_seconds.sum()),
            gained_correct_seconds=float(g.gained_correct_seconds.sum()),lost_correct_seconds=float(g.lost_correct_seconds.sum())))
    other=pd.concat([pd.DataFrame(read_jsonl('results/failure_analysis/spatial_channel_utterances.jsonl')),
        pd.DataFrame(read_jsonl('results/failure_analysis/nsd_full_utterances.jsonl')),utterances],ignore_index=True)
    cohort=other[(other.split=='test') & other.initial_miss]
    profiles=['channel2','channel4','channel7','qualified_NSD',ACTION]
    matrix=cohort.pivot(index='utterance_id',columns='action',values='recovery_success').reindex(columns=profiles)
    if matrix.shape!=(301,5) or matrix.isna().any().any():
        raise ValueError('All same missed utterances and actions required')
    matrix.to_csv('results/recovery_oracle/nsd_initialized_success_matrix.csv')
    values=matrix.to_numpy(bool); union=values.any(1); best=int(values.sum(0).argmax())
    comp=dict(initial_misses=len(matrix),actions=[dict(action=name,recovered=int(values[:,i].sum()),
        unique=int((values[:,i] & (values.sum(1)==1)).sum())) for i,name in enumerate(profiles)],
        oracle_union=int(union.sum()),best_fixed=profiles[best],best_fixed_recovered=int(values.sum(0).max()),
        oracle_gap=int(union.sum()-values.sum(0).max()))
    reference=utterances[utterances.split=='test'].set_index('utterance_id').loc[matrix.index]
    parents=sorted(utterances[utterances.split=='test'].leakage_group.unique())
    grouped=pd.DataFrame(dict(parent=reference.leakage_group.to_numpy(),miss=1,
        union=union.astype(int),best=values[:,best].astype(int),gap=union.astype(int)-values[:,best].astype(int))).groupby('parent').sum().reindex(parents,fill_value=0)
    comp['conditional_parent_CI']=paired_rates(grouped[['union','best','gap']],grouped['miss'])
    old_nsd=pd.DataFrame(read_jsonl('results/failure_analysis/nsd_full_utterances.jsonl'))
    structural=old_nsd[(old_nsd.split=='test') & old_nsd.initial_miss & old_nsd.initial_hypothesis_identity.isna()]
    structural_ids=structural.utterance_id.tolist()
    if matrix.loc[structural_ids].to_numpy(bool).any():
        raise ValueError('A frozen-map absent identity cannot become covered without a new identity assignment')
    comp['no_initial_mapped_identity_misses']=len(structural_ids)
    comp['fixed_identity_contract_upper_bound']=len(matrix)-len(structural_ids)
    comp['unrecovered_despite_available_identity']=int((~union).sum())-len(structural_ids)
    comp['identity_limit_scope']='Only this inherited-slot/frozen-session-mapping action pool; not an acoustic impossibility or a bound on models that create/reassign identities'
    conditions=[]
    test=utterances[utterances.split=='test'].copy()
    for variable,bins in [('duration',pd.cut(test.duration,[0,1,2,5,10,20,np.inf],include_lowest=True)),
            ('overlap_ratio',pd.cut(test.overlap_ratio,[-1e-12,0,.25,.5,.75,1],include_lowest=True))]:
        for label,g in test.groupby(bins,observed=True):
            totals=g.assign(count=1).groupby('leakage_group')[['count','initial_miss','utterance_level_miss','recovery_success','damaged_previous_activity']].sum().reindex(parents,fill_value=0)
            conditions.append(dict(variable=variable,bin=str(label),samples=len(g),
                initial_misses=int(g.initial_miss.sum()),recovered=int(g.recovery_success.sum()),
                damage=int(g.damaged_previous_activity.sum()),
                miss_rates=paired_rates(totals[['initial_miss','utterance_level_miss']],totals['count'])))
    write_jsonl(ROOT/'failure_conditions.jsonl',conditions)
    result=dict(status='completed_full_qualified_NSD_spatial_equations',recordings=60,
        utterance_records=5023,aggregate=aggregates,complementarity=comp,
        analysis_sha256=digest(__file__),source_hashes=sources,full_MCA_reproduction=False,
        limits=['Qualified SC-checkpoint NSD is not separately trained RTM or MC model.',
            'Spatial Eqs9-13 processing order now executes; independent RTM, adaptation/KD training remain missing.',
            'SC-spatial comparison also differs in final VAD versus Eq11 threshold/alignment; not an isolated initializer intervention.',
            'Five actions are subsets/components, not five independent full baselines.',
            'Recovery and damage measure fixed-ID activity coverage, not intelligible words or acoustic hallucinations.',
            'Test outputs previously inspected; all additions are post-hoc, not untouched confirmation.',
            'All nine parent sessions enter bootstrap; best-fixed selection is conditional on the observed cohort.',
            'Official dev/test recording splits reuse430 source utterance IDs and 31 speakers; parent-group bootstrap does not establish source-independent generalization. See results/metrics/libricss_source_reuse.json.',
            'Whole-recording measured costs are retained; full FLOPs/device-wide peak unmeasured.'])
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.9));plot=[]
    initial=pd.DataFrame(read_jsonl('results/metrics/espnet_libricss_sc_test/evaluation/metrics.jsonl'))
    nsd=pd.read_csv('results/tables/nsd_full_sessions.csv').query("split=='test'")
    stages=[('SC',initial),('NSD*',nsd),('NSD* → spatial',frame[frame.split=='test'])]
    colors=['#D55E00','#0072B2','#009E73']
    for i,(label,g) in enumerate(stages):
        den=g.reference_speaker_seconds.sum();bottom=0
        for k,(field,name) in enumerate([('miss_seconds','Miss'),('confusion_seconds','Confusion'),('false_alarm_seconds','False alarm')]):
            value=100*g[field].sum()/den
            axes[0].bar(i,value,bottom=bottom,color=colors[k],width=.62,label=name if i==0 else None)
            bottom+=value;plot.append(dict(stage=label,metric=field,percent=value))
        axes[0].text(i,bottom+.6,f'{bottom:.1f}',ha='center',fontsize=8)
    axes[0].set(xticks=range(3),xticklabels=[x[0] for x in stages],ylabel='Diarization error (%)')
    axes[0].legend(frameon=False,ncol=3,fontsize=7,loc='lower left',bbox_to_anchor=(0,1.02));axes[0].margins(y=.15)
    aggregate=next(r for r in aggregates if r['split']=='test')
    for i,(key,label,color) in enumerate([('recovered','Recovered\ninitial misses','#009E73'),('damage','Lost prior\ncoverage','#D55E00')]):
        axes[1].bar(i,aggregate[key],color=color,width=.6)
        axes[1].text(i,aggregate[key]+1,str(aggregate[key]),ha='center')
        plot.append(dict(stage=ACTION,metric=key,utterances=aggregate[key]))
    axes[1].set(xticks=[0,1],xticklabels=['Recovered\ninitial misses','Lost prior\ncoverage'],ylabel='Utterances (count)')
    axes[1].margins(y=.2)
    for ax in axes:ax.grid(axis='y',alpha=.16)
    fig.tight_layout();save(fig,'nsd_initialized_spatial_failure',
        'All 54 LibriCSS test recordings: estimated SC, the qualified NSD branch (*), and that NSD output followed by the original long-term spatial model with MCA Eqs. 9–13. Left: zero-collar overlap-including DER, with stage-optimal speaker assignment. Right: initial SC identity mapping fixed; recovery is <5% to >=50% utterance coverage and damage is >=50% to <50%. No source/audio recovery is inferred. The NSD weights are not verified independent RTM. This pipeline differs from the prior SC-spatial predecessor in its final Eq. 11 reduction as well as initialization; no single-factor causal claim is made. Nine-parent bootstrap intervals are in the source summary.',pd.DataFrame(plot))
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    fig,axes=plt.subplots(1,2,figsize=(7.05,3.2),gridspec_kw={'width_ratios':[1.15,1]})
    labels=['2 ch','4 ch','7 ch','NSD*','NSD* →\nspatial']
    axes[0].pcolormesh(np.arange(6)-.5,np.arange(302)-.5,values,cmap=ListedColormap(['#EDF0F2','#0072B2']),vmin=0,vmax=1,rasterized=False)
    axes[0].set(xticks=range(5),xticklabels=labels,ylim=(300.5,-.5),ylabel='Initially missed utterance',xlabel='Component / channel action')
    axes[0].legend(handles=[Patch(color='#0072B2',label='Recovered activity'),Patch(color='#EDF0F2',label='Not recovered')],
        frameon=False,ncol=2,fontsize=6.5,loc='lower left',bbox_to_anchor=(0,1.02))
    for i,item in enumerate(comp['actions']):
        axes[1].barh(i,item['recovered'],color='#85B5D0',height=.65)
        axes[1].barh(i,item['unique'],color='#0072B2',height=.65,hatch='//',edgecolor='#263238')
        axes[1].text(item['recovered']+3,i,f"{item['recovered']} ({item['unique']} unique)",va='center',fontsize=7,bbox=dict(facecolor='white',edgecolor='none',alpha=.94,pad=1))
    axes[1].axvline(comp['oracle_union'],color='#222222',ls='--',label='GT oracle union')
    axes[1].set(yticks=range(5),yticklabels=labels,xlim=(0,301),xlabel='Recovered activity (utterances)')
    axes[1].invert_yaxis();axes[1].legend(frameon=False,fontsize=7,loc='lower left',bbox_to_anchor=(0,1.02));axes[1].grid(axis='x',alpha=.16)
    fig.tight_layout();save(fig,'nsd_initialized_complementarity',
        'Five component actions on the same 301 initial SC test misses, in unchanged utterance-ID order. The three channel settings belong to one statistical predecessor, NSD* is a qualified SC-checkpoint branch, and NSD*→spatial adds literal MCA spatial equations. All recovery decisions use the same initial session speaker mapping and >=50% coverage. The evaluation-label union is an analysis-only upper bound; it ignores cost and damage elsewhere. Hatched counts are recoveries unique among these five actions. This is not a seven-baseline comparison or a lexical recovery claim.',pd.DataFrame(comp['actions']))
    print(json.dumps({k:result[k] for k in ['status','aggregate','complementarity']},indent=2))


if __name__=='__main__':main()
