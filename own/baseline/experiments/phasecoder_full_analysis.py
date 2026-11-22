"""Complete-cohort frozen-protocol analysis; no classifier/threshold tuning."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from experiments.figures import plt,save

FEATURES=['magnitude','IPD','ILD','SCM','PhaseCoder']
COLORS=['#999999','#0072B2','#009E73','#CC79A7','#D55E00']


def interval(data,value='correct'):
    grouped=data.groupby('leakage_group')[value].agg(['sum','count'])
    n=len(data);k=len(grouped)
    if n==0:return dict(mean=None,ci_low=None,ci_high=None,n=0,clusters=0)
    mean=float(data[value].mean())
    if k<2:return dict(mean=mean,ci_low=None,ci_high=None,n=n,clusters=k)
    rng=np.random.default_rng(2026);idx=rng.integers(k,size=(2000,k))
    sums=grouped['sum'].to_numpy(float);counts=grouped['count'].to_numpy()
    values=sums[idx].sum(1)/counts[idx].sum(1)
    low,high=np.quantile(values,[.025,.975])
    return dict(mean=mean,ci_low=float(low),ci_high=float(high),n=n,clusters=k)


def main():
    frames=[];cohorts={};summaries=[];paired=[];overlap=[];session_rows=[];enrolled_summary=[]
    for split in ['dev','test']:
        root=Path('results/metrics')/f'phasecoder_probe_all_{split}'
        meta=json.loads((root/'provenance.json').read_text())
        cohort=json.loads((root/'cohort.json').read_text())
        d=pd.read_json(root/'predictions.jsonl',lines=True)
        assert meta['split']==split and set(d['split'])=={split}
        assert set(d.session)==set(cohort['sessions'])
        assert not d.duplicated(['session','utterance_id','feature']).any()
        p=d.pivot(index=['session','utterance_id'],columns='feature',values='correct')
        assert not p.isna().any().any() and set(p.columns)==set(FEATURES)
        cohorts[split]=cohort;frames.append(d)
        for feature in FEATURES:
            g=d[d.feature==feature]
            summaries.append(dict(split=split,feature=feature,correct_count=int(g.correct.sum()),
                enrolled_fraction=float(g.enrolled.mean()),**interval(g)))
            enrolled_summary.append(dict(split=split,feature=feature,correct_count=int(g[g.enrolled].correct.sum()),
                **interval(g[g.enrolled])))
            assert not g[~g.enrolled].correct.any(), 'Unknown prototype identities cannot be recovered by this closed-set probe'
            for session,h in g.groupby('session'):
                session_rows.append(dict(split=split,session=session,feature=feature,n=len(h),
                    correct_count=int(h.correct.sum()),accuracy=float(h.correct.mean()),enrolled_fraction=float(h.enrolled.mean())))
            for scope,eligible in [('all',g),('enrolled',g[g.enrolled])]:
                for i,(low,high) in enumerate([(0,0),(0,.25),(.25,.5),(.5,1.)]):
                    group=eligible[(eligible.overlap_ratio==0) if i==0 else ((eligible.overlap_ratio>low)&(eligible.overlap_ratio<=high))].copy()
                    group['error']=1-group.correct.astype(float)
                    overlap.append(dict(split=split,scope=scope,feature=feature,bin=i,low=low,high=high,**interval(group,'error')))
        groups=d.drop_duplicates(['session','utterance_id']).set_index(['session','utterance_id']).leakage_group
        diff=pd.DataFrame(dict(leakage_group=groups,difference=p.PhaseCoder.astype(float)-p.IPD.astype(float)))
        paired.append(dict(split=split,PhaseCoder_minus_IPD=interval(diff,'difference'),
            both=int((p.PhaseCoder&p.IPD).sum()),phase_only=int((p.PhaseCoder&~p.IPD).sum()),
            ipd_only=int((~p.PhaseCoder&p.IPD).sum()),neither=int((~p.PhaseCoder&~p.IPD).sum()),
            union=int((p.PhaseCoder|p.IPD).sum()),n=len(p)))
    assert not set(cohorts['dev']['sessions']) & set(cohorts['test']['sessions'])
    d=pd.concat(frames,ignore_index=True);summary=pd.DataFrame(summaries)
    out=Path('results/metrics/phasecoder_full_probe');out.mkdir(exist_ok=True)
    result=dict(status='completed_all_eligible_meetings_nominal_geometry_identity_diagnostic',
        split_summary={s:dict(meetings=len(c['sessions']),probes=int((d['split']==s).sum()//5)) for s,c in cohorts.items()},
        feature_summary=summaries,enrolled_only_summary=enrolled_summary,paired_complementarity=paired,seed=2026,
        enrollment_limit='Closed-set prototype diagnostic cannot identify speakers without first-half solo enrollment; primary scores include these failures, not a discovery-capable model evaluation',
        enrollment_analysis='Post-hoc descriptive stratification prompted by low enrollment coverage; does not change inference, thresholds, main cohort or primary paired comparison',
        uncertainty='2000 paired/coarsest-meeting cluster bootstrap replicates; pooled utterance mean',
        interpretation='Unchanged pretrained model, frozen six-session diagnostic settings; oracle first-half enrollment in each meeting, not blind diarization or localization accuracy',
        geometry='Exact official nominal NOTSOFAR coordinates, source TODO retained; no source-location ground truth',
        timing='Dev and test jobs ran concurrently on CPU; recorded times are execution evidence, not controlled efficiency comparisons')
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    pd.DataFrame(session_rows).to_csv('results/tables/phasecoder_full_sessions.csv',index=False)
    pd.DataFrame(enrolled_summary).to_csv('results/tables/phasecoder_full_enrolled_only.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.9),sharey=True)
    for ax,split in zip(axes,['dev','test']):
        g=summary[summary.split==split].set_index('feature').loc[FEATURES]
        x=np.arange(5);mean=g['mean'].to_numpy()*100;lo=g.ci_low.to_numpy()*100;hi=g.ci_high.to_numpy()*100
        ax.bar(x,mean,color=COLORS,width=.65,zorder=2)
        ax.errorbar(x,mean,yerr=[mean-lo,hi-mean],fmt='none',ecolor='#253746',capsize=2,lw=.9,zorder=3)
        for i in x:ax.text(i,hi[i]+2,f'{mean[i]:.1f}',ha='center',fontsize=8)
        ceiling=100*g.enrolled_fraction.iloc[0]
        ax.axhline(ceiling,color='#64727A',ls='--',lw=.8)
        ax.text(.97,ceiling+1.5,f'Enrollment ceiling {ceiling:.1f}%',transform=ax.get_yaxis_transform(),ha='right',fontsize=7.4,color='#4C5B63')
        count=result['split_summary'][split]
        ax.set(xticks=x,xticklabels=['Mag.','IPD','ILD','SCM','PhaseCoder'],ylim=(0,90),
               title=f'{split.capitalize()} · n={count["probes"]:,}, meetings={count["meetings"]}',xlabel='Feature representation')
        ax.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('Oracle-enrolled identity accuracy (%)');fig.tight_layout()
    save(fig,'phasecoder_full_split_comparison',
        'Frozen-protocol identity diagnostic on every eligible NOTSOFAR development and test meeting, using one complete seven-channel device per meeting. '
        'No classifier or threshold was fitted to these test predictions. Each meeting still provides oracle first-half solo-speaker enrollment; this is not blind speaker discovery or original localization accuracy. '
        'All descriptors share the same retained 250 ms snippets and provisional official nominal geometry. Bars show pooled accuracy; whiskers are 95% meeting-cluster bootstrap intervals (2,000 replicates). '
        'Dashed lines mark the fraction of probes whose target identity has an enrollment prototype: the closed-set classifier cannot identify the rest. '
        'Test meetings are disjoint from development meetings. Counts, per-meeting results and supplemental enrolled-only scores are preserved.',summary)
    ov=pd.DataFrame(overlap)
    fig,axes=plt.subplots(2,2,figsize=(7.05,4.65),sharey=True,sharex=True)
    for row,scope in enumerate(['all','enrolled']):
        for ax,split in zip(axes[row],['dev','test']):
            for feature,color,marker in zip(FEATURES,COLORS,['o','s','^','D','P']):
                g=ov[(ov.split==split)&(ov.scope==scope)&(ov.feature==feature)&(ov.n>0)]
                mean=100*g['mean'];lo=100*g.ci_low;hi=100*g.ci_high
                ax.errorbar(g.bin,mean,yerr=[mean-lo,hi-mean],marker=marker,color=color,
                    capsize=1.5,elinewidth=.6,label='Magnitude' if feature=='magnitude' else feature)
            ax.set(xticks=range(4),xticklabels=['0','(0, .25]','(.25, .5]','(.5, 1]'],ylim=(0,100),
                   title=split.capitalize()+' · '+('all probes' if scope=='all' else 'enrolled targets only'))
            ax.grid(axis='y',alpha=.18)
            if row==1:ax.set_xlabel('Probe-window overlap ratio')
        axes[row,0].set_ylabel('Target identity error (%)')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=5,frameon=False,bbox_to_anchor=(.5,-.015))
    fig.tight_layout(rect=(0,.06,1,1))
    save(fig,'phasecoder_full_overlap',
        'Identity error under the unchanged oracle-enrollment protocol, stratified by the original prespecified overlap bins. '
        'The exposure is overlap in the at-most-two-second candidate probe before discarding its final partial 250 ms snippet; exact sample support is saved. '
        'This is an association, not a causal effect or missed-speaker rate. All five descriptors use identical audio. '
        'Top: primary all-probe cohort. Bottom: supplemental post-hoc stratification restricted to targets with first-half enrollment; the underlying predictions are unchanged. '
        'Whiskers are 95% meeting-cluster bootstrap intervals; bin/meeting counts are in the source table. Lines guide the eye and do not fit a model.',ov)
    paired_table=pd.DataFrame([{k:v for k,v in x.items() if k!='PhaseCoder_minus_IPD'} for x in paired])
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.7),gridspec_kw={'width_ratios':[1.5,1]})
    x=np.arange(2);bottom=np.zeros(2)
    for key,label,color in [('both','Both correct','#009E73'),('ipd_only','IPD only','#0072B2'),
                            ('phase_only','PhaseCoder only','#D55E00'),('neither','Neither correct','#D9DEE3')]:
        vals=100*paired_table[key]/paired_table.n
        axes[0].barh(x,vals,left=bottom,color=color,height=.55,label=label)
        bottom+=vals.to_numpy()
    axes[0].set(yticks=x,yticklabels=['Dev','Test'],xlim=(0,100),xlabel='Fraction of probe utterances (%)')
    axes[0].invert_yaxis()
    for i,row in enumerate(paired):
        m=row['PhaseCoder_minus_IPD'];axes[1].errorbar(100*m['mean'],i,xerr=[[100*(m['mean']-m['ci_low'])],[100*(m['ci_high']-m['mean'])]],fmt='o',color='#253746',capsize=3)
    axes[1].axvline(0,color='#AAB7BF',ls='--',lw=.8)
    axes[1].set(yticks=x,yticklabels=['Dev','Test'],xlabel='PhaseCoder − IPD (pp)');axes[1].invert_yaxis();axes[1].grid(axis='x',alpha=.15)
    axes[1].set_ylim(axes[0].get_ylim())
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,-.02))
    fig.tight_layout(rect=(0,.1,1,1))
    save(fig,'phasecoder_full_complementarity',
        'Paired correctness of IPD and original PhaseCoder embeddings on the complete matched development/test cohorts. '
        'Left: both-correct, descriptor-unique and neither-correct outcomes; right: pooled accuracy difference with paired 95% meeting-cluster bootstrap intervals. '
        'The union is a GT-aware descriptor upper bound, not a deployable selector or separated-speech recovery oracle. '
        'Oracle enrollment and provisional nominal geometry apply to every result.',paired_table)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
