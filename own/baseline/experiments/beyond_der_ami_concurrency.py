"""Attribute original AMI false alarms to the reference number of simultaneous speakers."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.intervals import activity_segments,by_speaker
from evaluation.io import digest
from experiments.figures import plt,save as save_figure
from scripts.serial_experiments import save

M=Path('results/metrics')
TA=M/'beyond_der_ami'
EDA=M/'beyond_der_ami_eda'
OUT=Path('results/failure_analysis/beyond_der_ami_concurrency')


def read(p):
    return json.loads(p.read_text())


def atom_counts(reference,hypotheses,uem,mapping):
    speakers={('ref',k):v for k,v in by_speaker(reference,uem).items()}
    speakers.update({('hyp',k):v for k,v in by_speaker(hypotheses,uem).items()})
    ledger=defaultdict(lambda:np.zeros(5))
    for a,b,active in activity_segments(speakers,uem):
        ref={s for domain,s in active if domain=='ref'}
        hyp={s for domain,s in active if domain=='hyp'}
        good=sum(mapping.get(s) in ref for s in hyp)
        nr,nh=len(ref),len(hyp)
        ledger[nr,nh]+=(b-a)*np.array([1.,nr,max(0,nr-nh),max(0,nh-nr),min(nr,nh)-good])
    return ledger


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    paired=read(EDA/'all/summary.json');all_rows=[];provenance={};examples=[]
    for key,sha in paired['receipts'].items():
        meeting,ch=key.split('/')
        d=TA/key;eda=EDA/key
        author=read(d/'complete.json')
        rttm=TA/'references/only_words/rttms/test'/(meeting+'.rttm')
        u=TA/'references/uems/test'/(meeting+'.uem')
        if digest(rttm)!=author['rttm_sha256'] or digest(u)!=author['uem_sha256'] or digest(eda/'complete.json')!=sha:
            raise ValueError('Different source or model output')
        refs=[]
        for line in rttm.read_text().splitlines():
            c=line.split();a=float(c[3]);refs.append(dict(start=a,end=a+float(c[4]),speaker=c[7]))
        uem=[list(map(float,z.split()[2:4])) for z in u.read_text().splitlines()]
        edir=read(eda/'complete.json')
        if edir['inputs']['ta_receipt']!=digest(d/'complete.json'):raise ValueError('Changed TA')
        profiles=[(r['profile'],d/r['profile'],r['metric_sha256'],r['prediction_sha256']) for r in author['receipts']]
        profiles.append(('eda',eda,edir['files']['metrics.json'],edir['files']['prediction.json']))
        provenance[key]=dict(ta=digest(d/'complete.json'),eda=sha)
        for profile,folder,mh,ph in profiles:
            if digest(folder/'metrics.json')!=mh or digest(folder/'prediction.json')!=ph:raise ValueError('Different native hypothesis')
            pred=read(folder/'prediction.json');metric=read(folder/'metrics.json')
            count=pred['first_stop'] if profile=='eda' else pred['estimated_count']
            counts=atom_counts(refs,pred['segments'],uem,metric['mapping'])
            summed=np.sum(list(counts.values()),axis=0)
            truth=[sum(b-a for a,b in uem),*[metric[k] for k in ('reference_speaker_seconds','miss_seconds','false_alarm_seconds','confusion_seconds')]]
            if not np.allclose(summed,truth,atol=1e-6,rtol=1e-9):raise ValueError('Cardinality accounting contradicts original scored DER')
            for (nr,nh),values in sorted(counts.items()):
                all_rows.append(dict(meeting=meeting,series=meeting[:-1],channel=ch,profile=profile,first_stop=count,
                    reference_count=metric['reference_count'],exact=count==metric['reference_count'],active_ref=nr,active_hyp=nh,
                    **dict(zip(['wall_s','ref_s','miss_s','fa_s','confusion_s'],values))))
            examples.append(dict(meeting=meeting,channel=ch,profile=profile,first_stop=count,reference_count=metric['reference_count'],
                 DER=metric['DER'],FA=metric['FA'],MI=metric['MI'],CF=metric['CF']))
    data=pd.DataFrame(all_rows);data.to_csv(OUT/'count_pairs.csv.gz',index=False)
    pd.DataFrame(examples).to_csv(OUT/'meeting_errors.csv',index=False)
    results=[];plot=[]
    for (ch,profile),rows in data.groupby(['channel','profile']):
        for scope,group in [('all',rows),('exact roster',rows[rows.exact]),('incorrect roster',rows[~rows.exact])]:
            if group.empty:continue
            fa=group.fa_s.sum();solo=group[group.active_ref.eq(1)]
            d=dict(channel=ch,profile=profile,scope=scope,meetings=group.meeting.nunique(),series=group.series.nunique(),
                scored_wall_s=group.wall_s.sum(),reference_speaker_s=group.ref_s.sum(),false_alarm_s=fa,
                MI=group.miss_s.sum()/group.ref_s.sum(),FA=fa/group.ref_s.sum(),CF=group.confusion_s.sum()/group.ref_s.sum(),
                true_solo_s=solo.wall_s.sum(),solo_reported_overlap_s=solo.loc[solo.active_hyp.ge(2),'wall_s'].sum())
            grouped=group.assign(silent=group.fa_s.where(group.active_ref.eq(0),0),solo=group.fa_s.where(group.active_ref.eq(1),0)).groupby('series')[['silent','solo','fa_s']].sum().to_numpy()
            rng=np.random.default_rng(2026);sums=grouped[rng.integers(0,len(grouped),(2000,len(grouped)))].sum(axis=1)
            for pos,k in enumerate(['silent','solo']):
                d[k+'_fraction_of_FA']=float(grouped[:,pos].sum()/fa) if fa else None
                eligible=sums[:,2]>0
                d[k+'_fraction_CI95']=np.quantile(sums[eligible,pos]/sums[eligible,2],[.025,.975]).tolist() if len(grouped)>=2 and eligible.any() else None
            results.append(d)
            if scope=='all':plot.append(d)
    ordered=['baseline','hybrid_alpha1','hybrid_alpha2','eda'];labels=['TA baseline','TA hybrid α=1','TA hybrid α=2','EDA baseline']
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.8),sharey=True,layout='constrained')
    for ax,ch in zip(axes,['Array1-01','Mix-Headset'],strict=True):
        rows=pd.DataFrame(plot).query('channel==@ch').set_index('profile').loc[ordered]
        y=np.arange(len(rows));base=np.zeros(len(y))
        fractions=[rows.silent_fraction_of_FA,rows.solo_fraction_of_FA,1-rows.silent_fraction_of_FA-rows.solo_fraction_of_FA]
        for vals,color,tag in zip(fractions,['#9a5238','#427d85','#b9c6bd'],['No speech','One speaker','≥2 speakers'],strict=True):
            ax.barh(y,100*vals,left=100*base,color=color,height=.52,label=tag);base+=vals
        ax.set(yticks=y,yticklabels=labels,ylim=(3.55,-.55),xlim=(0,100),xlabel='Share of false-alarm speaker time (%)',title=ch)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
    name='ami_false_alarm_by_concurrency'
    save_figure(fig,name,'Reference concurrency at false-alarm time across 16 original AMI meetings and four meeting series. False-alarm speaker seconds equal the positive difference in the numbers of active hypotheses and references. Each physical microphone condition and frozen model is scored separately, with zero collar and overlap included. Bar widths pool speaker seconds. Tables retain exact first-stop subsets and series-level bootstrap intervals.',pd.DataFrame(results))
    save(OUT/'summary.json',dict(figure=name,recordings=len(provenance),meetings=len({k.split('/')[0] for k in provenance}),
        model_recordings=len(examples),conditions=results,native_receipts=provenance,nist_parent_sha256=digest(EDA/'all/summary.json'),
        grid_sha256=digest(OUT/'count_pairs.csv.gz'),examples_sha256=digest(OUT/'meeting_errors.csv'),driver_sha256=digest(__file__),
        scope='Post-hoc source-time attribution using the original UEM and frozen native predictions. All MI, FA, CF and reference durations must match independently NIST-cross-checked native scores.'))


if __name__=='__main__':
    main()
