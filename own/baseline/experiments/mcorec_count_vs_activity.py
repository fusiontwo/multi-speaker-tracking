"""Pair error-rate and count-error changes within original, labeled MCoRec development sessions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest
from experiments.figures import plt,save as save_figure
from scripts.serial_experiments import save

ROOT=Path('results/metrics/mcorec_development_diarization')


def main():
    native=json.loads((ROOT/'summary.json').read_text());file=ROOT/'sessions.csv'
    if digest(file)!=native['table_sha256']:raise ValueError('Changed source scores')
    data=pd.read_csv(file)
    data['err']=data[['miss_seconds','false_alarm_seconds','confusion_seconds']].sum(axis=1)
    data['count_abs']=(data.first_stop-data.ref_count).abs()
    base=data[data.profile.eq('baseline')].set_index('session').sort_index()
    profiles=['hybrid_alpha1','hybrid_alpha2','eda_baseline']
    results=[];details=[]
    fig,axes=plt.subplots(1,2,sharey=True,figsize=(7.1,2.65),layout='constrained')
    for i,p in enumerate(profiles):
        x=data[data.profile.eq(p)].set_index('session').sort_index()
        if not x.index.equals(base.index) or not x.reference_speaker_seconds.equals(base.reference_speaker_seconds):raise ValueError('Unequal paired references')
        a=(x.err-base.err).to_numpy();b=(x.count_abs-base.count_abs).to_numpy();duration=x.reference_speaker_seconds.to_numpy()
        ix=np.random.default_rng(2026).integers(0,len(x),(4000,len(x)))
        estimates=[100*a.sum()/duration.sum(),b.mean()]
        draws=[100*a[ix].sum(axis=1)/duration[ix].sum(axis=1),b[ix].mean(axis=1)]
        for k,(value,dist) in enumerate(zip(estimates,draws)):
            bounds=np.quantile(dist,[.025,.975]);ax=axes[k]
            ax.hlines(i,*bounds,color='#537b83',lw=1.6);ax.plot(value,i,'D',color='#984f33',ms=5)
            results.append(dict(profile=p,metric=['DER difference (pp)','Count MAE difference (speakers)'][k],
                                mean=value,lower=bounds[0],upper=bounds[1],meetings=len(x)))
        for j,key in enumerate(x.index):
            details.append(dict(session=key,profile=p,ref_s=duration[j],error_s_change=a[j],absolute_count_error_change=b[j]))
    for k,ax in enumerate(axes):
        ax.set(yticks=range(3),yticklabels=['TA hybrid α=1','TA hybrid α=2','EDA'],ylim=(2.45,-.45),xlabel=['DER difference (percentage points)','Count MAE difference (speakers)'][k])
        ax.axvline(0,ls='--',color='#60696a',lw=.8);ax.grid(axis='x',alpha=.18)
    name='mcorec_development_count_vs_der'
    save_figure(fig,name,'Each frozen model is compared with the baseline TA within the same 25 MCoRec development meetings. Diamonds are pooled DER differences or mean absolute first-stop count-error differences. Lines are 95% intervals from 4,000 paired meeting bootstrap samples. The two panels use different units. Positive differences indicate greater error. These meetings contributed to checkpoint selection.',pd.DataFrame(results))
    table=ROOT/'paired_model_differences.csv';pd.DataFrame(details).to_csv(table,index=False)
    save(ROOT/'count_and_activity.json',dict(contrasts=results,pairs_sha256=digest(table),figure=name,source_sha256=digest(ROOT/'summary.json'),
        figure_table_sha256=digest(Path('results/tables')/(name+'.csv')),driver_sha256=digest(__file__)))


if __name__=='__main__':main()
