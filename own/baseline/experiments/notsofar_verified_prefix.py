"""Audit the two word reference conventions on every intact NOTSOFAR meeting at reboot."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest
from experiments.figures import plt,save

M=Path('results/metrics')
OUT=M/'notsofar_verified_prefix'
ROSTER=Path('results/logs/host_incident_20261122/group_integrity.json')
NATIVE=M/'notsofar_timed_asr/test'
OFF=M/'notsofar_organizer_asr/test'
ORDER=['single_stream','baseline','hybrid_alpha1','hybrid_alpha2','eda_baseline','reference_activity']


def main():
    plan=json.loads(ROSTER.read_text())['notsofar_timed_asr/test']
    if plan['verified']!=22:raise ValueError('Different recovery-time roster')
    OUT.mkdir(exist_ok=True)
    rows=[];sources=[];changes=[]
    for item in plan['groups']:
        sid=item['group'];folder=NATIVE/sid;complete=folder/'complete.json'
        src=folder/'word_scores.json';org=OFF/sid/'scores.json'
        d=json.loads(src.read_text());o=json.loads(org.read_text())
        ch=digest(folder/'ctm.jsonl')
        if digest(complete)!=item['receipt_sha256'] or d['hypothesis_sha256']!=ch or o['aligned_sha256']!=ch:
            raise ValueError('Two scores must use identical recognized words')
        if d['source_sha256']!=digest('experiments/notsofar_word_attribution.py') or o['official_code_sha256']!=digest('vendor/notsofar_challenge/utils/scoring.py'):
            raise ValueError('Unexpected word scorer')
        for name,sha in d['files'].items():
            if digest(folder/name)!=sha:raise ValueError('Changed scored words')
        sources.append(dict(session=sid,native=digest(src),organizer=digest(org),ctm=ch))
        words=pd.read_json(folder/'utterance_word_errors.jsonl.gz',lines=True)
        counts=words.pivot(index='utterance',columns='model',values='all_reference_words_correct')
        if counts.isna().any().any():raise ValueError('Missing common target turn')
        for n in ORDER:
            a=d['conditions'][n];b=next(v for v in o['conditions'] if v['profile']==n)
            prior=counts.baseline.astype(bool);now=counts[n].astype(bool)
            changes.append(dict(session=sid,profile=n,turns=len(counts),baseline_covered=int(prior.sum()),
                gained=int((now&~prior).sum()),lost=int((prior&~now).sum())))
            for name,num,den in [('timed cpWER',a['cpWER']['errors'],a['cpWER']['length']),
                                 ('timed tcpWER',a['tcpWER']['errors'],a['tcpWER']['length']),
                                 ('organizer tcpWER',b['tc_errors'],b['tc_words'])]:
                rows.append(dict(session=sid,profile=n,metric=name,errors=num,words=den))
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'meetings.csv',index=False)
    transitions=pd.DataFrame(changes);transitions.to_csv(OUT/'coverage_changes.csv',index=False)
    summary=[]
    for (n,metric),g in frame.groupby(['profile','metric']):
        a=g[['errors','words']].to_numpy()
        z=a[np.random.default_rng(2026).integers(0,len(a),(2000,len(a)))].sum(1)
        summary.append(dict(profile=n,metric=metric,words=int(a[:,1].sum()),errors=int(a[:,0].sum()),rate=float(a[:,0].sum()/a[:,1].sum()),
                            ci95=np.quantile(z[:,0]/z[:,1],[.025,.975]).tolist()))
    table=pd.DataFrame(summary)
    fig,ax=plt.subplots(figsize=(6.3,2.75),layout='constrained')
    labels=['Raw stream','TA','Hybrid α=1','Hybrid α=2','EDA','Reference activity']
    for (metric,marker,color),offset in zip([('timed cpWER','o','#737477'),('timed tcpWER','^','#007789'),('organizer tcpWER','s','#A75030')],[-.18,0,.18]):
        v=table[table.metric==metric].set_index('profile').loc[ORDER]
        bounds=np.array(v.ci95.to_list());y=v.rate.to_numpy()
        ax.errorbar(np.arange(len(v))+offset,100*y,yerr=100*np.maximum(0,np.stack([y-bounds[:,0],bounds[:,1]-y])),fmt=marker,ms=3.8,capsize=2,color=color,label=metric)
    ax.set_xticks(np.arange(len(labels)),labels,fontsize=8);ax.set_ylabel('Word error rate (%)');ax.grid(axis='y',color='.92')
    fig.legend(*ax.get_legend_handles_labels(),loc='outside upper center',ncols=3,frameon=False,fontsize=8)
    save(fig,'notsofar_verified_word_scores','Speaker-attributed word error on all 22 intact NOTSOFAR test meetings at the interruption. Identical continuous Kaldi words enter six speaker-assignment conditions. The local timing evaluation uses individual reference word times. The separate organizer evaluation uses the official turn-normalization and scoring code. Both constrained metrics use a 5 s collar. Intervals resample meetings. The supplied reference activity uses oracle labels and the prefix was selected by processing order.',table)
    result=dict(meetings=len(sources),turns=sum(r['turns'] for r in changes if r['profile']=='baseline'),
        conditions=summary,coverage=transitions.groupby('profile')[['turns','baseline_covered','gained','lost']].sum().to_dict('index'),
        inputs=sources,roster=digest(ROSTER),code=digest(__file__),scope='Recovery-time prefix, fixed recognition and independently scored native/organizer references. Coverage requires all reference words correct; insertions remain separate.')
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
