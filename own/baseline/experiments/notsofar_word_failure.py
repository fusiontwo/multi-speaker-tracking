"""Measure word-coverage gains and damage from assigning the same recognized words to speakers."""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest,read_jsonl
from evaluation.intervals import merge
from experiments.figures import plt,save

BASE=Path('results/metrics/notsofar_timed_asr/test')
OUT=Path('results/metrics/notsofar_word_failure')
ACTIONS=['baseline','hybrid_alpha1','hybrid_alpha2','eda_baseline']


def main():
    OUT.mkdir(exist_ok=True)
    done=json.loads((BASE/'scoring_complete.json').read_text())
    if digest(BASE/'summary.json')!=done['summary_sha256'] or done['meetings']!=129:raise ValueError('Require complete test scoring')
    scores=json.loads((BASE/'summary.json').read_text())
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='notsofar' and s['split']=='test'}
    activity={k:merge([(u['start'],u['end']) for u in s['utterances']]) for k,s in sessions.items()}
    matrices=[];fp=[]
    for sid in sorted(scores['receipts']):
        folder=BASE/sid;p=folder/'word_scores.json'
        if digest(p)!=scores['receipts'][sid]:raise ValueError('Changed normalized word alignment')
        z=json.loads(p.read_text())
        for name,h in z['files'].items():
            if digest(folder/name)!=h:raise ValueError('Damaged word ledger')
        long=pd.read_json(folder/'utterance_word_errors.jsonl.gz',lines=True,convert_dates=False)
        pivot=long.pivot(index='utterance',columns='model',values='all_reference_words_correct')
        info=long[long.model.eq('baseline')].set_index('utterance')
        data=info[['session','recording','reference_speaker','start','end','duration','reference_words','speaker_total_speaking_duration','concurrent_speaker_count','overlap_ratio']].join(pivot,validate='one_to_one')
        if len(data)!=z['utterances'] or data[pivot.columns].isna().any().any():raise ValueError('Missing matched speaker action')
        matrices.append(data.reset_index())
        with gzip.open(folder/'insertions.jsonl.gz','rt') as f:
            for ln in f:
                r=json.loads(ln);covered=any(min(r['end'],b)>max(r['start'],a) for a,b in activity[sid])
                fp.append(dict(session=sid,model=r['model'],start=r['start'],end=r['end'],word=r['word'],predicted_speaker=r['predicted_speaker'],overlaps_any_annotated_turn=covered))
    df=pd.concat(matrices,ignore_index=True);repeated=pd.DataFrame(fp)
    matrix=OUT/'per_utterance.csv.gz';df.to_csv(matrix,index=False,compression={'method':'gzip','mtime':0})
    ins=OUT/'insertions.csv.gz';repeated.to_csv(ins,index=False,compression={'method':'gzip','mtime':0})
    settings={'all':df,'solo':df[df.overlap_ratio.eq(0)],'overlapped':df[df.overlap_ratio.gt(0)],'duration at most 1 s':df[df.duration.le(1)]}
    rows=[];unions=[]
    for label,group in settings.items():
        prior=group.baseline.astype(bool);keep=group[ACTIONS].astype(bool);gain=keep & (~prior).values[:,None]
        union=gain.any(axis=1)
        for action in ACTIONS+['single_stream','reference_activity']:
            recovered=~prior & group[action];lost=prior & ~group[action]
            rows.append(dict(condition=label,action=action,utterances=len(group),meetings=group.session.nunique(),initially_incomplete=int((~prior).sum()),
                initially_fully_covered=int(prior.sum()),recovered=int(recovered.sum()),damaged=int(lost.sum()),
                unique_vs_other_local_actions=int((gain[action]&gain.sum(axis=1).eq(1)).sum()) if action in ACTIONS else None))
        byme=gain.assign(union=union,incomplete=~prior,session=group.session).groupby('session').sum()
        arr=byme[ACTIONS+['union','incomplete']].to_numpy()
        boot=arr[np.random.default_rng(2026).integers(0,len(arr),(2000,len(arr)))].sum(1)
        valid=boot[:,-1]>0
        gap=(boot[valid,-2]-boot[valid,:len(ACTIONS)].max(1))/boot[valid,-1]
        best=int(gain.sum().max())
        unions.append(dict(condition=label,baseline_incomplete=int((~prior).sum()),union=int(union.sum()),best_fixed=best,
            gap=int(union.sum())-best,extra_fraction_ci95=np.quantile(gap,[.025,.975]).tolist() if len(gap) else None))
    counts=repeated.groupby(['model','overlaps_any_annotated_turn']).size().reset_index(name='insertions')
    counts.to_csv(OUT/'insertion_support.csv',index=False)
    table=pd.DataFrame(rows);table.to_csv(OUT/'action_coverage.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(6.8,2.9),layout='constrained')
    actions=['hybrid_alpha1','hybrid_alpha2','eda_baseline','reference_activity']
    for ax,label in zip(axes,['solo','overlapped']):
        src=table[table.condition.eq(label)].set_index('action')
        y=np.arange(len(actions));r=src.loc[actions,'recovered'].to_numpy();h=src.loc[actions,'damaged'].to_numpy()
        ax.barh(y,r,height=.52,color='#397583',label='Gained');ax.barh(y,-h,height=.52,color='#ac6759',label='Lost')
        ax.axvline(0,c='#53585f',lw=.7);ax.set_yticks(y,['Hybrid α=1','Hybrid α=2','EDA','Ref. activity']);ax.invert_yaxis()
        ax.set_title('No overlap' if label=='solo' else 'Any overlap');ax.set_xlabel('Reference utterances');ax.grid(axis='x',alpha=.15)
    axes[1].legend(frameon=False,ncols=2,loc='upper right',fontsize=7)
    save(fig,'notsofar_identity_word_coverage','Word coverage gained or lost relative to the locally trained decoupled TA on 129 held-out NOTSOFAR meetings. Every action sees the same raw-channel Kaldi words. A covered reference utterance has all of its timed reference words correctly aligned under the 5 s tcpWER assignment. Insertions have their own ledger and are excluded from this coverage definition. Each profile receives a session-wide reference permutation only during scoring. Ref. activity additionally supplies reference timing and speaker labels during word assignment.',table)
    result=dict(utterances=len(df),meetings=df.session.nunique(),conditions=rows,upper_bounds=unions,
        insertion_support=counts.to_dict('records'),matrix_sha256=digest(matrix),insertions_sha256=digest(ins),inputs_sha256=digest(BASE/'summary.json'),
        code_sha256=digest(__file__),scope='Attribution changes on fixed audio and identical recognized tokens. Coverage is not lexical exactness in the presence of insertions. Different optimal reference permutations across profiles make the union an analysis upper bound. Speech outside annotated intervals may reflect timing error or unannotated sound.')
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
