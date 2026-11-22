"""Pair every native development utterance across the raw signal and saved SpatialNet steps."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest, read_jsonl
from experiments.figures import plt, save as save_figure
from scripts.serial_experiments import save

BASE = Path('results/metrics/spatialnet_intermediate_dev')
RAW = Path('results/metrics/libricss_original_asr_dev')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('cohort',choices=['2100','paired'])
    cohort=parser.parse_args().cohort
    steps=[2100] if cohort=='2100' else [1000,2100]
    out=BASE/('condition_'+cohort)
    out.mkdir(exist_ok=True)
    parent=json.loads((RAW/'summary.json').read_text())['corrected_dev_min']
    grid={k:parent[k] for k in ['lmwt','word_insertion_penalty']}
    score=next(g for g in read_jsonl(RAW/'scores.jsonl') if all(g[k]==v for k,v in grid.items()))
    raw={r['utterance_id']:r for r in score['utterances']}
    inputs={r['utterance_id']:r for r in read_jsonl(RAW/'inputs.jsonl')}
    if len(raw)!=544 or set(raw)!=set(inputs):
        raise ValueError('Native development roster differs')
    rows={}
    for uid,r in raw.items():
        q=inputs[uid]
        rows[uid]=dict(utterance_id=uid,source_utterance=q['manifest_utterance_id'],session=q['session'],
                 reference_words=r['reference_words'],raw=r['word_errors'],source_seconds=q['frames']/16000)
    hashes={str(RAW/k):digest(RAW/k) for k in ['summary.json','scores.jsonl','inputs.jsonl']}
    for step in steps:
        d=BASE/str(step);src=d/'summary.json';s=json.loads(src.read_text())
        p=json.loads((d/'protocol.json').read_text())
        if p['grid']!=grid or digest(d/'protocol.json')!=s['protocol_sha256'] or p['raw_scores_sha256']!=hashes[str(RAW/'scores.jsonl')]:
            raise ValueError('Decoder or source control changed')
        hashes[str(src)]=digest(src)
        seen=set()
        for f,sha in s['groups'].items():
            if digest(d/f)!=sha:raise ValueError('Group checksum mismatch')
            for u in json.loads((d/f).read_text())['utterances']:
                uid=u['utterance_id']
                if uid in seen or u['reference']!=raw[uid]['reference'] or u['reference_words']!=rows[uid]['reference_words']:
                    raise ValueError('Duplicate or mismatched utterance')
                seen.add(uid);rows[uid][str(step)]=u['word_errors']
        if seen!=set(raw) or sum(r[str(step)] for r in rows.values())!=s['word_errors']:
            raise ValueError('Incomplete model predictions')
    table=pd.DataFrame(rows.values()).sort_values('utterance_id')
    results=[]
    for sid,g in [*table.groupby('session'),('all',table)]:
        if sid=='all':
            label='All conditions'
        else:
            overlap=sid.split('_sil')[0].split('_')[-1]
            if float(overlap):label=f'{float(overlap):g}% overlap'
            else:label='0% / long gaps' if '_sil2.9_' in sid else '0% / short gaps'
        for method in ['raw',*map(str,steps)]:
            res=dict(session=sid,condition=label,method=method,turns=len(g),words=g.reference_words.sum(),word_errors=g[method].sum(),
                     WER=g[method].sum()/g.reference_words.sum(),raw_exact=int(g.raw.eq(0).sum()),raw_inexact=int(g.raw.gt(0).sum()),
                     recovered=int((g.raw.gt(0)&g[method].eq(0)).sum()),damaged=int((g.raw.eq(0)&g[method].gt(0)).sum()))
            results.append(res)
    by=pd.DataFrame(results)
    table.to_csv(out/'utterances.csv',index=False);by.to_csv(out/'conditions.csv',index=False)
    figure='spatialnet_dev_checkpoint_words_'+cohort
    fig,ax=plt.subplots(figsize=(5.4,3.3),layout='constrained')
    labels=['All conditions','0% / long gaps','0% / short gaps','10% overlap','20% overlap','30% overlap','40% overlap']
    styles=[('raw','Original microphone','#555b5c','o')]+[(str(s),f'{s:,} updates',('#527888' if s==1000 else '#b36541'),('D' if s==1000 else 's')) for s in steps]
    for offset,(method,label,color,mark) in zip(np.linspace(-.14,.14,len(styles)),styles,strict=True):
        xs=by[by.method.eq(method)].set_index('condition').loc[labels,'WER'].to_numpy()*100
        ax.plot(xs,np.arange(len(labels))+offset,marker=mark,ls='none',label=label,color=color,ms=4.5)
    ax.axhline(.5,color='.8',lw=.7)
    ax.set_yticks(range(len(labels)),labels);ax.invert_yaxis();ax.set_xlim(left=0)
    ax.grid(axis='x',alpha=.2);ax.set_xlabel('Word error rate (%)')
    fig.legend(*ax.get_legend_handles_labels(),loc='outside lower center',ncols=len(styles),fontsize=8,frameon=False)
    save_figure(fig,figure,'Word error rate on all 544 released LibriCSS session0 development utterances using the original BLSTM/Kaldi decoder. All conditions share the raw-development language-model weight and insertion penalty. For each multichannel checkpoint the reference selects one of two actual output streams. Word counts weight the aggregate. The six recording conditions share one parent session.',by)
    fine={}
    if cohort=='paired':
        a=table['1000'];b=table['2100']
        fine=dict(fewer_word_edits=int((b<a).sum()),more_word_edits=int((b>a).sum()),tied_word_edits=int((a==b).sum()),
                  earlier_exact_lost=int((a.eq(0)&b.gt(0)).sum()),later_new_exact=int((a.gt(0)&b.eq(0)).sum()),
                  neither_single_checkpoint_minimum_edits=min(a.sum(),b.sum()).item()-np.minimum(a,b).sum().item())
    save(out/'summary.json',dict(steps=steps,turns=len(table),parents=1,reference_words=int(table.reference_words.sum()),
             source_hashes=hashes,turns_sha256=digest(out/'utterances.csv'),conditions_sha256=digest(out/'conditions.csv'),paired=fine,
             figure=figure,code_sha256=digest(__file__),scope='Descriptive performance for one development parent session. Every checkpoint uses unchanged seven-channel input, native decoder and evaluation-only reference stream selection.'))


if __name__=='__main__':
    main()
