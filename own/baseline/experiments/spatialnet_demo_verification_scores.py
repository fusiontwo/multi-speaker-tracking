"""Score fixed acoustic choices on the published original SpatialNet examples."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest, read_jsonl, write_jsonl
from experiments.figures import plt, save
from experiments.spatialnet_author_demo_scores import errors
from experiments.spatialnet_demo_verification import DEMO, OUT


def main():
    predicted = OUT/'predictions.jsonl'
    seal = json.loads((OUT/'prediction_complete.json').read_text())
    if digest(predicted) != seal['predictions_sha256']:
        raise ValueError('Acoustic selection ledger changed')
    decoded = {(r['example'],r['key'],r['action']):r for r in read_jsonl(DEMO/'outputs.jsonl')}
    scored = {(r['example'],r['key'],r['action']):r for r in read_jsonl(DEMO/'scored.jsonl')}
    records=[]
    for decision in read_jsonl(predicted):
        root=(decision['example'],decision['key'])
        raw=scored[root+('author_raw',)]
        margin=scored[root+(decision['method']+'_margin',)]
        oracle=scored[root+(decision['method']+'_oracle',)]
        picked=decoded[root+(decision['selected'],)]
        value=errors(raw['reference'],picked['text'])
        records.append(dict(**decision,speaker=raw['speaker'],source_seen_in_dev=raw['source_seen_in_dev'],
            target_reference=raw['reference'],hypothesis=picked['text'],words=raw['words'],errors=value,
            oracle_errors=oracle['errors'],raw_errors=raw['errors'],margin_errors=margin['errors'],
            enrolled=decision['enrollment'] is not None,used_bypass=decision['selected']=='author_raw'))
    if len(records)!=44:raise ValueError('Missing a trained two-stream decision')
    write_jsonl(OUT/'scored.jsonl',records)
    frame=pd.DataFrame(records)
    cohorts=[(k[0],k[1],v) for k,v in frame.groupby(['scope','split'])]
    test=frame[frame.scope.eq('author_anchor') & frame.split.eq('test')]
    cohorts+= [('author_anchor_source_disjoint','test',test[~test.source_seen_in_dev]),
               ('author_anchor_enrolled','test',test[test.enrolled])]
    summaries=[]
    for scope,split,rows in cohorts:
        for (method,guide),x in rows.groupby(['method','guide']):
            v=x.groupby('parent')[['errors','raw_errors','margin_errors','oracle_errors','words']].sum().to_numpy()
            interval=None
            if len(v)>1:
                boots=v[np.random.default_rng(2026).integers(0,len(v),(2000,len(v)))].sum(1)
                interval=np.quantile((boots[:,0]-boots[:,2])/boots[:,4],[.025,.975]).tolist()
            summaries.append(dict(scope=scope,split=split,method=method,guide=guide,n=len(x),parents=len(v),words=int(x.words.sum()),
                errors=int(x.errors.sum()),raw_errors=int(x.raw_errors.sum()),margin_errors=int(x.margin_errors.sum()),oracle_errors=int(x.oracle_errors.sum()),
                raw_improved=int(x.errors.lt(x.raw_errors).sum()),raw_harmed=int(x.errors.gt(x.raw_errors).sum()),bypassed=int(x.used_bypass.sum()),
                lost_exact=int((x.errors.gt(0)&x.raw_errors.eq(0)).sum()),new_exact=int((x.errors.eq(0)&x.raw_errors.gt(0)).sum()),
                same_edits_as_oracle=int(x.errors.eq(x.oracle_errors).sum()),WER_delta_vs_margin_CI95=interval))
    data=pd.DataFrame(summaries)
    fig,axes=plt.subplots(1,2,figsize=(6.4,2.8),sharey=True,layout='constrained')
    for ax,(method,part) in zip(axes,test.groupby('method',sort=False)):
        x=part[part.guide.eq('past')]
        y=part[part.guide.eq('author_raw')].set_index('key').loc[x.key]
        values=np.array([x.margin_errors.to_numpy(),y.errors.to_numpy(),x.errors.to_numpy(),x.oracle_errors.to_numpy()]).T
        for z in values/x.words.to_numpy()[:,None]*100:
            ax.plot(range(4),z,c='#8299a5',lw=.7,alpha=.55)
        ax.plot(range(4),100*values.sum(0)/x.words.sum(),color='#245f74',lw=2,marker='o',ms=3.5,label='Pooled WER')
        ax.set_title(method.capitalize());ax.set_xticks(range(4),['ASR\nmargin','Raw\nvoice','Past\nvoice','Reference\nchoice']);ax.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('Target word error rate (%)');axes[1].legend(loc='upper right',frameon=False,fontsize=7)
    save(fig,'spatialnet_published_target_verification','Target word error rates on nine author-selected LibriCSS test anchors (295 words, seven parent sessions). Thin curves are paired utterances. The bold curve pools their words. Acoustic similarity compares each output with the raw input or two seconds of earlier isolated speech using frozen ECAPA-TDNN. The past-voice condition is supplied the target identity and reference enrollment timing and bypasses one anchor without enrollment. Reference choice is the lower-edit output. All four policies use the same two author outputs per model.',test[['method','guide','example','key','parent','words','errors','raw_errors','margin_errors','oracle_errors','used_bypass']])
    result=dict(cohorts=summaries,decision_receipt=digest(OUT/'prediction_complete.json'),scored_sha256=digest(OUT/'scored.jsonl'),
        source_sha256=digest(__file__),asr_sha256=digest(DEMO/'outputs.jsonl'),scope='Author-selected 40% overlap. Both acoustic policies see oracle-supplied target boundaries. Past enrollment also uses the known target identity and earlier annotated solo intervals. No decision uses a transcript. Selection policy was specified after the earlier margin/oracle evaluation, so the same demonstration is exploratory.')
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(data[(data.scope=='author_anchor') & (data.split=='test')][['method','guide','errors','raw_errors','margin_errors','oracle_errors','bypassed']].to_string(index=False))


if __name__=='__main__':main()
