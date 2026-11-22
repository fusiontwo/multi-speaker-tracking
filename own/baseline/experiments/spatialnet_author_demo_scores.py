"""Grade frozen decoding of SpatialNet's author-selected outputs with original references."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from jiwer import process_words
from evaluation.io import digest,read_jsonl,write_jsonl
from experiments.figures import plt,save
from experiments.spatialnet_author_demos import ASSET,M,OUT,inputs


def errors(ref,hyp):
    v=process_words(' '.join(ref),' '.join(hyp))
    return v.substitutions+v.insertions+v.deletions


def main():
    matched=read_jsonl(OUT/'matched.jsonl')
    native=json.loads((OUT/'decoding_complete.json').read_text())
    if native['ledger_sha256']!=digest(OUT/'outputs.jsonl'):raise ValueError('Decoded hypotheses changed')
    lookup={(r['example'],r['key'],r['action']):r for r in read_jsonl(OUT/'outputs.jsonl')}
    sources=inputs();lexical=[]
    repeated=set(json.loads((M/'libricss_source_reuse.json').read_text())['overlap']['source_utterance_id']['common_ids'])
    chars={r['utterance_id']:r for r in read_jsonl('results/failure_analysis/ground_truth_utterances.jsonl') if r['dataset']=='libricss'}
    for m in matched:
        i=m['example'];key=m['key'];reference=sources[key]['reference'];known=chars[m['manifest_utterance_id']]
        start=dict(m,reference=reference,words=len(reference),source_seen_in_dev=m['split']=='dev' or m['source_id'] in repeated,duration=known['duration'],speaker_total_speaking_duration=known['speaker_total_speaking_duration'],
                   overlap_ratio=known['overlap_ratio'],concurrent_speaker_count=known['concurrent_speaker_count'])
        controls=[lookup[i,key,control] for control in ('original_raw','author_raw')]
        for control,pred in zip(('original_raw','author_raw'),controls):
            err=errors(reference,pred['text']);lexical.append(dict(start,action=control,errors=err,hypothesis=pred['text'],margin=pred['margin'],stream=None))
        for model in ('small','large','local'):
            opts=[lookup[i,key,model+'_'+str(n)] for n in range(2)]
            es=[errors(reference,p['text']) for p in opts]
            for policy,j in [('oracle',int(np.argmin(es))),('margin',int(np.argmax([p['margin'] for p in opts])))]:
                chosen=opts[j]
                lexical.append(dict(start,action=model+'_'+policy,errors=es[j],hypothesis=chosen['text'],margin=chosen['margin'],stream=j,stream_errors=es))
    write_jsonl(OUT/'scored.jsonl',lexical)
    f=pd.DataFrame(lexical)
    summaries=[]
    cohorts=list(f.groupby(['scope','split']))
    cohorts.append((('author_anchor_source_disjoint','test'),f[(f.scope=='author_anchor') & (f.split=='test') & ~f.source_seen_in_dev]))
    for (scope,split),group in cohorts:
        pivot=group.pivot(index=['example','key'],columns='action',values='errors')
        for action,g in group.groupby('action'):
            raw=pivot.author_raw;post=pivot[action]
            cluster=g.set_index(['example','key']).assign(before=raw).groupby('parent')[['errors','before','words']].sum().to_numpy()
            interval=None
            if len(cluster)>1:
                samples=cluster[np.random.default_rng(2026).integers(0,len(cluster),(2000,len(cluster)))].sum(axis=1)
                interval=np.quantile((samples[:,0]-samples[:,1])/samples[:,2],[.025,.975]).tolist()
            summaries.append(dict(scope=scope,split=split,action=action,utterances=len(g),parents=g.parent.nunique(),words=int(g.words.sum()),
                errors=int(post.sum()),WER=post.sum()/g.words.sum(),improved=int((raw>post).sum()),harmed=int((raw<post).sum()),
                newly_exact=int(((raw>0)&post.eq(0)).sum()),lost_exact=int((raw.eq(0)&(post>0)).sum()),paired_WER_delta_CI95=interval))
    pool=f[(f.scope=='author_anchor')&(f.split=='test')].pivot(index=['example','key'],columns='action',values='errors')
    comparative=dict(improved_large_only=int(((pool.large_oracle<pool.author_raw)&(pool.small_oracle>=pool.author_raw)).sum()),
        improved_small_only=int(((pool.small_oracle<pool.author_raw)&(pool.large_oracle>=pool.author_raw)).sum()),
        either_oracle_bypass_errors=int(pool[['small_oracle','large_oracle','author_raw']].min(axis=1).sum()),
        both_improve=int(((pool.large_oracle<pool.author_raw)&(pool.small_oracle<pool.author_raw)).sum()))
    data=f[(f.scope=='author_anchor')&f.action.isin(['author_raw','small_oracle','large_oracle','local_oracle'])].copy()
    keys=['author_raw','local_oracle','small_oracle','large_oracle'];labels=['Published mix','Local Small, 1,000 updates','Published Small','Published Large']
    fig,ax=plt.subplots(figsize=(6.4,2.7),layout='constrained')
    for k,label,c,marker in zip(keys,labels,['#66747f','#b88446','#377480','#9b4e66'],['o','^','s','D']):
        s=data[data.action==k].sort_values('example');x=s.example+(keys.index(k)-1.5)*.11
        ax.scatter(x,100*s.errors/s.words,s=20,marker=marker,color=c,label=label)
    dev=data[data.split.eq('dev')].example.unique()
    for i in dev:ax.axvspan(i-.43,i+.43,color='#9fa9af',alpha=.14,zorder=-2)
    ax.set_xticks(range(1,11));ax.set_xlabel('Publisher example (shading marks development)');ax.set_ylabel('Utterance WER (%)');ax.grid(axis='y',alpha=.18)
    fig.legend(*ax.get_legend_handles_labels(),loc='outside upper center',ncols=2,frameon=False,fontsize=7)
    save(fig,'spatialnet_published_stream_recognition','Native LibriCSS BLSTM/Kaldi recognition on every source-verified anchor in the public SpatialNet demonstration. Markers compare the published mixture channel zero, the local 1,000-update Small and the authors’ trained Small/Large outputs. Separated systems use the lower-error stream given the anchor reference. Grey shading marks the development recording. The authors selected the examples, all at 40% nominal overlap. These points do not estimate the full corpus error rate.',data[['scope','split','example','key','action','parent','words','errors']])
    result=dict(anchor_examples=sum(r['scope']=='author_anchor' for r in matched),extra_verified=sum(r['scope']=='additional_complete' for r in matched),
        release_files=len(json.loads((ASSET/'inventory.json').read_text())['assets']),scopes=summaries,complementarity= comparative,
        worst_quarter_correlation=min(r['exact_registration']['min_quarter_channel_corr'] for r in matched if r['scope']=='author_anchor'),
        maximum_relative_residual=max(r['exact_registration']['relative_residual'] for r in matched if r['scope']=='author_anchor'),
        scored_sha256=digest(OUT/'scored.jsonl'),asr_output_sha256=native['ledger_sha256'],native_protocol_sha256=native['protocol_sha256'],analysis_sha256=digest(__file__),
        scope='Two variants of actual author-published trained-model outputs. Ten hand-selected recordings, no exact released model weights or full corpus inference. Secondary sources evaluated only when all samples are verified. Target reference used only to score, choose oracle streams and conduct retrospective action analysis.')
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print([(r['scope'],r['split'],r['action'],r['errors'],r['words']) for r in summaries if r['action'] in keys],flush=True)


if __name__=='__main__':main()
