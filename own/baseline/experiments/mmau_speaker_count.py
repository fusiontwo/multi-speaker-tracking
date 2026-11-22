"""Evaluate the published speech Counting questions using frozen DIRECT answers and EEND counts."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from baselines.beyond_der.data import features
from baselines.beyond_der.model import decode_segments
from baselines.beyond_der.run import load_checkpoint
from evaluation.io import digest,read_jsonl,write_jsonl
from experiments.figures import plt,save as figure
from scripts.serial_experiments import save

OUT=Path('results/metrics/mmau_speaker_count')
BASE=Path('results/metrics/mmau_direct_full')
NAMES=('baseline','hybrid_alpha1','hybrid_alpha2','eda_baseline')
NUM={name:i for i,name in enumerate(['zero','one','two','three','four','five','six','seven','eight','nine','ten'])}
LABEL={'DIRECT':'Qwen DIRECT','baseline':'TA','hybrid_alpha1':'TA hybrid α=1','hybrid_alpha2':'TA hybrid α=2','eda_baseline':'EDA'}


def decode(plan,weights,thresholds):
    models={};front=None
    for name,p in weights.items():
        net,cfg,state=load_checkpoint(p,'cuda')
        if front is not None and front!=cfg:raise ValueError('Inconsistent frozen frontends')
        models[name]=net;front=cfg
    clip=importlib.import_module('baselines.raise.backends').AudioClip
    all_rows=[]
    for row in plan:
        audio,sr=sf.read(row['path'],dtype='float32',always_2d=True)
        if digest(row['path'])!=row['sha256']:raise ValueError('Changed original MMAU waveform')
        mono=clip(audio,sr).mono(16000)
        if len(mono)!=row['resampled'] or len(mono[:480000])!=row['retained']:raise ValueError('Different original Qwen crop')
        samples=mono[:480000]
        start=time.perf_counter();feat=features(samples[:,None],16000,front).cuda();torch.cuda.synchronize();frontend=time.perf_counter()-start
        for name,net in models.items():
            gen=torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(('2026|'+row['sha256']).encode()).digest()[:8],'little'))
            torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            with torch.inference_mode():
                out=net(feat[None],generator=gen)
                count,segments=decode_segments(out,len(samples)/16000,front.frame_shift/1000,thresholds['activity'],thresholds['existence'])
            torch.cuda.synchronize()
            all_rows.append(dict(id=row['id'],model=name,estimated_count=count,seconds=time.perf_counter()-start,shared_frontend_s=frontend,
                peak_cuda_bytes=torch.cuda.max_memory_allocated(),audio_sha256=row['sha256'],sample_sha256=hashlib.sha256(samples.tobytes()).hexdigest(),
                existence_probabilities=out['existence_logits'][0].sigmoid().cpu().tolist(),segments=segments))
    return all_rows


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    OUT.mkdir(exist_ok=True);meta=Path('data_external/mmau/metadata.jsonl')
    state=json.loads((BASE/'protocol.json').read_text())
    corpus=read_jsonl(meta);items=[r for r in corpus if r['task']=='speech' and r['sub-category']=='Counting']
    if len(items)!=29 or digest(meta)!=state['metadata_sha256']:raise ValueError('MMAU speech counting taxonomy changed')
    predictions={r['id']:r for r in read_jsonl(BASE/'predictions.jsonl')}
    assets={n:Path('checkpoints/beyond_der_local_'+n+'/averaged.pt') for n in NAMES}
    cfg=Path('configs/beyond_der_local_evaluation.json');thresholds=json.loads(cfg.read_text())['thresholds']
    plan=[]
    for r in items:
        q=predictions[r['id']]
        plan.append(dict(id=r['id'],path=r['audio_path'],sha256=q['audio_sha256'],resampled=q['resampled_input_samples'],retained=q['retained_samples']))
    pp=OUT/'protocol.json'
    protocol=dict(code_sha256=digest(__file__),metadata_sha256=digest(meta),direct_output_sha256=digest(BASE/'predictions.jsonl'),config_sha256=digest(cfg),
        model_sha256={n:digest(p) for n,p in assets.items()},counting_question_ids=[r['id'] for r in plan],seed=2026,
        cohort='Every original MMAU test-mini speech item with Counting subtype. Primary complete-audio cohort uses the same Qwen mono resampling and 30 s limit. Truncated clips reported separately. DIRECT sees the multiple-choice question; EEND predicts an unconstrained first-stop count from audio. No speaker IDs or intervals supplied by the question benchmark. Exploratory secondary analysis.',qa_scored_before=True)
    if pp.is_file() and json.loads(pp.read_text())!=protocol:raise ValueError('Inconsistent counting study')
    save(pp,protocol);native=OUT/'eend.jsonl';seal=OUT/'predictions_complete.json'
    if not seal.exists():
        torch.manual_seed(2026);torch.set_num_threads(2)
        write_jsonl(native,decode(plan,assets,thresholds))
        save(seal,dict(output_sha256=digest(native),protocol_sha256=digest(pp)))
    if json.loads(seal.read_text())['output_sha256']!=digest(native):raise ValueError('Corrupt EEND output')
    # Read the numeric benchmark answers only after preserving all cross-task counts.
    lookup={r['id']:r for r in items};rr=[]
    for v in read_jsonl(native):
        key=v['id'];a=lookup[key];rr.append(dict(id=key,sha256=v['audio_sha256'],model=v['model'],reference_count=NUM[a['answer']],estimated_count=v['estimated_count'],
            truncated=predictions[key]['truncated_samples']>0,choices_supplied=False))
    official=pd.read_csv('results/tables/mmau_direct_questions.csv')
    for a in items:
        key=a['id'];r=predictions[key];out=r['answer']
        chosen=NUM[a['choices'][out['choice']].lower()] if out['valid'] else None
        rr.append(dict(id=key,sha256=r['audio_sha256'],model='DIRECT',reference_count=NUM[a['answer']],estimated_count=chosen,truncated=r['truncated_samples']>0,choices_supplied=True))
    df=pd.DataFrame(rr);df['correct']=df.estimated_count.eq(df.reference_count);df['absolute_error']=(df.estimated_count-df.reference_count).abs()
    table=OUT/'questions.csv';df.to_csv(table,index=False)
    stats=[]
    for title,s in [('whole clip',df[~df.truncated]),('truncated',df[df.truncated]),('all',df)]:
        for name,g in s.groupby('model'):
            per=g.groupby('sha256').correct.agg(['sum','size']).to_numpy()
            draws=per[np.random.default_rng(2026).integers(0,len(per),(2000,len(per)))].sum(1)
            ci=np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist() if len(per)>1 else None
            stats.append(dict(cohort=title,model=name,n=len(g),unique_audio=len(per),correct=int(g.correct.sum()),valid=int(g.estimated_count.notna().sum()),
                accuracy=float(g.correct.mean()),CI95=ci,conditional_numeric_MAE=float(g.absolute_error.mean()),undercount=int((g.estimated_count<g.reference_count).sum()),overcount=int((g.estimated_count>g.reference_count).sum())))
    qa=[]
    for subtype in ['Counting','Multi Speaker Role Mapping']:
        g=official[official.task.eq('speech')&official.subcategory.eq(subtype)]
        qa.append(dict(subcategory=subtype,n=len(g),unique_audio=g.audio_hash.nunique(),author_correct=int(g.correct.sum()),strict_correct=int(g.strict_correct.sum())))
    d=df[(df.model=='DIRECT')&(~df.truncated)]
    if not d.set_index('id').correct.sort_index().equals(official.set_index('id').loc[d.id].strict_correct.sort_index().rename('correct')):raise ValueError('Strict DIRECT score differs')
    plot=df[~df.truncated].groupby(['model','reference_count']).agg(correct=('correct','sum'),n=('correct','size')).reset_index()
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.05,2.55),layout='constrained',gridspec_kw={'width_ratios':[1,2]})
    for axis,names,title in [(ax,['DIRECT'],'Question and choices'),(bx,list(NAMES),'Audio-only first-stop count')]:
        for i,m in enumerate(names):
            g=plot[plot.model.eq(m)]
            axis.plot(g.reference_count+.045*(i-(len(names)-1)/2),100*g.correct/g.n,marker=['o','s','^','D'][i],lw=1,color=['#206c7b','#ae613b','#5a608c','#596559'][i],label=LABEL[m],ms=3.4)
        axis.set(title=title,xlabel='Annotated speakers',xticks=sorted(d.reference_count.unique()),ylim=(-5,108));axis.grid(axis='y',alpha=.18)
        if len(names)>1:axis.legend(fontsize=5.8,ncols=2,frameon=False,loc='upper left')
    ax.set_ylabel('Exact count (%)')
    figure(fig,'mmau_matched_speaker_counts','All fully retained MMAU test-mini speech Counting clips. Left, strict numeric answer from Qwen2-Audio DIRECT given the choices. Right, unconstrained first-stop counts from four locally trained EEND models on the identical audio prefix. Connecting lines identify models across discrete annotated counts. Rare count strata have few examples; the source table gives each denominator. Longer clips are reported separately with full-clip labels.',plot)
    prior=Path('results/logs/host_incident_20261122/mmau_count_concurrent_probe/eend.jsonl')
    replay=None
    if prior.is_file():
        fields=['id','audio_sha256','sample_sha256','model','estimated_count','segments','existence_probabilities']
        old=[{k:r[k] for k in fields} for r in read_jsonl(prior)]
        new=[{k:r[k] for k in fields} for r in read_jsonl(native)]
        replay=dict(earlier_sha256=digest(prior),matching_outputs=sum(a==b for a,b in zip(old,new)),conditions=len(new),earlier_timing_excluded=True)
        if len(old)!=len(new) or replay['matching_outputs']!=len(new):raise ValueError('Different serialized scientific outputs')
    save(OUT/'summary.json',dict(groups=stats,source_subcategories=qa,cohort_scores_sha256=digest(table),native_predictions_sha256=digest(native),protocol_sha256=digest(pp),serialized_replay=replay,
        question_source='MMAU test-mini MELD speech questions. Ground truth is the official numeric answer. Unavailable speaker timelines preclude speaker-specific miss attribution.'))


if __name__=='__main__':main()
