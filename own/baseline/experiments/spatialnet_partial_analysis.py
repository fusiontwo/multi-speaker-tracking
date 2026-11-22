"""Join original-ASR predictions to the initial speaker misses and measure word recovery."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest, read_jsonl, write_jsonl
from experiments.figures import plt,save

M=Path('results/metrics')
ROOT=M/'spatialnet_thousand_updates_libricss'
RAW=Path('results/failure_analysis/libricss_original_raw_asr.jsonl')
ACTIVITY=Path('results/recovery_oracle/libricss_estimated_alignment.csv')


def paired_stats(frame):
    parents=frame.groupby('leakage_group')[['raw_errors','word_errors','reference_words']].sum()
    v=parents.to_numpy()
    if not len(v) or not v[:,2].sum():return None
    sums=v.sum(0)
    boot=v[np.random.default_rng(2026).integers(0,len(v),(2000,len(v)))].sum(1)
    return dict(utterances=len(frame),parents=len(v),words=int(sums[2]),raw_errors=int(sums[0]),separated_errors=int(sums[1]),
        raw_WER=sums[0]/sums[2],separated_WER=sums[1]/sums[2],delta_CI95=np.quantile((boot[:,1]-boot[:,0])/boot[:,2],[.025,.975]).tolist() if len(v)>1 else None,
        initially_exact=int(frame.raw_errors.eq(0).sum()),newly_exact=int(frame.recovery_success.sum()),
        newly_damaged=int(frame.previously_exact_damaged.sum()),improved=int((frame.word_errors<frame.raw_errors).sum()),
        worsened=int((frame.word_errors>frame.raw_errors).sum()),ties=int((frame.word_errors==frame.raw_errors).sum()))


def analyze(name,dirs):
    dest=ROOT/name;dest.mkdir(exist_ok=True)
    done=dest/'summary.json'
    if done.exists():
        v=json.loads(done.read_text())
        if digest(__file__)!=v['analysis_sha256'] or digest(dest/'utterances.jsonl')!=v['ledger_sha256']:raise ValueError('Changed analysis')
        return
    raw={r['utterance_id']:r for r in read_jsonl(RAW)}
    activities=pd.read_csv(ACTIVITY).set_index('utterance_id')
    required=54 if name=='first' else 4479
    output=[];cost=0;peak=0;receipts={}
    for d in dirs:
        path=d/'completion.json';comp=json.loads(path.read_text())
        assert comp['scored_sha256']==digest(d/'scored.jsonl') and comp['separation_sha256']==digest(d/'separation.jsonl')
        sep={r['utterance_id']:r for r in read_jsonl(d/'separation.jsonl')}
        cost+=comp['seconds'];peak=max(peak,comp['peak_gpu_torch_bytes']);receipts[str(path)]=digest(path)
        for s in read_jsonl(d/'scored.jsonl'):
            key=s['manifest_utterance_id'];r=raw[key];a=activities.loc[key];t=sep[s['utterance_id']]
            if (s['reference']!=r['asr_reference'] or s['reference_words']!=r['reference_words'] or
                    r['word_errors']!=a.raw_asr_word_errors or r['source_sha256']!=t['input_sha256']):
                raise ValueError('Different reference, waveform, raw word errors or utterance identity')
            row=dict(r)
            raw_errors=r['word_errors'];new_errors=s['word_errors']
            row.update(baseline_prediction='SpatialNet-Small_1000_update_original_Kaldi_oracle_stream',channel_subset=list(range(7)),
                native_utterance_id=s['utterance_id'],baseline_asr_hypothesis=r['asr_hypothesis'],raw_errors=raw_errors,
                asr_hypothesis=s['hypothesis'],asr_error=new_errors>0,word_errors=new_errors,WER=new_errors/s['reference_words'] if s['reference_words'] else None,
                streams=s['streams'],stream_errors=s['stream_errors'],oracle_stream=s['oracle_stream'],output_sha256=t['output_sha256'],
                recovery_action='fixed_separation_reference_best_stream',recovery_success=raw_errors>0 and new_errors==0,
                previously_exact_damaged=raw_errors==0 and new_errors>0,initial_SC_coverage=float(a.SC_mapped_activity_recall),
                initially_SC_missed=bool(a.SC_mapped_activity_recall<.05),runtime=t['seconds'],runtime_scope='native per-utterance separation and input verification',
                shared_batch_seconds=comp['seconds'],shared_batch_members=comp['utterances'],shared_batch_path=str(path),
                isolated_end_to_end_latency=None,prediction_status='oracle_boundary_and_output_assignment')
            output.append(row)
    frame=pd.DataFrame(output)
    if len(frame)!=required or frame.utterance_id.nunique()!=required:raise ValueError('Incomplete requested cohort')
    write_jsonl(dest/'utterances.jsonl',output)
    groups={'all':frame,'source absent from dev':frame[~frame.source_seen_in_dev],'source repeated from dev':frame[frame.source_seen_in_dev],
            'initial SC miss':frame[frame.initially_SC_missed],'initial SC miss and source absent from dev':frame[frame.initially_SC_missed & ~frame.source_seen_in_dev]}
    cond={}
    for key,subset in groups.items():
        result=paired_stats(subset)
        if result:cond[key]=result
    for condition,g in frame.groupby('condition'):cond[str(condition)]=paired_stats(g)
    summary=dict(scope=name,conditions=cond,recordings=frame.session.nunique(),utterances=required,
        stage_seconds=cost,source_seconds=frame.waveform_seconds.sum(),peak_torch_bytes=peak,RTF=cost/frame.waveform_seconds.sum(),
        receipts=receipts,ledger_sha256=digest(dest/'utterances.jsonl'),raw_sha256=digest(RAW),initial_activity_sha256=digest(ACTIVITY),
        training_updates=1000,analysis_sha256=digest(__file__),full_paper_reproduction=False)
    if name=='first':
        early=[]
        for nr,folder in [(8,'spatialnet_eight_updates_libricss'),(100,'spatialnet_first_periodic_libricss')]:
            values=read_jsonl(M/folder/'paired_utterances.jsonl')
            group=frame.set_index('native_utterance_id').copy()
            for r in values:
                key=r['utterance_id']
                assert group.at[key,'raw_errors']==r['raw_errors'] and group.at[key,'asr_reference']==r['reference']
                group.at[key,'word_errors']=r['word_errors']
            group['recovery_success']=group.raw_errors.gt(0)&group.word_errors.eq(0)
            group['previously_exact_damaged']=group.raw_errors.eq(0)&group.word_errors.gt(0)
            early.append(dict(update=nr,**paired_stats(group)))
        allpoints=early+[dict(update=1000,**cond['all'])]
        summary['matched_learning']=allpoints
        fig,ax=plt.subplots(figsize=(5.4,2.6),layout='constrained')
        for i,row in enumerate(allpoints):
            gain=100*(row['separated_WER']-row['raw_WER'])
            lo,hi=(100*x for x in row['delta_CI95'])
            ax.errorbar([i],[gain],yerr=[[max(0,gain-lo)],[max(0,hi-gain)]],color='#386f82',marker='o',capsize=3,lw=1.35)
        ax.axhline(0,color='#4a5054',ls='--',lw=1)
        ax.set_xticks(range(3),['8','100','1,000'])
        ax.set_xlabel('SpatialNet-Small optimizer updates');ax.set_ylabel('WER change vs. raw (pp)');ax.grid(axis='y',alpha=.18)
        save(fig,'spatialnet_partial_learning','Original BLSTM/Kaldi word error on the first supplied utterance in each of 54 LibriCSS test recordings, 1,128 words in total. Points pair the same recordings and raw channel with reference-selected two-stream outputs at three intermediate optimizer updates. Intervals resample nine parent sessions. Update number is categorical. Training and original-paper performance remain incomplete.',pd.DataFrame(allpoints))
    done.write_text(json.dumps(summary,indent=2)+'\n')
    print(name,cond['all'],flush=True)


def main():
    folder=ROOT/'groups/first_utterances'
    if (folder/'completion.json').exists():analyze('first',[folder])
    if (ROOT/'inference_complete.json').exists():analyze('all',sorted(p.parent for p in (ROOT/'groups').glob('*/completion.json')))


if __name__=='__main__':main()
