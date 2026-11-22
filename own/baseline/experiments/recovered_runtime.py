"""Report native processing time by host regime on a complete registered corpus."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluation.io import digest
from experiments.figures import plt,save

METRICS=Path('results/metrics')
INCIDENT=Path('results/logs/host_incident_20261122')
LABELS={'before_restart':'Before restart','quota_transition':'CPU quota transition','guarded':'Guarded serial execution'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('corpus',choices=['libricss','notsofar']);args=ap.parse_args()
    lib=args.corpus=='libricss'
    key='spatialnet_thousand_updates_libricss' if lib else 'notsofar_timed_asr/test'
    root=METRICS/key
    done=json.loads((root/'inference_complete.json').read_text())
    original=json.loads((INCIDENT/'group_integrity.json').read_text())[key]
    before={r['group']:r for r in original['groups']}
    transition=set(json.loads((INCIDENT/'cpu_quota_change.json').read_text())['existing_unfinished_group_names']) if lib else set()
    records=[]
    for p in sorted(root.glob('groups/*/completion.json' if lib else '*/complete.json')):
        r=json.loads(p.read_text());name=p.parent.name;h=digest(p)
        if name in before and before[name]['receipt_sha256']!=h:raise ValueError('Pre-restart native receipt changed')
        regime='before_restart' if name in before else 'quota_transition' if name in transition else 'guarded'
        records.append(dict(group=name,regime=regime,input_s=r['source_seconds'],stage_s=r['seconds'],
            stage_RTF=r['seconds']/r['source_seconds'],utterances=r['utterances'] if lib else None,
            timed_words=None if lib else r['words'],peak_cuda_bytes=r.get('peak_gpu_torch_bytes'),
            timing_unit='batch of 54 recording-first turns' if name=='first_utterances' else 'one recording group',
            receipt_sha256=h))
    if lib and (len(records)!=55 or sum(r['utterances'] for r in records)!=4479):raise ValueError('Incomplete LibriCSS')
    if not lib and len(records)!=129:raise ValueError('Incomplete NOTSOFAR')
    out=METRICS/('recovered_runtime_'+args.corpus);out.mkdir(exist_ok=True)
    frame=pd.DataFrame(records);frame.to_csv(out/'groups.csv',index=False)
    conditions=[]
    fig,ax=plt.subplots(figsize=(5.7,2.95),layout='constrained')
    for key,color,shape in zip(LABELS,['#737680','#BB652C','#027B83'],['o','s','^']):
        group=frame[frame.regime.eq(key)]
        if group.empty:continue
        conditions.append(dict(regime=key,groups=len(group),input_s=float(group.input_s.sum()),stage_s=float(group.stage_s.sum()),
            pooled_RTF=float(group.stage_s.sum()/group.input_s.sum()),median_group_latency_s=float(group.stage_s.median()),
            p95_group_latency_s=float(group.stage_s.quantile(.95)),peak_cuda_bytes=int(group.peak_cuda_bytes.max()) if lib else None))
        ax.scatter(group.input_s/60,group.stage_RTF,s=20,marker=shape,color=color,label=LABELS[key])
    ax.set_xlabel('Audio duration in processing group (min)');ax.set_ylabel('Native processing RTF');ax.grid(axis='y',color='.9')
    ax.legend(frameon=False,fontsize=7)
    name='libricss_spatialnet_runtime_regimes' if lib else 'notsofar_kaldi_runtime_regimes'
    scope=('Fixed 1,000-update SpatialNet, two-stream CPU ASR and completed native clocked groups. '
           if lib else 'Continuous mono recognizer, Kaldi alignment and completed native meeting groups. ')
    save(fig,name,scope+'RTF divides processing-group wall time by source duration. Points from before and after the kernel panic experienced different host concurrency and different recording content. The transition group spans the CPU quota change. These are measured operational distributions. They cannot identify the causal effect of the resource limit. Acquisition and downstream research scoring are excluded.',frame)
    (out/'summary.json').write_text(json.dumps(dict(corpus=args.corpus,groups=len(frame),conditions=conditions,source=digest(root/'inference_complete.json'),
        original_groups=digest(INCIDENT/'group_integrity.json'),quota_change=digest(INCIDENT/'cpu_quota_change.json'),
        groups_sha256=digest(out/'groups.csv'),code=digest(__file__)),indent=2)+'\n')


if __name__=='__main__':main()
