"""Evaluate frozen selective ASR output and a development-only sentence reliability map."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest,read_jsonl,write_jsonl
from experiments.replay_patse_scoring import count

M=Path('results/metrics')
OUT=M/'spatialnet_selective_asr'
RUN=OUT/'measured_run'


def main():
    measured=json.loads((RUN/'measured.json').read_text())
    plan=json.loads((OUT/'development_and_inputs.json').read_text())
    evidence=RUN/'frozen_outputs.jsonl'
    if digest(evidence)!=measured['output_sha256'] or digest(OUT/'development_and_inputs.json')!=measured['plan_sha256']:
        raise ValueError('Changed transcripts or policy')
    conf=dict(line.split() for line in (OUT/'dev_confidence.txt').read_text().splitlines())
    if digest(OUT/'dev_confidence.txt')!=plan['dev_confidence_sha256']:raise ValueError('Changed development scores')
    s=next(d for d in read_jsonl(M/'libricss_original_asr_dev/scores.jsonl') if all(d[k]==v for k,v in plan['grid'].items()))
    dev=pd.DataFrame([dict(margin=float(conf[r['utterance_id']]),exact=r['word_errors']==0) for r in s['utterances']])
    edges=np.quantile(dev.margin,[.25,.5,.75])
    if not np.all(np.diff(edges)>0) or edges[0]!=plan['threshold']:raise ValueError('Nonidentical development-only threshold')
    dev['bin']=np.searchsorted(edges,dev.margin,side='left')
    by_bin=dev.groupby('bin').exact.agg(['sum','size'])
    probs=(by_bin['sum']+1)/(by_bin['size']+2)
    ref={r['utterance_id']:r['reference'] for r in read_jsonl(M/'libricss_original_asr_test/inputs.jsonl')}
    def batch_timings(stage):
        return {r['decode_id']:dict(batch=b['batch'],shared_seconds=b['seconds'],batch_streams=len(b['records']),
                                    stream_frames=r['shape'][0]) for b in read_jsonl(RUN/stage/'batches.jsonl') for r in b['records']}
    raw_batch=batch_timings('raw_asr')
    extra_batch=batch_timings('candidate_asr') if measured['triggered'] else {}
    frozen=read_jsonl(evidence);rows=[];clusters=[]
    for r in frozen:
        truth=ref[r['utterance_id']];choices=r['choices']
        err={k:count(truth,v['text'])['errors'] for k,v in choices.items()}
        actual=r['selected'];raw=err['raw'];result=err[actual]
        if max(choices,key=lambda k:choices[k]['margin'])!=actual:raise ValueError('Decision differs from registered rule')
        j=int(np.searchsorted(edges,choices['raw']['margin'],side='left'))
        nj=int(np.searchsorted(edges,choices[actual]['margin'],side='left'))
        rows.append(dict(utterance_id=r['utterance_id'],parent=r['parent'],initial_mistake=raw>0,triggered=len(choices)>1,
                         raw_margin=choices['raw']['margin'],selected_margin=choices[actual]['margin'],selected=actual,
                         raw_errors=raw,selected_errors=result,attempted_oracle_errors=min(err.values()),reference=truth,
                         raw=r['raw'],output=r['transcript'],reference_words=len(truth),recovered=raw>0 and result==0,
                         damaged=raw==0 and result>0,raw_calibration_bin=j,selected_calibration_bin=nj,path_errors=err,
                         raw_batch_compute=raw_batch[r['utterance_id']],
                         additional_batch_compute={k:extra_batch[r['utterance_id']+'_'+k] for k in choices if k!='raw'},
                         measured_isolated_utterance_runtime_s=None,runtime_scope='ASR acoustic batches share wall time. Cohort end-to-end timing is stored in measured.json.'))
    ledger=OUT/'scored_utterances.jsonl';write_jsonl(ledger,rows)
    t=pd.DataFrame(rows)
    if len(t)!=54 or t.utterance_id.nunique()!=54 or len({r['source'] for r in plan['inputs']})!=54:
        raise ValueError('Invalid independent-utterance cohort')
    rng=np.random.default_rng(2026);totals=t.groupby('parent')[['raw_errors','selected_errors','reference_words']].sum().to_numpy()
    draws=totals[rng.integers(0,len(totals),(2000,len(totals)))].sum(axis=1)
    interval=np.quantile((draws[:,1]-draws[:,0])/draws[:,2],[.025,.975])
    score=[]
    for name,bucket,error in [('Raw','raw_calibration_bin','raw_errors'),('Selected','selected_calibration_bin','selected_errors')]:
        pred=t[bucket].map(probs);exact=t[error].eq(0)
        for j,g in t.groupby(bucket):
            score.append(dict(stage=name,bin=int(j),held_out=len(g),exact=int(g[error].eq(0).sum()),predicted=probs[j],
                              dev_count=int(by_bin['size'][j]),dev_exact=int(by_bin['sum'][j])))
        clusters.append(dict(stage=name,brier=float(np.mean((pred-exact.astype(float))**2)),
                             ECE=float(sum(len(g)*abs(probs[j]-g[error].eq(0).mean()) for j,g in t.groupby(bucket))/len(t))))
    summary=dict(recordings=len(t),parents=t.parent.nunique(),words=int(t.reference_words.sum()),
                 raw_errors=int(t.raw_errors.sum()),errors=int(t.selected_errors.sum()),attempted_oracle_errors=int(t.attempted_oracle_errors.sum()),
                 triggered=int(t.triggered.sum()),changed_stream=int(t.selected.ne('raw').sum()),changed_words=int(sum(r['output']!=r['raw'] for r in rows)),
                 initially_exact=int(t.raw_errors.eq(0).sum()),initially_inexact=int(t.raw_errors.gt(0).sum()),correct_recovery=int(t.recovered.sum()),
                 damaged=int(t.damaged.sum()),paired_delta_WER_CI95=interval.tolist(),calibration=clusters,
                 reliability=score,measured=measured,ledger_sha256=digest(ledger),evaluation_code_sha256=digest(__file__),
                 scope='Oracle utterance boundaries; the selection uses native Kaldi scores only. The oracle error counts only outputs actually decoded. The source IDs of the earlier first-utterance tests and all development source utterance IDs were excluded. Shared speakers remain possible. Exact sentence probability was estimated by four Laplace-smoothed bins on 544 development raw transcripts. Selected streams can shift that distribution.')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('reliability','measured','scope')},indent=2),flush=True)


if __name__=='__main__':main()
