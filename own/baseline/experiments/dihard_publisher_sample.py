"""Run the four local EEND models on the paired DIHARD III LDC evaluation example."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from time import perf_counter

import soundfile as sf
from evaluation.io import digest,write_jsonl

SRC=Path('data_external/dihard_ldc_samples')
OUT=Path('results/metrics/beyond_der_dihard_sample')
SID='DH_EVAL_0002'
MODELS=['baseline','hybrid_alpha1','hybrid_alpha2','eda_baseline']


def acquire():
    import requests
    expected={
        'flac':'db7783542479fb328c9cf7e35c732c4c575da893dcca236a17acaff951a179b3',
        'lab':'e42024ad9b66afaf4af52be5a87e0d84908b919801408ee55b755fc355990f62',
        'rttm':'d303b235b8c10da7d8c55e298aeb2c82ada77f44c16ebef98e98cc2596e4bb3f'}
    src=SRC/'evaluation';src.mkdir(parents=True,exist_ok=True)
    for ext,h in expected.items():
        path=src/('LDC2022S14.'+ext)
        if not path.is_file():
            r=requests.get('https://catalog.ldc.upenn.edu/desc/addenda/'+path.name,timeout=60);r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest()!=h:raise ValueError('Different LDC sample')
            path.write_bytes(r.content)
        if digest(path)!=h:raise ValueError('Changed original')
    return src


def infer():
    import torch
    from baselines.beyond_der.run import load_checkpoint
    from baselines.beyond_der.data import features
    from baselines.beyond_der.model import decode_segments
    src=acquire();OUT.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(2026);torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    wave,rate=sf.read(src/'LDC2022S14.flac',dtype='float32',always_2d=True)
    if rate!=16000 or wave.shape[1]!=1:raise ValueError('Unexpected LDC audio')
    predictions={}
    for profile in MODELS:
        ck=Path('checkpoints')/('beyond_der_local_'+profile)/'averaged.pt'
        model,frontend,state=load_checkpoint(ck,'cpu')
        if len(state['averaging'])!=10:raise ValueError('Expected development-ranked weights')
        tick=perf_counter();f=features(wave,rate,frontend)
        generator=torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(('2026|dihard|'+SID).encode()).digest()[:8],'little'))
        with torch.inference_mode():
            pred=model(f[None],generator=generator)
            stop,segments=decode_segments(pred,len(wave)/rate,frontend.frame_shift/1000,.5,.5)
        predictions[profile]=dict(segments=segments,first_stop=stop,frontend_and_model_s=perf_counter()-tick,
                                  weights_sha256=digest(ck),existence_logits=pred['existence_logits'][0].tolist())
    (OUT/'predictions.json').write_text(json.dumps(dict(samples=len(wave),sample_rate=rate,original=digest(src/'LDC2022S14.flac'),
          models=predictions,source_code_sha256=digest(__file__),seed=2026),indent=2)+'\n')


def score():
    from evaluation.intervals import merge
    from evaluation.metrics import diarization
    from evaluation.records import attach_prediction
    from experiments.voxconverse_analysis import read_rttm
    from experiments.beyond_der_ami_analysis import nist_score
    pred=json.loads((OUT/'predictions.json').read_text());src=acquire();ref=src/'LDC2022S14.rttm'
    if pred['source_code_sha256']!=digest(__file__) or pred['original']!=digest(src/'LDC2022S14.flac'):
        raise ValueError('Inference provenance mismatch')
    if {s.split()[1] for s in ref.read_text().splitlines()}!={SID}:raise ValueError('Unmatched RTTM ID')
    truth=read_rttm(ref.read_bytes())
    for i,t in enumerate(truth):
        t.update(utterance_id=f'{SID}:{i}',duration=t['end']-t['start'],annotation_kind='LDC reference speaker turn')
    union=merge([[round(t['start'],3),round(t['end'],3)] for t in truth])
    labels=[[float(v) for v in s.split()[:2]] for s in (src/'LDC2022S14.lab').read_text().splitlines()]
    if union!=merge(labels):raise ValueError('LDC speech annotation and RTTM activity differ')
    seconds=pred['samples']/pred['sample_rate']
    if max(t['end'] for t in truth)>seconds:raise ValueError('RTTM exceeds publisher signal')
    scored=[[0.,seconds]]
    ses=dict(dataset='DIHARD-III-LDC-evaluation-example',session=SID,split='evaluation_catalog_sample',leakage_group=SID,
             utterances=truth,uem=scored)
    data=[];rows=[]
    with tempfile.TemporaryDirectory() as work:
        tmp=Path(work);u=tmp/'sample.uem';u.write_text(f'{SID} 1 0 {seconds:.9f}\n')
        for name,v in pred['models'].items():
            m=diarization(truth,v['segments'],scored)
            independent=nist_score(SID,v,ref,u,tmp)
            diff=max(abs(m[k]-value) for k,value in independent.items())
            if diff>.005001:raise ValueError('Independent scorer disagreement')
            data.extend(attach_prediction(ses,'publisher_mono',name,v['segments'],m))
            rows.append(dict(profile=name,**{k:z for k,z in m.items() if k not in ('mapping','scored_uem')},
                             count=v['first_stop'],nist_max_abs_seconds=diff))
    ledger=OUT/'turns.jsonl';write_jsonl(ledger,data)
    (OUT/'summary.json').write_text(json.dumps(dict(session=SID,seconds=seconds,reference_turns=len(truth),profiles=rows,
          prediction_sha256=digest(OUT/'predictions.json'),ledger_sha256=digest(ledger),reference_sha256=digest(ref),
          scope='Single matched LDC2022S14 catalog example. Full waveform UEM supplied locally, zero collar and all overlaps. The separate original challenge scoring-region file is unavailable. Third-development catalog links point to Second DIHARD files with a mismatched label/RTTM union and were excluded. No full-corpus or population inference.'),indent=2)+'\n')
    print([(v['profile'],v['DER'],v['count']) for v in rows])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['infer','score']);args=parser.parse_args()
    infer() if args.action=='infer' else score()
