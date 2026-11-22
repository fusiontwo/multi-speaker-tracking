"""Trace the dependencies of previously reported observations and replay past separator windows."""
import argparse
import importlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from baselines.mca_dcf_ds.author_mvdr import beamform
from baselines.mca_dcf_ds.upstream import MCSeparator
from evaluation.io import digest, load_audio, read_jsonl
from experiments import notsofar_adapted_separation as previous
from experiments import notsofar_recovery_reaudit as oracle
from scripts.serial_experiments import save

OUT=Path('results/metrics/baseline_qualification/mca_lineage')
def read(path):return json.loads(Path(path).read_text())


def verify_oracle():
    audit=read(oracle.ROOT/'summary.json')
    roster=read(oracle.SRC/'completion.json')['receipts']
    counts={}
    for name,sha in roster.items():
        root=oracle.SRC/name
        if digest(root/'complete.json')!=sha:raise ValueError('Changed device')
        receipt=read(root/'complete.json')
        if digest(root/'profiles.json')!=receipt['files']['profiles.json'] or digest(root/'metrics.json')!=receipt['files']['metrics.json']:
            raise ValueError(name)
        activity=read(root/'profiles.json')
        counts[name]={k:len(activity[k]) for k in oracle.STAGES}
    if len(counts)!=audit['array_recordings'] or digest(oracle.PREVIOUS/'per_utterance.csv.gz')!=audit['old_source_sha256']:
        raise ValueError('Changed oracle source matrix')
    for p,sha in audit['tables_sha256'].items():
        if digest(oracle.ROOT/p)!=sha:raise ValueError(p)
    save(OUT/'oracle.json',dict(recordings=len(counts),meetings=audit['recordings'],reference_turns=audit['turns'],actions=oracle.STAGES,
        oracle=audit['oracle'],best_fixed=audit['best_fixed'],damage=next(r['damage'] for r in audit['actions'] if r['action']=='rock_nsd'),
        stage_provenance='SC and its NSD refinement produce speaker activity from the original microphone; the recovery matrix is computed from these tracks. No Conformer, WTA, MVDR, separated audio or separated-stream ASR is an input.',
        prior_summary=digest(oracle.ROOT/'summary.json'),roster=digest(oracle.SRC/'completion.json'),matrix=audit['old_source_sha256'],devices=counts))


def replay():
    cfg=read(previous.CFG)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.24)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    ck=previous.PILOT/'separator.pt';model=MCSeparator(channels=7,speakers=3)
    model.load_state_dict(torch.load(ck,weights_only=True,map_location='cpu')['model'],strict=True);model.cuda().eval()
    native=importlib.import_module('css_conformer_noise_jointrain_800_sc.css_with_conformer.executor.feature')
    stft=native.STFT(1024,256,window='hann',normalize=True).cuda()
    sessions={s['session']:s for s in read_jsonl(previous.MANIFEST) if s['dataset']=='notsofar'}
    past=[];details=[]
    for receipt in sorted(previous.OUT.glob('*/*/*/complete.json')):
        row=read(receipt);here=receipt.parent;sid=row['session'];dev=row['device'];split=sessions[sid]['split']
        p=previous.KD/split/sid/dev/'adapted'
        rec=next(r for r in sessions[sid]['recordings'] if r['recording']==dev)
        if (row['inputs']['separator']!=digest(ck) or row['inputs']['MVDR']!=digest(previous.MVDR) or digest(p/'posterior.npz')!=read(p/'complete.json')['files']['posterior.npz']
                or row['ordered_audio_sha256']!=[digest(f) for f in rec['audio_paths']]):raise ValueError('Stale replay inputs')
        with np.load(p/'posterior.npz') as file:prob=file['probabilities'].copy()
        audio,sr=load_audio(rec);traces=[]
        def inspect(x,s,n):
            y,proof=beamform(x,s,n);m=n.sum(0)
            traces.append(dict(session=sid,device=dev,window=len(traces),cells=m.size,noise_wins=int((m>=s.max(0)).sum()),
                all_stft_equal=bool(np.all(y==y[:1])),equal_pair_count=sum(np.array_equal(y[i],y[j]) for i in range(len(y)) for j in range(i))))
            return y,proof
        with patch.object(previous,'beamform',inspect):waves,windows,_=previous.separate(audio,prob,model,stft,cfg)
        if windows!=read_jsonl(here/'windows.jsonl'):raise ValueError('Different speaker selection')
        delta=[]
        for i,w in enumerate(waves):
            archived=here/f'speaker_slot_{i}.wav'
            if archived.exists():
                old,rate=sf.read(archived,dtype='float32');delta.append(float(np.max(np.abs(old-w))))
                if rate!=sr or delta[-1]>1e-7:raise ValueError('Waveform replay diverged')
        past.append(dict(split=split,session=sid,device=dev,windows=len(windows),streams=len(waves),identical_local_stft_windows=sum(r['all_stft_equal'] for r in traces),
            any_identical_pair_windows=sum(r['equal_pair_count']>0 for r in traces),noise_fraction=sum(r['noise_wins'] for r in traces)/sum(r['cells'] for r in traces),
            distinct_whole_recording_pcm=len({w.tobytes() for w in waves}),max_readback_delta=max(delta,default=None),receipt=digest(receipt)))
        details+=traces
    pd.DataFrame(details).to_csv(OUT/'historic_windows.csv',index=False)
    save(OUT/'separated_audio.json',dict(cases=past,weights_sha256=digest(ck),historic_window_sha256=digest(OUT/'historic_windows.csv'),
        scope='Different three-stream MC checkpoint used for the historical separated-word damage example. All completed device cases replayed with their own adapted NSD posteriors. Metrics remain historical outcomes; any repeated local STFT is disclosed.'))


def observations():
    cards=read('results/observations/local_observations.json')
    failed=Path('results/metrics/baseline_qualification/mca_four/MTG_32000/classification.json')
    cause=read(failed)
    if cause['qualified_separation'] or cause['causal_trace']!=digest(failed.parent/'mask_diagnosis.json'):
        raise ValueError('Invalid failed-branch receipt')
    oracle_trace=read(OUT/'oracle.json')
    historical=read(OUT/'separated_audio.json')
    streams=sum(r['windows'] for r in historical['cases'])
    identical=sum(r['any_identical_pair_windows'] for r in historical['cases'])
    derivations=[
        'A uses the separate Beyond DER local diarization checkpoints and session identity matching.',
        'B reads original array features and the official PhaseCoder embedding. The four-output MC model is absent.',
        'C consumes speaker activity from SC and NSD across devices. LibriCSS estimated alignment uses its own clustering and activity input.',
        'D consumes GCC/TDOA and estimated speaker activity channel actions. Its cost and clock refer to that pipeline.',
        f'E includes the activity-based oracle and separate three-slot MC/Whisper examples. The original three-slot weights and all {streams} windows were replayed on four device inputs. {identical} windows had any identical pair of local STFTs. Weak lexical recovery remains a property of those examples.'
    ]
    rows=[]
    for card,reason in zip(cards,derivations,strict=True):
        for file,signature in card['support_sha256'].items():
            if digest(file)!=signature:raise ValueError(f'Changed observation source {file}')
        rows.append(dict(experiment='ABCDE'[card['number']-1],question=card['research_question'],source_files=card['support_sha256'],
            consumes_failed_four_stream=False,provenance=reason))
    save(OUT/'observations.json',dict(cards=rows,oracle_recordings=oracle_trace['recordings'],
        scope='Five published local observations. Historical raw results are retained. Replaced meeting recognition is scored separately in mca_spatial_repair.',
        source=digest('results/observations/local_observations.json'),oracle_receipt=digest(OUT/'oracle.json'),
        three_slot_replay=digest(OUT/'separated_audio.json'),failure_receipt=digest(failed)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['oracle','separated','observations']);a=parser.parse_args();OUT.mkdir(exist_ok=True,parents=True)
    if a.stage=='oracle':verify_oracle()
    elif a.stage=='separated':replay()
    else:observations()
