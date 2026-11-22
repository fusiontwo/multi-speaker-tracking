"""Compare every speaker pair before/after WTA, SCM, beamforming, synthesis, and WAV storage."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from baselines.mca_dcf_ds import infer_four_stream
from baselines.mca_dcf_ds.author_mvdr import beamform, original_functions
from evaluation.io import digest, read_jsonl
from experiments import notsofar_adapted_separation as pipeline
from scripts.serial_experiments import save

ROOT=Path('results/metrics/baseline_qualification/mca_four')


def pair_distances(arrays):
    return [float(np.max(np.abs(arrays[a]-arrays[b]))) for a,b in combinations(range(4),2)]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model-dir',type=Path,default=ROOT)
    parser.add_argument('--output',type=Path,help='New evidence directory for an independent replay')
    args=parser.parse_args()
    model_dir=args.model_dir
    source=model_dir/'MTG_32000'
    destination=args.output or source
    if (destination/'mask_diagnosis.json').exists():
        receipt=json.loads((destination/'mask_diagnosis.json').read_text())
        for name,sha in receipt['files'].items():
            if digest(destination/(name+'.csv'))!=sha:raise ValueError('Changed trace table')
        if receipt['weights']!=json.loads((model_dir/'summary.json').read_text())['checkpoint_sha256']:
            raise ValueError('Different model from archived diagnosis')
        print('Verified completed stage trace',destination)
        return
    destination.mkdir(exist_ok=True,parents=True)
    signed=json.loads((source/'complete.json').read_text())
    rows=[];stages=[];numeric=original_functions()
    def compare(name,values):
        distances=pair_distances(values)
        stages.append(dict(window=len(rows),stage=name,identical_pairs=sum(v==0 for v in distances),
            **{f'max_abs_{i}_{j}':v for (i,j),v in zip(combinations(range(4),2),distances,strict=True)}))
    def trace(x,speech,noise):
        groups=np.concatenate((speech,noise.sum(axis=0,keepdims=True)))
        top=groups.max(axis=0)
        wta=numeric['make_wta'](speech,noise)
        cov=np.stack([numeric['get_mask_scm'](x,m) for m in wta])
        w=np.stack([numeric['calc_bfcoeffs'](cov[-1]+cov[:4][np.arange(4)!=i].sum(axis=0),cov[i]) for i in range(4)])
        reproduced=np.stack([numeric['get_bf'](x,one) for one in w])
        y,receipt=beamform(x,speech,noise)
        if not np.array_equal(y,reproduced):
            raise ValueError('Inspection did not reproduce native MVDR')
        for name,values in [('conformer_speech_masks',speech),('wta_speech_masks',wta[:4]),('speaker_scm',cov[:4]),('mvdr_weight',w),('separated_stft',y)]:
            compare(name,values)
        row=dict(window=len(rows),cells=int(top.size),noise_wins=int((groups[-1]==top).sum()),
                 identical_beamformed_stfts=bool(np.all(y==y[:1])), floor=1e-10,
                 max_speech_mask=float(speech.max()),min_noise_mask=float(groups[-1].min()))
        for k in range(len(speech)):
            row[f'speech_{k}_wins']=int((speech[k]==top).sum())
            row[f'speech_{k}_mean']=float(speech[k].mean())
        rows.append(row)
        return y,receipt
    kept=[]
    from baselines.mca_dcf_ds import continuous_mc
    joint=model_dir!=ROOT
    trace_module=continuous_mc if joint else pipeline
    recorder_module=continuous_mc if joint else infer_four_stream
    native_separate=trace_module.separate
    def record_audio(*args,**kw):
        y,w,err=native_separate(*args,**kw)
        kept.append(y)
        return y,w,err
    torch.cuda.set_per_process_memory_fraction(.25)
    with tempfile.TemporaryDirectory(dir=ROOT) as directory, patch.object(trace_module,'beamform',trace),patch.object(recorder_module,'separate',record_audio):
        out=Path(directory)
        infer_four_stream.main(['--diagnostic','--model-dir',str(model_dir),'--session','MTG_32000','--recording','mc_plaza_0','--output',str(out)])
        rerun=json.loads((out/'complete.json').read_text())
        pcm_differences=[]
        for current,previous in zip(rerun['streams'],signed['streams'],strict=True):
            if digest(previous['file'])!=previous['sha256']:raise ValueError('Archived waveform changed')
            a,rate=sf.read(current['file'],dtype='float32')
            b,old_rate=sf.read(previous['file'],dtype='float32')
            if rate!=old_rate or a.shape!=b.shape:raise ValueError('Different sample clock')
            pcm_differences.append(float(np.max(np.abs(a-b))))
        metadata_match=rerun['segments_sha256']==signed['segments_sha256']
        print('Archive native PCM max differences and NSD identity match:',pcm_differences,metadata_match,flush=True)
        if max(pcm_differences)>0 or not metadata_match:raise ValueError('Native PCM or activity differs')
        assignments=read_jsonl(out/'windows.jsonl')
        if len(rows)!=len(assignments) or any(sorted(r['slots'])!=list(range(4)) for r in assignments):
            raise ValueError('Missing or duplicate speaker slot in a native window')
        for r,slots in zip(rows,assignments,strict=True):
            r['global_speaker_slots']=','.join(map(str,slots['slots']))
        compare('stitched_waveform',kept[0])
        disk=[sf.read(s['file'],dtype='float32')[0] for s in rerun['streams']]
        if any(not np.array_equal(a,b) for a,b in zip(kept[0],disk,strict=True)):raise ValueError('Writer changed floats')
        compare('wav_readback',disk)
    files={}
    for name,records in [('mask_windows',rows),('pairwise_stages',stages)]:
        path=destination/(name+'.csv')
        with path.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
        files[name]=digest(path)
    save(destination/'mask_diagnosis.json',dict(windows=len(rows),time_frequency_cells=sum(r['cells'] for r in rows),
        noise_winner_cells=sum(r['noise_wins'] for r in rows),speech_winner_cells=[sum(r[f'speech_{k}_wins'] for r in rows) for k in range(4)],
        windows_all_pairs_equal={k:sum(r['identical_pairs']==6 for r in stages if r['stage']==k) for k in sorted({r['stage'] for r in stages})},
        distinct_slot_assignments=len(set(r['global_speaker_slots'] for r in rows)),speaker_ids=[x['speaker'] for x in signed['streams']],
        output_audio_verified=True,archive_pcm_differences=pcm_differences,files=files,program=digest(__file__),weights=json.loads((model_dir/'summary.json').read_text())['checkpoint_sha256'],
        scope='Exact native recording and selected model. Six pairwise differences per stage per window. All slots checked against diarizer identities. Winner counts include ties.'))


if __name__=='__main__':
    main()
