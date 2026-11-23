"""Matched lexical recovery on the previously registered 36 two-speaker crops."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from meeteval.wer.wer.cp import cp_word_error_rate
from scipy.signal import resample_poly

from baselines.spatialnet.infer_milestone import extract
from baselines.spatialnet.system import load_trained
from evaluation.io import digest, load_audio, read_jsonl
from experiments.four_array_validation import ASR, MANIFEST, words
from experiments.spatialnet_paper_streams import WEIGHTS
from scripts.serial_experiments import save

OUT = Path('results/baseline_reanalysis/matched')
ARRAY = Path('results/metrics/independent_audit/arraydps/meetings')
MCA = Path('results/metrics/baseline_qualification/mca_spatial_repair')
GATE = Path('results/metrics/independent_audit/mca_sanity/identity_stitched/transfer/summary.json')


def recognize(asr, streams, truth):
    hypotheses, segments = {}, {}
    for slot, wave in streams.items():
        # All recognizer inputs have the released 8 kHz bandwidth, including channel controls.
        bandlimited = resample_poly(resample_poly(wave, 1, 2), 2, 1)
        decoded, _ = asr.transcribe(bandlimited, language='en', task='transcribe', beam_size=5,
                                    temperature=0., condition_on_previous_text=False,
                                    vad_filter=False, word_timestamps=True)
        segs = [dict(start=s.start, end=s.end, text=s.text, logprob=s.avg_logprob,
                     words=[[w.word,w.start,w.end] for w in s.words]) for s in decoded]
        hypotheses[slot] = ' '.join(w for s in segs for w in words(s['text']))
        segments[slot] = segs
    return dict(hyp=hypotheses, segments=segments, score=asdict(cp_word_error_rate(truth,hypotheses)))


def mca_crop(case, target, workspace):
    archived = MCA/case['session']
    if (archived/'complete.json').exists():
        folder = archived
    else:
        folder = workspace/'separation'
        args = [sys.executable,'-m','baselines.mca_dcf_ds.infer_four_stream','--model-dir',str(MCA),
                '--acceptance',str(GATE),'--session',case['session'],'--recording',case['recording'],
                '--output',str(folder)]
        with (target.parent/(target.stem+'.log')).open('a') as log:
            subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
    seal = json.loads((folder/'complete.json').read_text())
    protocol = json.loads((folder/'protocol.json').read_text())
    assert protocol['session']==case['session'] and protocol['recording']==case['recording']
    assert seal['segments_sha256']==digest(folder/'activity.json')
    assert protocol['model']==json.loads((MCA/'summary.json').read_text())['checkpoint_sha256']
    start = case['start']
    end = start+case['duration']
    activities = [s for s in json.loads((folder/'activity.json').read_text()) if s['end']>start and s['start']<end]
    slots = {s['speaker'] for s in activities}
    crops = {}
    for s in seal['streams']:
        if s['speaker'] in slots:
            assert digest(s['file'])==s['sha256']
            crops[s['speaker']], rate = sf.read(s['file'],start=round(start*16000),stop=round(end*16000),dtype='float32')
            assert rate==16000
    return crops, dict(estimated_activities=activities, model=protocol['model'], source_hashes=protocol['inputs'],
                       peak_separator_bytes=seal['peak_separator_bytes'], full_meeting_seconds=seal['elapsed_s_including_frontend'],
                       sc_seconds=seal['SC_cost_s'], streams=[(s['speaker'],s['sha256']) for s in seal['streams']])


def main(stage):
    OUT.mkdir(parents=True,exist_ok=True)
    plan = json.loads((ARRAY/'protocol.json').read_text())
    sessions = {(s['dataset'],s['session']):s for s in read_jsonl(MANIFEST)}
    assert plan['asr']==digest(ASR/'model.bin') and plan['manifest']==digest(MANIFEST)
    torch.set_num_threads(2)
    model = load_trained(WEIGHTS[10000],'cuda')[0].eval() if stage=='spatial' else None
    asr = WhisperModel(str(ASR),device='cpu',cpu_threads=3,compute_type='int8',local_files_only=True)
    for i,case in enumerate(plan['cases']):
        if stage=='mca' and case['dataset']!='notsofar':
            continue
        out = OUT/f'{i:02}_{stage}.json'
        archive = ARRAY/f'case_{i:02}/score.json'
        pair = json.loads(archive.read_text())
        assert all(pair[k]==v for k,v in case.items())
        key = dict(driver=digest(__file__), registered=digest(ARRAY/'protocol.json'), paired=digest(archive),
                   asr=plan['asr'], stage=stage, model=digest(WEIGHTS[10000]) if model else digest(MCA/'selected.pt'))
        if out.exists():
            assert json.loads(out.read_text())['key']==key
            continue
        s = sessions[case['dataset'],case['session']]
        rec = next(r for r in s['recordings'] if r['recording']==case['recording'])
        t = perf_counter()
        x,sr = load_audio(rec,case['start'],case['start']+case['duration'])
        assert sr==16000 and x.shape[1]==7
        io_s = perf_counter()-t
        actions = {}
        meta = {}
        if stage=='spatial':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = perf_counter()
            y,_ = extract(model,x,sr,'cuda')
            sep_s = perf_counter()-t
            meta['peak_separator_bytes'] = torch.cuda.max_memory_allocated()
            signals = {'raw':{'0':x[:,0]}, 'channel1':{'1':x[:,1]}, 'spatialnet':dict(zip(('0','1'),y))}
            t = perf_counter()
            # A fixed input-only quality statistic for channel 1 relative to channel 0.
            rms = np.sqrt(np.mean(x[:len(x)//160*160,:2].reshape(-1,160,2)**2,axis=1))
            q = np.quantile(rms,[.1,.9],axis=0)
            contrast = np.log((q[1]+1.e-8)/(q[0]+1.e-8))
            meta.update(quality=float(contrast[1]-contrast[0]),quality_seconds=perf_counter()-t)
        else:
            with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='baseline-mca-') as tmp:
                ys,meta = mca_crop(case,out,Path(tmp))
            signals = {'mca':ys}
            sep_s = None
        for action,streams in signals.items():
            t = perf_counter()
            score = recognize(asr,streams,case['ref'])
            score['recognition_seconds'] = perf_counter()-t
            score['additional_separator_seconds'] = sep_s if action in ('mca','spatialnet') else 0.
            actions[action] = score
        if stage=='spatial':
            assert actions['raw']['hyp']==pair['scores']['raw']['hyp'], (case,actions['raw']['hyp'])
        save(out,dict(key=key,case=i,**case,io_seconds=io_s,input_pcm_sha256=sha256(x.tobytes()).hexdigest(),
                      actions=actions,**meta))
        print(i,stage,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['spatial','mca'])
    main(parser.parse_args().stage)
