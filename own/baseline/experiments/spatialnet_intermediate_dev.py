"""Evaluate saved intermediate SpatialNet weights on every official development utterance."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from baselines.spatialnet.continuous import stitch
from baselines.spatialnet.system import SpatialSystem
from evaluation import libricss_original_asr as native
from evaluation.io import digest, read_jsonl
from scripts.serial_experiments import save

M=Path('results/metrics')
OUT=M/'spatialnet_intermediate_dev'
CASES={
    1000:(M/'spatialnet_thousand_updates_libricss/optimizer_state.pt',M/'spatialnet_full_source_local/protocol.json'),
    2100:(M/'spatialnet_full_source_recovery/milestone_2100.pt',M/'spatialnet_full_source_recovery/protocol.json'),
}
ASSETS=Path('/dev/shm/multispeaker_libricss_asr/AM')
INITIAL_RUNNER = Path('results/logs/source_snapshots/20261122T090703.410411Z/experiments/spatialnet_intermediate_dev.py')
INITIAL_HASH = 'd7e9fb1a4885593e62165f23e9c197bd704fbf89cfea82522fd05b4bc224da4b'


def evaluate(model, rows, grid, path, start):
    # Match the uninterrupted reference run. Its decoder selected four threads
    # after group zero; skipping a saved group on resume does not call the decoder.
    threads = 3 if start == 0 else 4
    torch.set_num_threads(threads)
    waveforms={}; inputs=[]; audio=[]
    for row in rows:
        if digest(row['path'])!=row['audio_sha256']:
            raise ValueError('Changed native development utterance')
        wave, rate=sf.read(row['path'],dtype='float32',always_2d=True)
        if wave.shape!=(row['frames'],7) or rate!=16000:
            raise ValueError('Unexpected native microphone array')
        start=time.perf_counter()
        with torch.inference_mode():
            streams,chunks=stitch(torch.from_numpy(wave.T),model,sample_rate=rate)
        seconds=time.perf_counter()-start
        values=streams.numpy()
        if values.shape!=(2,len(wave)) or not np.isfinite(values).all():
            raise ValueError('Invalid native separation output')
        for i,v in enumerate(values):
            name=row['utterance_id']+f'_{i}'
            inputs.append(dict(decode_id=name))
            waveforms[name]=v
        audio.append(dict(utterance_id=row['utterance_id'],input_sha256=row['audio_sha256'],seconds=seconds,
                          chunks=chunks,outputs=[sha256(x.astype('<f4',copy=False).tobytes()).hexdigest() for x in values]))
    with tempfile.TemporaryDirectory(dir='/dev/shm') as temp, patch.object(native,'GRID',[(grid['lmwt'],grid['word_insertion_penalty'])]):
        hyps,profile=native.decode(inputs,ASSETS,Path(temp)/'asr',device='cpu',provider=lambda item:waveforms[item['decode_id']])
        profile['runtime_scope']='Original BLSTM and lattice decoder for both streams at the one fixed raw-development LM setting.'
        scored=native.score_grid(rows,hyps,2)[0]
        save(path,dict(audio=audio,asr=profile,utterances=scored['utterances'],
                       separator_cpu_threads=threads, runner_sha256=digest(__file__)))


def register_run(path, signature):
    if not path.exists():
        save(path,signature)
        return
    existing=json.loads(path.read_text())
    if existing == signature:
        return
    # Keep original receipts byte-identical. Only the archived worker whose
    # thread behavior was replayed can be resumed across this change.
    if existing != dict(signature,code_sha256=INITIAL_HASH) or digest(INITIAL_RUNNER) != INITIAL_HASH:
        raise ValueError('Changed validation protocol')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('update',type=int,choices=tuple(CASES))
    update=parser.parse_args().update
    ck,protocol=CASES[update];out=OUT/str(update);out.mkdir(parents=True,exist_ok=True)
    source=M/'libricss_original_asr_dev'
    original=json.loads((source/'summary.json').read_text())
    reference=next(r for r in read_jsonl(source/'scores.jsonl') if all(r[k]==original['corrected_dev_min'][k] for k in ('lmwt','word_insertion_penalty')))
    raw={r['utterance_id']:r for r in reference['utterances']}
    grid={k:reference[k] for k in ('lmwt','word_insertion_penalty')}
    rows=native.original_inputs('dev')
    if len(rows)!=original['utterances'] or {r['utterance_id'] for r in rows}!=set(raw):
        raise ValueError('Incomplete or mismatched original session0 development set')
    state=torch.load(ck,map_location='cpu',weights_only=True)
    if state['updates']!=update or state['protocol_sha256']!=digest(protocol):
        raise ValueError('Different intermediate weights or training run')
    signature=dict(update=update,weights_sha256=digest(ck),protocol_sha256=digest(protocol),code_sha256=digest(__file__),
                   raw_scores_sha256=digest(source/'scores.jsonl'),asr_code_sha256=digest(native.__file__),
                   inputs={r['utterance_id']:r['audio_sha256'] for r in rows},grid=grid,seed=2026)
    registered=out/'protocol.json'
    register_run(registered,signature)
    torch.manual_seed(2026);torch.set_num_threads(3)
    model=SpatialSystem(json.loads(protocol.read_text())['config']).eval()
    model.load_state_dict(state['state_dict'],strict=True)
    del state
    receipts={};paired=[];inference=0.;decoder=0.
    for start in range(0,len(rows),32):
        part=rows[start:start+32];path=out/f'group_{start:04d}.json'
        if not path.exists():evaluate(model,part,grid,path,start)
        batch=json.loads(path.read_text())
        if [x['input_sha256'] for x in batch['audio']]!=[x['audio_sha256'] for x in part]:
            raise ValueError('Batch input hashes differ')
        receipts[path.name]=digest(path)
        inference+=sum(x['seconds'] for x in batch['audio']);decoder+=batch['asr']['end_to_end_seconds']
        for row in batch['utterances']:
            old=raw[row['utterance_id']]
            if old['reference']!=row['reference'] or row['reference_words']!=old['reference_words']:
                raise ValueError('ASR reference changed during evaluation')
            paired.append(dict(**row,raw_errors=old['word_errors']))
        print(update,start+len(part),len(rows),flush=True)
    if len(paired)!=len(raw) or {r['utterance_id'] for r in paired}!=set(raw):
        raise ValueError('Incomplete scored cohort')
    ref=sum(r['reference_words'] for r in paired);errors=sum(r['word_errors'] for r in paired)
    total=sum(r['frames']/16000 for r in rows)
    save(out/'summary.json',dict(update=update,recordings=len({r['session'] for r in rows}),utterances=len(paired),
        reference_words=ref,word_errors=errors,WER=errors/ref,raw_WER=reference['WER'],
        exact_recoveries=sum(r['raw_errors']>0 and r['word_errors']==0 for r in paired),
        exact_damage=sum(r['raw_errors']==0 and r['word_errors']>0 for r in paired),
        separation_s=inference,ASR_s=decoder,source_seconds=total,stage_RTF=(inference+decoder)/total,
        groups=receipts,protocol_sha256=digest(registered),scope='Partial training from original speech, all six native session0 recordings; '
        'seven-channel CPU separation, original BLSTM/Kaldi, fixed raw-development LM setting and evaluation-only reference-best stream. '
        'One independent session; excludes loading the separation model and post-hoc scoring from the stage RTF.'))


if __name__=='__main__':
    main()
