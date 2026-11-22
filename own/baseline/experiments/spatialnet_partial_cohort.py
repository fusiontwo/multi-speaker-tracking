"""Run an intermediate SpatialNet checkpoint on every original LibriCSS test utterance."""
import fcntl
import hashlib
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
from baselines.spatialnet.train_streaming import json_save
from evaluation import libricss_original_asr as native
from evaluation.io import digest, read_jsonl, write_jsonl

M = Path('results/metrics')
OUT = M/'spatialnet_thousand_updates_libricss'
CONFIG = Path('configs/spatialnet_thousand_updates.json')
ASSETS = Path('/dev/shm/multispeaker_libricss_asr/AM')


def infer_group(model, rows, folder, grid, prefix):
    """Cache exactly one physical recording's output streams through native ASR."""
    separated = {}
    inputs = []
    timings = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for row in rows:
        key = row['utterance_id']
        begin = time.perf_counter()
        if digest(row['path']) != row['audio_sha256']:
            raise ValueError('Source waveform changed')
        wave, rate = sf.read(row['path'], dtype='float32', always_2d=True)
        if wave.shape != (row['frames'], 7) or rate != 16000:
            raise ValueError('Incomplete native seven-channel utterance')
        with torch.inference_mode():
            values, chunks = stitch(torch.from_numpy(wave.T).cuda(), model, sample_rate=rate)
        values = values.cpu().numpy()
        if values.shape != (2, len(wave)) or not np.isfinite(values).all():
            raise ValueError('Invalid separated waveform pair')
        for i, channel in enumerate(values):
            name = f'{key}_{i}'
            inputs.append(dict(decode_id=name))
            separated[name] = channel
        timings.append(dict(utterance_id=key, input_sha256=row['audio_sha256'], samples=len(wave),
                            output_sha256=[hashlib.sha256(x.astype('<f4',copy=False).tobytes()).hexdigest() for x in values],
                            seconds=time.perf_counter()-begin, chunks=chunks))
    peak = torch.cuda.max_memory_allocated()
    with tempfile.TemporaryDirectory(dir=folder) as temporary:
        temp = Path(temporary)/'asr'
        with patch.object(native, 'GRID', [(grid['lmwt'],grid['word_insertion_penalty'])]):
            hypotheses, receipt = native.decode(inputs, ASSETS, temp, device='cpu',
                provider=lambda item:separated[item['decode_id']])
        receipt['runtime_scope']='Original feature, AM and Kaldi decoding at the single frozen development setting, including serialization and asset verification.'
        scored=native.score_grid(rows,hypotheses,2)[0]['utterances']
        paired = [dict(**r,manifest_utterance_id=q['manifest_utterance_id'],session=q['session'],
                       streams=[hypotheses[0]['hypotheses'][r['utterance_id']+'_'+str(i)] for i in range(2)])
                  for r,q in zip(scored,rows)]
        for name in ('decode.log','rescore.log','batches.jsonl','hypotheses.jsonl'):
            (temp/name).replace(folder/name)
        inter = {n:dict(sha256=digest(temp/n),bytes=(temp/n).stat().st_size) for n in ('lat.ark','rescored.ark','G.projected.fst')}
    write_jsonl(folder/'scored.jsonl',paired)
    write_jsonl(folder/'separation.jsonl',timings)
    json_save(folder/'completion.json',dict(prefix=prefix, utterances=len(rows),source_seconds=sum(q['frames'] for q in rows)/16000,
        seconds=time.perf_counter()-started,peak_gpu_torch_bytes=peak,asr=receipt,intermediates=inter,
        scored_sha256=digest(folder/'scored.jsonl'),separation_sha256=digest(folder/'separation.jsonl')))


def main():
    OUT.mkdir(exist_ok=True)
    guard=(OUT/'run.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=json.loads(CONFIG.read_text())
    weights=OUT/'model.pt'
    state=torch.load(weights,map_location='cpu',weights_only=True)
    if state['updates']!=cfg['update'] or state['training_protocol_sha256']!=digest(M/'spatialnet_full_source_local/protocol.json'):
        raise ValueError('Unexpected training checkpoint')
    manifest=M/'libricss_original_asr_test/inputs.jsonl'
    raw=M/'libricss_original_asr_test/predictions.jsonl'
    dev=M/'libricss_original_asr_dev/summary.json'
    best=json.loads(dev.read_text())['corrected_dev_min']
    grid={k:best[k] for k in ('lmwt','word_insertion_penalty')}
    protocol=dict(config=digest(CONFIG),runner=digest(__file__),weights=digest(weights),
        optimizer=digest(OUT/'optimizer_state.pt'),training=state['training_protocol_sha256'],
        native_decoder=digest(native.__file__),stitching=digest('baselines/spatialnet/continuous.py'),inputs=digest(manifest),
        raw_predictions=digest(raw),raw_development=digest(dev),grid=grid)
    lock=OUT/'protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=protocol:raise ValueError('Changed experiment protocol')
    if not lock.exists():json_save(lock,protocol)
    rows=read_jsonl(manifest)
    if len(rows)!=4479 or len({r['session'] for r in rows})!=54 or len({r['utterance_id'] for r in rows})!=4479:
        raise ValueError('Unexpected population')
    model=SpatialSystem(state['config']);model.load_state_dict(state['state_dict'],strict=True)
    torch.manual_seed(2026);torch.set_num_threads(2);model.cuda().eval()
    batches=[('first_utterances',[r for r in rows if r['utterance_id'].endswith('_utterance_0')])]
    for session in sorted({r['session'] for r in rows}):
        batches.append((session,[r for r in rows if r['session']==session and not r['utterance_id'].endswith('_utterance_0')]))
    if len(batches[0][1])!=54 or sum(len(b) for _,b in batches)!=4479:raise ValueError('Invalid recording groups')
    completed=0
    for name,batch in batches:
        folder=OUT/'groups'/name;folder.mkdir(exist_ok=True,parents=True)
        if not (folder/'completion.json').exists():infer_group(model,batch,folder,grid,digest(lock))
        v=json.loads((folder/'completion.json').read_text())
        if (v['prefix']!=digest(lock) or v['scored_sha256']!=digest(folder/'scored.jsonl') or
                v['separation_sha256']!=digest(folder/'separation.jsonl') or v['utterances']!=len(batch)):
            raise ValueError('Stored recording scores changed')
        completed+=v['utterances']
        json_save(OUT/'progress.json',dict(utterances=completed,total=4479,latest_group=name))
        print(completed,4479,name,flush=True)
    json_save(OUT/'inference_complete.json',dict(utterances=completed,groups=len(batches),protocol_sha256=digest(lock)))


if __name__=='__main__':main()
