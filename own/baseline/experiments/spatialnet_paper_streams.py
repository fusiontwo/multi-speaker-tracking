"""Paired, reference-free SpatialNet stream selection on the release utterance task."""
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
import time
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from baselines.spatialnet.infer_milestone import extract, load
from baselines.spatialnet.system import load_trained
from evaluation import libricss_original_asr as native
from evaluation.io import digest, read_jsonl
from experiments.spatialnet_partial_cohort import ASSETS
from scripts.serial_experiments import save

M = Path('results/metrics')
OUT = M/'paper_qualification/spatialnet'
TRAIN = M/'spatialnet_full_source_recovery'
WEIGHTS = {2100: TRAIN/'milestone_2100.pt', 10000: TRAIN/'epoch_001.pt'}
SPLITS = {'dev':544, 'test':4479}
STAGE = 112
GRID = [(15,.5)]


def read(path):
    return json.loads(path.read_text())


def fixed_file(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f'Frozen protocol changed: {path}')
    else:
        save(path, value)


def select_energy(streams):
    """The caller supplies two estimated waveforms only. A tie selects slot zero."""
    if streams.ndim != 2 or streams.shape[0] != 2 or not streams.shape[1] or not np.isfinite(streams).all():
        raise ValueError('Two finite nonempty waveforms required')
    power = np.square(streams, dtype=np.float64).sum(axis=1)
    return int(np.argmax(power)), power.tolist()


def freeze_plan():
    raw = read(M/'libricss_original_asr_dev/summary.json')['corrected_dev_min']
    if [(raw['lmwt'],raw['word_insertion_penalty'])] != GRID:
        raise ValueError('Dev decoder differs')
    files = [*WEIGHTS.values(), TRAIN/'epoch_001.json',TRAIN/'milestone_2100.json',TRAIN/'protocol.json',
             Path(__file__),Path(native.__file__),Path('baselines/spatialnet/infer_milestone.py'),
             Path('baselines/spatialnet/continuous.py'),Path('baselines/spatialnet/system.py'),
             Path('results/manifests/sessions.jsonl'),M/'baseline_qualification/spatialnet/protocol.json',
             M/'libricss_original_asr_dev/summary.json',M/'libricss_original_asr_test/protocol.json',
             *[M/f'libricss_original_asr_{s}/inputs.jsonl' for s in SPLITS]]
    fixed_file(OUT/'plan.json',dict(files={str(f):digest(f) for f in files},grid=list(GRID[0]),
              selector='argmax sum of squared waveform samples in float64 within provided utterance; ties use first slot',
              selector_origin='Existing 2100 qualification rule, held fixed. Development raw LM selection. No test-dependent choice.',
              oracle='Minimum token edit distance to release reference across both streams; ties use first slot.',
              scopes=['all official excerpts','Dev-source-disjoint','Dev-source-disjoint and outside previous 216 milestone test excerpts'],
              task='Release-provided utterance boundaries, original BLSTM/Kaldi, channel 0 raw. Both outputs decoded only to audit the oracle.',
              seed=2026,batch=STAGE))


def run_group(rows, model, stagefile, key):
    if stagefile.exists():
        old = read(stagefile)
        if old['key'] != key or [x['uid'] for x in old['rows']] != [x['utterance_id'] for x in rows]:
            raise ValueError(f'Incomplete or stale batch: {stagefile}')
        return
    if shutil.disk_usage('/dev/shm').free < 2*1024**3 or shutil.disk_usage(OUT).free < 2*1024**3:
        raise RuntimeError('Insufficient scratch or disk headroom')
    waves, decisions, elapsed = separate_rows(rows, model)
    decode_streams(waves, decisions, elapsed, stagefile, key)


def separate_rows(rows, model):
    waves, decisions = {}, []
    begin = time.monotonic()
    for row in rows:
        uid = row['utterance_id']
        wave, sr = sf.read(row['path'],dtype='float32',always_2d=True)
        if wave.shape != (row['frames'],7) or digest(row['path']) != row['audio_sha256']:
            raise ValueError(f'Changed release audio: {uid}')
        streams, _ = extract(model,wave,sr,'cuda')
        slot, energy = select_energy(streams)
        decisions.append(dict(uid=uid,source_sha256=row['audio_sha256'],slot=slot,energy=energy,
                              stream_sha256=[sha256(y.astype('<f4',copy=False).tobytes()).hexdigest() for y in streams]))
        for i, y in enumerate(streams):
            waves[uid+'_'+str(i)] = y
    return waves, decisions, time.monotonic()-begin


def decode_streams(waves, decisions, separation_seconds, stagefile, key):
    begin = time.monotonic()
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='paper_spatial_') as tmp, patch.object(native,'GRID',GRID):
        hypotheses, info = native.decode([dict(decode_id=u) for u in waves], ASSETS,Path(tmp)/'asr',
                                          device='cpu',provider=lambda r:waves[r['decode_id']])
    for row in decisions:
        row['hypotheses'] = [hypotheses[0]['hypotheses'][row['uid']+'_'+str(i)] for i in range(2)]
    info['runtime_scope'] = 'CPU author BLSTM/Kaldi, one fixed LM/WIP setting, both output streams for oracle audit'
    save(stagefile,dict(key=key,rows=decisions,separation_seconds=separation_seconds,
                        total_seconds=separation_seconds+time.monotonic()-begin,asr=info))


def main():
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        freeze_plan()
        for split, size in SPLITS.items():
            raw = read_jsonl(M/f'libricss_original_asr_{split}/inputs.jsonl')
            if len(raw) != size or len({r['utterance_id'] for r in raw}) != size:
                raise ValueError('Incomplete or duplicate release input')
            inputs = [{k:r[k] for k in ('utterance_id','frames','path','audio_sha256')} for r in raw]
            if split == 'test' and not (OUT/'dev_frozen.json').is_file():
                raise ValueError('Development has not been frozen')
            files = {}
            for updates, path in WEIGHTS.items():
                model = load(TRAIN/'milestone_2100.json','cuda')[0] if updates == 2100 else load_trained(path,'cuda')[0].eval()
                key = dict(plan=digest(OUT/'plan.json'),split=split,weight=digest(path))
                folder = OUT/split/str(updates)
                folder.mkdir(parents=True,exist_ok=True)
                for start in range(0,size,STAGE):
                    f = folder/f'{start:04}.json'
                    run_group(inputs[start:start+STAGE], model, f, key)
                    files[str(f)] = digest(f)
                    print(split,updates,min(start+STAGE,size),size,flush=True)
                del model
                torch.cuda.empty_cache()
            # Only the offline scoring function sees references.
            from experiments.paper_spatial_scores import score
            summary = score(split,raw,files)
            fixed_file(OUT/('dev_frozen.json' if split=='dev' else 'test_complete.json'),
                       dict(plan=digest(OUT/'plan.json'),summary=digest(summary),files=files))
            print(split, 'complete',flush=True)


if __name__ == '__main__':
    main()
