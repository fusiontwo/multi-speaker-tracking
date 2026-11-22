"""Compute one prespecified acoustic quality estimate per real LibriReplay array."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from evaluation.io import digest
from experiments.replay_phase_calibration import ROOT, audio

OUT = Path('results/metrics/replay_processing_budget')
CONFIG = Path('configs/replay_processing_budget.json')


def measure(item):
    path, checksum = item
    dst = OUT / 'quality' / (Path(path).stem + '.json')
    if dst.is_file():
        saved = json.loads(dst.read_text())
        if saved['audio_sha256'] != checksum or saved['config'] != digest(CONFIG):
            raise ValueError('Changed source or feature rule')
        return
    start = perf_counter()
    wave = audio(path, {path: checksum})
    io_seconds = perf_counter() - start
    if wave.shape[1] != 4:
        raise ValueError('Expected original four-microphone recording')
    start = perf_counter()
    v = wave[::8].astype(np.float64)
    v -= v.mean(axis=0)
    gram = v.T @ v
    norms = np.sqrt(np.diag(gram))
    if np.min(norms) <= 0:
        raise ValueError('A silent physical microphone requires a separate action rule')
    corr = gram[0,1:] / (norms[0] * norms[1:])
    quality = float(np.median(np.abs(corr)))
    elapsed = perf_counter()-start
    result = dict(recording=path, audio_sha256=checksum, quality=quality,
                  reference_correlations=corr.tolist(), compute_seconds=elapsed,
                  reacquisition_decode_s=io_seconds, config=digest(CONFIG), code=digest(__file__))
    tmp = dst.with_suffix('.partial')
    tmp.write_text(json.dumps(result)+'\n')
    tmp.replace(dst)


def main():
    (OUT/'quality').mkdir(exist_ok=True,parents=True)
    cohort = json.loads((ROOT/'protocol.json').read_text())
    files = {k:v for k,v in cohort['file_map'].items() if '/recorded/' in k and any(k.endswith(s+'.wav') for s in cohort['evaluation'])}
    if len(files)!=260:
        raise ValueError(f'Expected 260 physical recordings, found {len(files)}')
    with ThreadPoolExecutor(4) as workers:
        list(workers.map(measure, sorted(files.items())))
    records = {f.name:digest(f) for f in sorted((OUT/'quality').glob('*.json'))}
    if len(records)!=260:
        raise ValueError('Incomplete quality coverage')
    (OUT/'quality_complete.json').write_text(json.dumps(dict(recordings=len(records),receipts=records,
        config=digest(CONFIG),cohort=digest(ROOT/'protocol.json')),indent=2)+'\n')


if __name__=='__main__':
    main()
