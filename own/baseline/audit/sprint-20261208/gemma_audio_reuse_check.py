"""Bind the first CUDA audio-output reuse to actual training draws and independently extracted speech features."""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'final-20261206'))
import gemma as g
from transformers.models.gemma3n.feature_extraction_gemma3n import Gemma3nAudioFeatureExtractor


def digest(x):
    return hashlib.sha256(x.contiguous().flatten().view(torch.uint8).numpy()).hexdigest()


def main():
    folder = g.OUT/'audio-host'
    proof = next(json.loads(line) for line in (folder/'reuse.jsonl').read_text().splitlines()
                 if json.loads(line)['event'] == 'first_repeat')
    start_path, = [p for p in folder.glob('comparison-*.json') if json.loads(p.read_bytes())['pid'] == proof['pid']]
    boundary = json.loads(start_path.read_bytes())['last_committed_step']
    checkpoint = g.OUT/'checkpoints/t1-first-08000.pt'
    if not checkpoint.exists():
        checkpoint = g.OUT/'resume.pt'
    state = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=False)
    count = proof['calls']
    seq = [sid for row in state['history'][boundary:boundary+(count+7)//8] for sid, _ in row['samples']][:count]
    assert len(seq) == count
    sid = seq[-1]
    first = seq.index(sid)
    assert 0 <= first < count-1
    store = g.M.Store('train')
    mono = store.dry_mono(sid)
    sources = [s for s in store.scenes[sid]['sources'] if not s['dropped']]
    assert len(sources) == 2 and np.count_nonzero(mono) > 0
    x, m = g.G.features(Gemma3nAudioFeatureExtractor(), mono)
    hashes = [digest(x.bfloat16()), digest(~m)]
    assert hashes == proof['inputs'] and proof['outputs_equal'] and proof['unchanged_rng']
    assert proof['native_outputs'] == proof['restored_outputs']
    seen, counts = OrderedDict(), [0]*3
    for i, scene in enumerate(s for row in state['history'][5000:6500] for s, _ in row['samples']):
        if scene in seen:
            counts[i//4000] += 1
            seen.move_to_end(scene)
        else:
            seen[scene] = 1
            if len(seen) > 3800:
                seen.popitem(last=False)
    return dict(boundary=boundary, worker=proof['pid'], scene=sid, mono_samples=len(mono),
                audible_samples=int(np.count_nonzero(mono)), separate_sources=len(sources),
                training_invocations=[first+1, count], independently_extracted_inputs=hashes,
                native_outputs=proof['native_outputs'], restored_outputs=proof['restored_outputs'],
                unchanged_rng=proof['unchanged_rng'], native_seconds=proof['native_seconds'],
                host_restore_seconds=proof['restore_seconds'], sample_id_lru_capacity=3800,
                actual_prior_sample_repeats_per_4000=counts)


if __name__ == '__main__':
    print(json.dumps(main(), indent=2))
