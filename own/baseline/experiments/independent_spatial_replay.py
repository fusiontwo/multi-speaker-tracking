"""Replay only the frozen 10k test branch from PCM, including the original Kaldi ASR."""
import argparse
import fcntl
from pathlib import Path
from experiments.independent_paths import AUDIT
import json
import torch
from evaluation.io import read_jsonl, digest
from experiments.spatialnet_paper_streams import OUT, STAGE, WEIGHTS, run_group
from baselines.spatialnet.system import load_trained

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--first-batch', type=int, default=0)
    parser.add_argument('--stop-batch', type=int, default=40)
    args=parser.parse_args()
    if not 0 <= args.first_batch < args.stop_batch <= 40: raise ValueError('Invalid test batch range')
    target = AUDIT/'spatialnet'
    target.mkdir(parents=True, exist_ok=True)
    locks = target / '.locks'
    locks.mkdir(exist_ok=True)
    rows = read_jsonl('results/metrics/libricss_original_asr_test/inputs.jsonl')
    inputs = [{k:r[k] for k in ('utterance_id','path','frames','audio_sha256')} for r in rows]
    key = dict(plan=digest(OUT/'plan.json'), split='test', weight=digest(WEIGHTS[10000]))
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    model = load_trained(WEIGHTS[10000], 'cuda')[0].eval()
    for start in range(args.first_batch*STAGE, min(len(inputs),args.stop_batch*STAGE), STAGE):
        out = target/f'{start:04}.json'
        with (locks/f'{start:04}').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            run_group(inputs[start:start+STAGE], model, out, key)
        previous = json.loads((OUT/'test/10000'/out.name).read_text())
        current = json.loads(out.read_text())
        assert current['rows'] == previous['rows'], start
        print('identical batch',start,len(current['rows']),flush=True)
if __name__ == '__main__':
    main()
