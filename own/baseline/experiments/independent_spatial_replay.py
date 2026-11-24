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
from baselines.spatialnet.infer_milestone import load

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--first-batch', type=int, default=0)
    parser.add_argument('--stop-batch', type=int, default=40)
    parser.add_argument('--milestone', type=Path, help='Evaluate another frozen training checkpoint')
    parser.add_argument('--output', type=Path, help='Separate batch output for a new checkpoint')
    args=parser.parse_args()
    if bool(args.milestone) != bool(args.output):
        parser.error('Supply both --milestone and --output')
    if not 0 <= args.first_batch < args.stop_batch <= 40: raise ValueError('Invalid test batch range')
    target = args.output or AUDIT/'spatialnet'
    target.mkdir(parents=True, exist_ok=True)
    locks = target / '.locks'
    locks.mkdir(exist_ok=True)
    rows = read_jsonl('results/metrics/libricss_original_asr_test/inputs.jsonl')
    inputs = [{k:r[k] for k in ('utterance_id','path','frames','audio_sha256')} for r in rows]
    key = dict(plan=digest(OUT/'plan.json'), split='test', weight=digest(WEIGHTS[10000]))
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    if args.milestone:
        model, proof = load(args.milestone, 'cuda')
        key.update(weight=proof['checkpoint_sha256'], milestone=digest(args.milestone))
    else:
        model = load_trained(WEIGHTS[10000], 'cuda')[0].eval()
    for start in range(args.first_batch*STAGE, min(len(inputs),args.stop_batch*STAGE), STAGE):
        out = target/f'{start:04}.json'
        with (locks/f'{start:04}').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            run_group(inputs[start:start+STAGE], model, out, key)
        current = json.loads(out.read_text())
        if not args.milestone:
            previous = json.loads((OUT/'test/10000'/out.name).read_text())
            if current['rows'] != previous['rows']:
                raise ValueError(f'Independent predictions differ in {out}')
        print('verified batch', start, len(current['rows']), flush=True)
    batches = sorted(target.glob('[0-9][0-9][0-9][0-9].json'))
    if args.milestone and len(batches) == 40:
        if any(json.loads(path.read_text())['key'] != key for path in batches):
            raise ValueError('Found results from a different training checkpoint')
        index = dict(milestone=str(args.milestone), milestone_sha256=digest(args.milestone),
                     weight=key['weight'], batch_files={p.name:digest(p) for p in batches})
        (target/'manifest.json').write_text(json.dumps(index, indent=2)+'\n')
if __name__ == '__main__':
    main()
