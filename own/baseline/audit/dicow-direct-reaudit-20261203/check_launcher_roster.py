"""Reconstruct both eight-rank and sequential natural batches from completed release commands."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / 'tools'))
from publish_protocol_audit import dicow_official_evidence

def read(path):
    return json.loads(Path(path).read_bytes())

def load_cuts(command, key):
    arg, = [a for a in command if a.startswith(key + '=[')]
    with gzip.open(arg[len(key)+2:-1], 'rt') as stream:
        return [json.loads(line) for line in stream]

def check(run_dir, split, stage):
    sides = {}
    for side in ('a', 'b'):
        record = read(run_dir / f'{split}-{stage}-{side}.json')
        command_path = Path(record['receipt']).parent / 'command.json'
        command = read(command_path)
        assert command == record['command']
        assert hashlib.sha256(command_path.read_bytes()).hexdigest() == record['command_sha256']
        refs = load_cuts(command, 'data.eval_cutsets')
        cuts = refs if stage == 'oracle' else load_cuts(command, 'data.eval_diar_cutsets')
        assert [r['id'] for r in refs] == [c['id'] for c in cuts]
        assert {r['cut_id'] for r in record['per_session'].values()} == {c['id'] for c in refs}
        items = []
        for cut in cuts:
            labels = cut.get('supervisions') or [s for t in cut.get('tracks', []) for s in t['cut']['supervisions']]
            items.extend((cut['id'], speaker) for speaker in sorted({s['speaker'] for s in labels}))
        # Even_batches=True, split_batches=False, sequential sampler, batch size two, eight ranks.
        natural = [items[j:j+2] for j in range(0, len(items), 2)]
        padded = [items[j % len(items)] for j in range(((len(items)+15)//16)*16)]
        ranks = [[padded[j:j+2] for j in range(2*r, len(padded), 16)] for r in range(8)]
        gathered = [pair for step in zip(*ranks) for pair in step]
        changed = sum(a != b for a,b in zip(natural, gathered))
        sides[side] = dict(items=len(items), cuts=len(cuts), changed_natural_batches=changed,
                           padded_duplicates=len(padded)-len(items), independent_tcpWER=record['tcpWER_percent'],
                           within_tolerance=record['within_tolerance'], inference_tree=record['identity']['tree'])
    suffix='diar-direct' if stage=='diar' else stage
    official = dicow_official_evidence(f'dicow-{split}-{suffix}-ctc-native', read(BASE/'locks/sources.json')['ts-asr']['commit'])
    return dict(sides=sides, frozen_verifier_problems=official['problems'])

if __name__ == '__main__':
    run = Path(sys.argv[1]); split = sys.argv[2]
    print(json.dumps({s:check(run,split,s) for s in ('oracle','diar')},indent=2))
