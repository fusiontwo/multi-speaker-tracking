"""Replay the original pre-registered real clips into a separate audit directory."""
import json
import shutil
from itertools import permutations
from evaluation.io import digest
from rapidfuzz.distance import Levenshtein
from experiments import four_array_validation as original
from experiments.independent_paths import AUDIT

def main():
    original.register()  # verifies roster code and recording manifest
    registered = original.ROOT / 'protocol.json'
    original.ROOT = AUDIT / 'arraydps/meetings'
    original.ROOT.mkdir(parents=True, exist_ok=True)
    out = original.ROOT / registered.name
    if out.exists() and out.read_bytes() != registered.read_bytes():
        raise ValueError('Different registered cohort in the requested audit directory')
    shutil.copyfile(registered, out)
    original.main('run')
    compare(registered.parent, original.ROOT)


def compare(old_root, new_root):
    """Verify assignment costs independently of meeteval for every paired case."""
    def load(p):
        return json.loads(p.read_text())

    def optimal_cost(truth, hypothesis):
        ref = [s.split() for s in truth.values()]
        hyp = [s.split() for s in hypothesis.values()]
        n = max(len(ref), len(hyp))
        ref += [[] for _ in range(n-len(ref))]
        hyp += [[] for _ in range(n-len(hyp))]
        return min(sum(Levenshtein.distance(r, h) for r, h in zip(ref, order, strict=True))
                   for order in permutations(hyp))

    old_protocol = load(old_root / 'protocol.json')
    assert digest(old_root/'protocol.json') == digest(new_root/'protocol.json')
    rows = []
    for i, registered in enumerate(old_protocol['cases']):
        result = {'case': i, 'dataset': registered['dataset'], 'session': registered['session']}
        pair = []
        for stage, root in [('legacy', old_root), ('corrected', new_root)]:
            case = root/f'case_{i:02d}'
            s = load(case/'score.json')
            receipt = load(case/'separator/run.json')
            assert all(s[k] == v for k, v in registered.items())
            assert receipt['checkpoint_sha256'] == old_protocol['weights']
            assert s['receipt'] == digest(case/'separator/run.json')
            if stage == 'corrected':
                assert receipt['prior_parameter_graph'] == 'release' and receipt['adapter_version'] == 3
            pair.append(s)
            result[stage] = {}
            for name, v in s['scores'].items():
                assert optimal_cost(s['ref'], v['hyp']) == v['score']['errors']
                result[stage][name] = {k: v['score'][k] for k in
                                       ('errors','length','insertions','deletions','substitutions')}
        assert pair[0]['count'] == pair[1]['count']
        result['same_raw_hypothesis'] = pair[0]['scores']['raw']['hyp'] == pair[1]['scores']['raw']['hyp']
        rows.append(result)
    assert len(rows) == 36
    out = dict(protocol=digest(old_root/'protocol.json'), all_raw_identical=all(r['same_raw_hypothesis'] for r in rows),
               prior=digest(original.WEIGHT), cases=rows,
               legacy=load(old_root/'summary.json'), corrected=load(new_root/'summary.json'))
    (new_root/'paired.json').write_text(json.dumps(out,indent=2))

if __name__ == '__main__':
    main()
