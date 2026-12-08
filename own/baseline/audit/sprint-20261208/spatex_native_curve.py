"""Measure target switching at both original single-target Adam endpoints."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    import torch
    from spatex_transfer import evaluate, f, s

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    costs = s.read(HERE.parent/'completion-20261203/resources/training-costs.json')['fixed4']
    manifest = s.HERE/'preflight.json'
    scenes = f.scene_table('validation', s.read(manifest))
    model = f.net.Net(**s.read(s.CFG)['model_params']).cpu()
    endpoints = {}
    for epoch in costs['epochs']:
        checkpoint = epoch['checkpoint']
        saved = s.get_pt(Path(checkpoint['path']), checkpoint['sha256'])
        step = epoch['adam_cursor']
        assert {int(v['step']) for v in saved['optim_state_dict']['state'].values()} == {step}
        model.load_state_dict(saved['model_state_dict'], strict=True)
        del saved
        rows = evaluate(model, scenes)
        per_level = {}
        for level in (None, -9, 9):
            panel = [r for r in rows if r['level'] == level]
            assert {r['scene'] for r in panel} == set(range(16))
            per_level[str(level)] = {k: sum(r[k] for r in panel) for k in ('quiet', 'joint')}
        endpoints[step] = dict(checkpoint_sha256=checkpoint['sha256'], per_level=per_level, rows=rows)
        print(step, per_level, flush=True)
    assert set(endpoints) == {450, 750} and not torch.cuda.is_initialized()
    s.dump(HERE/'spatex-native-curve.json', dict(manifest_sha256=s.sha(manifest), split='validation',
           config_sha256=s.sha(s.CFG), evaluations=endpoints))


def verify():
    """Recount with strict comparisons against all reference images and the input manifest's powers."""
    doc = json.loads((HERE/'spatex-native-curve.json').read_bytes())
    raw = (HERE.parent/'spatex-full-pair-training/preflight.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == doc['manifest_sha256']
    manifest = json.loads(raw)['sets']['validation']['rows']
    assert [row['i'] for row in manifest] == list(range(16))
    for step, run in doc['evaluations'].items():
        counts = {}
        for row in run['rows']:
            scores, level = row['score'], row['level']
            powers = manifest[row['scene']]['power_mic0']
            quiet = int(powers[1] < powers[0]) if level is None else int(level < 0)
            wins = []
            for speaker in (0, 1):
                values = scores[speaker]
                assert len(values) == (3 if level is None else 2)
                wins.append(all(values[speaker] > x for k, x in enumerate(values) if k != speaker))
            assert row['quiet'] == wins[quiet] and row['joint'] == all(wins)
            totals = counts.setdefault(str(level), dict(quiet=0, joint=0))
            totals['quiet'] += wins[quiet]
            totals['joint'] += all(wins)
        assert counts == run['per_level']
        print(step, counts)


if __name__ == '__main__':
    if sys.argv[1:] == ['--verify']:
        verify()
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit('Use --verify to rescore an existing comparison.')
