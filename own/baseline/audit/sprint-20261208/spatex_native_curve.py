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


def verify(continuation=False, amp=False, checkpoint_state=False):
    """Recount from the saved source-image scores, powers and immutable scene roster."""
    filename = 'spatex-rank-continuation.json' if continuation else 'spatex-native-curve.json'
    if amp:
        filename = 'spatex-amp-continuation.json'
    doc = json.loads((HERE/filename).read_bytes())
    raw = (HERE.parent/'spatex-full-pair-training/preflight.json').read_bytes()
    expected = doc['development_scene_manifest'] if continuation else doc['manifest_sha256']
    assert hashlib.sha256(raw).hexdigest() == expected
    manifest = json.loads(raw)['sets']['validation']['rows']
    assert [row['i'] for row in manifest] == list(range(16))
    runs = doc['results'] if continuation else doc['evaluations']
    panels = dict(runs)
    if amp:
        panels['parent'] = dict(rows=doc['parent_rows'])
        baseline = json.loads((HERE/'spatex-rank-continuation.json').read_bytes())
        assert doc['binding']['checkpoint'] == baseline['binding']['checkpoint']
        for name,filename in [('code','spatex_amp_continuation.py'),('evaluation','spatex_transfer.py'),
                              ('cpu_reference_sha256','spatex-rank-continuation.json'),
                              ('scale_control_sha256','spatex-backward-scale-cuda.json')]:
            assert doc['binding'][name] == hashlib.sha256((HERE/filename).read_bytes()).hexdigest()
        assert doc['binding']['render_threads'] == {'room':1,'torch':2}
    for step, run in panels.items():
        counts = {}
        seen = set()
        for row in run['rows']:
            scores, level = row['score'], row['level']
            key = row['scene'], level
            assert key not in seen and len(scores) == 2
            seen.add(key)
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
        assert seen == {(index, level) for index in range(16) for level in (None, -9, 9)}
        if continuation and step != 'parent':
            assert counts['-9']['quiet'] + counts['9']['quiet'] == run['quiet']
            assert counts['None']['joint'] == run['natural_joint']
        elif not continuation:
            assert counts == run['per_level']
        print(step, counts)
    if continuation:
        assert set(runs) == {'loss_first','gradient_mean'} and doc['official_training_steps'] == 0
        left, right = (runs[k]['history'] for k in ('loss_first','gradient_mean'))
        assert len(left) == len(right) == 8
        if amp:
            assert left[0]['loss'] == right[0]['loss']
            for run in runs.values():
                assert sum(r['seconds'] for r in run['history']) == run['gpu_training_seconds']
        for j, (a,b) in enumerate(zip(left, right)):
            if amp:
                for arm, history, row in [('loss_first',left,a),('gradient_mean',right,b)]:
                    assert row['adam'] == 750+sum(r['updated'] for r in history[:j+1])
                    assert row['mixture_sha256'] == baseline['results'][arm]['history'][j]['mixture_sha256']
                    assert row['scale_before'] == (history[j-1]['scale_after'] if j else 1024)
                    assert (row['preclip_l2'] is not None) == row['updated']
            else:
                assert a['adam'] == b['adam'] == 751+j
            assert a['ids'] == b['ids'] == doc['binding']['order'][8*j:8*j+8]
            assert len(a['mixture_sha256']) == 8 and a['mixture_sha256'] == b['mixture_sha256']
        weights = HERE.parents[1]/'.artifacts/outputs/spatex-fixed4-single-radial-20261203/sprint-ddp-gradients'
        if amp:
            weights = weights.with_name('sprint-ddp-gradients-cuda')
        if checkpoint_state:
            import torch
            costs = json.loads((HERE.parent/'completion-20261203/resources/training-costs.json').read_bytes())
            spec = costs['fixed4']['epochs'][1]['checkpoint']
            with Path(spec['path']).open('rb') as f:
                assert hashlib.file_digest(f,'sha256').hexdigest() == spec['sha256'] == doc['binding']['checkpoint']
            parent = torch.load(spec['path'], map_location='cpu', weights_only=True)
        for arm, run in runs.items():
            with (weights/f'{arm}.pt').open('rb') as f:
                assert hashlib.file_digest(f, 'sha256').hexdigest() == run['checkpoint_sha256']
            if checkpoint_state:
                end = torch.load(weights/f'{arm}.pt', map_location='cpu', weights_only=True)
                assert end['history'] == run['history'] and end['binding'] == doc['binding']
                assert len(end['streams']) == 8 and all(set(s) == {'cuda','cpu'} for s in end['streams'])
                assert end['scheduler'] == parent['lr_sched_state_dict']
                assert end['scaler']['scale'] == end['history'][-1]['scale_after']
                assert {int(v['step']) for v in end['optimizer']['state'].values()} == {end['history'][-1]['adam']}
                assert any(not torch.equal(v,parent['model_state_dict'][k]) for k,v in end['model'].items())
                print(arm, 'saved Adam', end['history'][-1]['adam'], 'optimizer states', len(end['optimizer']['state']))


if __name__ == '__main__':
    if sys.argv[1:] == ['--verify']:
        verify()
    elif sys.argv[1:] == ['--verify-continuation']:
        verify(continuation=True)
    elif sys.argv[1:] == ['--verify-amp-continuation']:
        verify(continuation=True, amp=True)
    elif sys.argv[1:] == ['--verify-amp-checkpoints']:
        verify(continuation=True, amp=True, checkpoint_state=True)
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit('Choose --verify, --verify-continuation, --verify-amp-continuation or --verify-amp-checkpoints.')
