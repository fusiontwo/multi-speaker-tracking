"""Nemotron: compare two runs exactly, and self-test the comparison (CPU only; run with a Nemotron stack's python).

    <stack python> tools/nemo_compare_runs.py compare RUN_A RUN_B [--json OUT]
    <stack python> tools/nemo_compare_runs.py selftest RUN [--json OUT]

compare checks the two runs' predictions.pt (or .pt.zst):
- the recording-ID lists: the same IDs, no duplicates, in the same order;
- the inference settings stored in the metadata. Every key is compared except the model and manifest paths, sizes and
  modification times; the model path and size are compared separately;
- the manifests (audio.jsonl), row by row, with each audio path reduced to its file name;
- per recording: shape, dtype, value range and the SHA-256 of the raw bytes of the whole tensor. Bitwise equality is
  torch.equal on the whole tensor, and it must agree with the hashes;
- the RTTMs: the same file names and the SHA-256 of each file.
`identical` is true only if every check holds and there is at least one recording.
selftest compares RUN with itself, which must be identical. It then compares RUN with copies changed in one way each: one
element moved by one float32 step, one recording dropped, two recordings swapped, one tensor cast to float64, one frame cut,
one RTTM line removed. Each change must be reported as a difference, naming the right recording or file.
Exit code 0 when the result is as required (identical for compare, every change caught for selftest), 1 otherwise.
"""
import copy
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import torch

IGNORED = ('model_path', 'model_size', 'model_mtime_ns', 'manifest_path', 'manifest_size', 'manifest_mtime_ns')


def load(run):
    run = Path(run)
    plain, packed = run/'predictions.pt', run/'predictions.pt.zst'
    data = plain.read_bytes() if plain.is_file() else subprocess.run(['zstd', '-dc', str(packed)], check=True, capture_output=True).stdout
    loaded = torch.load(io.BytesIO(data), map_location='cpu', weights_only=False)
    manifest = [json.loads(line) for line in (run/'audio.jsonl').read_text().splitlines()] if (run/'audio.jsonl').is_file() else None
    for row in manifest or []:
        row['audio_filepath'] = Path(row['audio_filepath']).name
    rttm = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((run/'rttm').glob('*.rttm'))}
    return dict(meta=loaded['metadata'], predictions=list(loaded['predictions']), manifest=manifest, rttm=rttm)


def digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def describe(tensor):
    return dict(shape=list(tensor.shape), dtype=str(tensor.dtype), sha256=digest(tensor), min=float(tensor.min()), max=float(tensor.max()),
                finite=bool(torch.isfinite(tensor).all()))


def compare(a, b):
    ids_a, ids_b = list(a['meta']['recording_ids']), list(b['meta']['recording_ids'])
    out = dict(recordings=[len(ids_a), len(ids_b)], same_ids_same_order=ids_a == ids_b, same_id_set=set(ids_a) == set(ids_b),
               duplicates=[i for i in set(ids_a + ids_b) if ids_a.count(i) > 1 or ids_b.count(i) > 1],
               missing_in_b=sorted(set(ids_a) - set(ids_b)), missing_in_a=sorted(set(ids_b) - set(ids_a)),
               counts_consistent=len(ids_a) == len(a['predictions']) and len(ids_b) == len(b['predictions']))
    settings_a = {k: v for k, v in a['meta'].items() if k not in IGNORED and k != 'recording_ids'}
    settings_b = {k: v for k, v in b['meta'].items() if k not in IGNORED and k != 'recording_ids'}
    out['settings_equal'] = settings_a == settings_b
    out['settings_differing'] = sorted(k for k in set(settings_a) | set(settings_b) if settings_a.get(k) != settings_b.get(k))
    out['model_equal'] = (a['meta'].get('model_path'), a['meta'].get('model_size')) == (b['meta'].get('model_path'), b['meta'].get('model_size'))
    out['manifest_equal'] = a['manifest'] is not None and a['manifest'] == b['manifest']
    rows, consistent = {}, True
    by_a, by_b = dict(zip(ids_a, a['predictions'])), dict(zip(ids_b, b['predictions']))
    for uid in ids_a:
        if uid not in by_b:
            continue
        x, y = by_a[uid], by_b[uid]
        dx, dy = describe(x), describe(y)
        bitwise = bool(x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y))
        hashes_equal = dx['sha256'] == dy['sha256'] and dx['shape'] == dy['shape'] and dx['dtype'] == dy['dtype']
        consistent &= bitwise == hashes_equal
        n = min(x.shape[1], y.shape[1]) if x.dim() == 3 and y.dim() == 3 else 0
        rows[uid] = dict(a=dx, b=dy, bitwise=bitwise, hashes_equal=hashes_equal,
                         max_abs=float((x[:, :n].double() - y[:, :n].double()).abs().max()) if n and x.shape[2:] == y.shape[2:] else None,
                         decisions_changed=int(((x[:, :n] > 0.5) != (y[:, :n] > 0.5)).sum()) if n and x.shape[2:] == y.shape[2:] else None)
    out['per_recording'] = rows
    out['bitwise_recordings'] = sum(r['bitwise'] for r in rows.values())
    out['differing_recordings'] = sorted(u for u, r in rows.items() if not r['bitwise'])
    out['bitwise_agrees_with_hashes'] = consistent
    out['rttm_same_names'] = sorted(a['rttm']) == sorted(b['rttm'])
    out['rttm_differing'] = sorted(n for n in set(a['rttm']) | set(b['rttm']) if a['rttm'].get(n) != b['rttm'].get(n))
    out['rttm_files'] = [len(a['rttm']), len(b['rttm'])]
    out['identical'] = bool(ids_a and out['same_ids_same_order'] and not out['duplicates'] and out['counts_consistent'] and out['settings_equal']
                            and out['model_equal'] and out['manifest_equal'] and out['bitwise_recordings'] == len(ids_a) == len(ids_b)
                            and consistent and out['rttm_same_names'] and not out['rttm_differing'] and len(a['rttm']) == len(ids_a))
    return out


def selftest(run):
    base_run = load(run)
    results = dict(self_compare=compare(base_run, copy.deepcopy(base_run)))
    ok = results['self_compare']['identical']
    ids = list(base_run['meta']['recording_ids'])
    probes = {}

    def changed(edit):
        other = copy.deepcopy(base_run)
        edit(other)
        return compare(base_run, other)

    def step(o):
        t = o['predictions'][1].clone()
        t[0, t.shape[1] // 2, 0] = torch.nextafter(t[0, t.shape[1] // 2, 0], torch.tensor(2.0))
        o['predictions'][1] = t
    probes['one_element_one_step'] = (changed(step), lambda r: not r['identical'] and r['differing_recordings'] == [ids[1]])

    def drop(o):
        o['meta']['recording_ids'] = ids[1:]
        o['predictions'] = o['predictions'][1:]
    probes['recording_dropped'] = (changed(drop), lambda r: not r['identical'] and r['missing_in_b'] == [ids[0]])

    def swap(o):
        o['meta']['recording_ids'] = [ids[1], ids[0]] + ids[2:]
        o['predictions'] = [o['predictions'][1], o['predictions'][0]] + o['predictions'][2:]
    probes['two_recordings_swapped'] = (changed(swap), lambda r: not r['identical'] and not r['same_ids_same_order'] and r['same_id_set']
                                        and not r['differing_recordings'])

    def cast(o):
        o['predictions'][2] = o['predictions'][2].double()
    probes['dtype_cast'] = (changed(cast), lambda r: not r['identical'] and r['differing_recordings'] == [ids[2]])

    def cut(o):
        o['predictions'][3] = o['predictions'][3][:, :-1]
    probes['last_frame_cut'] = (changed(cut), lambda r: not r['identical'] and r['differing_recordings'] == [ids[3]])

    def rttm(o):
        name = sorted(o['rttm'])[0]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(run)/'rttm'/name
            target = Path(tmp)/name
            shutil.copy(source, target)
            lines = target.read_text().splitlines(True)
            target.write_text(''.join(lines[:-1]))
            o['rttm'][name] = hashlib.sha256(target.read_bytes()).hexdigest()
    probes['rttm_line_removed'] = (changed(rttm), lambda r: not r['identical'] and r['rttm_differing'] == [sorted(base_run['rttm'])[0]])

    for name, (result, rule) in probes.items():
        caught = bool(rule(result))
        ok &= caught
        results[name] = dict(caught=caught, identical=result['identical'], differing_recordings=result['differing_recordings'],
                             missing_in_b=result['missing_in_b'], same_ids_same_order=result['same_ids_same_order'], rttm_differing=result['rttm_differing'])
    results['passed'] = bool(ok)
    return results


def summary(result):
    if 'per_recording' in result:
        return {k: v for k, v in result.items() if k != 'per_recording'}
    return result


if __name__ == '__main__':
    action, *args = sys.argv[1:]
    out_path = Path(args[args.index('--json') + 1]) if '--json' in args else None
    args = [a for i, a in enumerate(args) if a != '--json' and (i == 0 or args[i - 1] != '--json')]
    if action == 'compare':
        result = compare(load(args[0]), load(args[1]))
        passed = result['identical']
    else:
        result = selftest(args[0])
        passed = result['passed']
    if out_path:
        out_path.write_text(json.dumps(result, indent=1)+'\n')
    print(json.dumps(summary(result) if action == 'compare' else {k: (v if not isinstance(v, dict) else v.get('caught', v.get('identical')))
                                                                    for k, v in result.items()}))
    sys.exit(0 if passed else 1)
