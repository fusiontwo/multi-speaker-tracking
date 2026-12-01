"""Re-audit phase 2b part 2, P2B-m5: v5's _first_last / _cut_items on synthetic cut lists whose first and/or last cut has no speakers
(written to a scratch folder given as argv[2]; the sandbox's tools are imported read-only).
    python3 p2b2_patches_first_last.py SANDBOX_PACKAGE_ROOT SCRATCH OUT_JSON"""
import gzip, json, sys
from pathlib import Path
P, W, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(P/'tools'))
import publish_protocol_audit as p
mono = lambda i, spk: dict(id=f'c{i}', type='MonoCut', recording=dict(id=f'r{i}'), supervisions=[dict(speaker=s) for s in spk])
mixed = lambda i, spk: dict(id=f'm{i}', type='MixedCut', tracks=[dict(cut=dict(supervisions=[dict(speaker=s) for s in spk])), dict(cut=dict(type='PaddingCut'))])
cases = {
    'first_and_last_empty': [mono(0, []), mono(1, ['b', 'a']), mono(2, ['c']), mono(3, [])],
    'last_empty_mixed': [mixed(0, ['x', 'y']), mixed(1, ['z']), mixed(2, [])],
    'all_empty': [mono(0, []), mono(1, [])],
    'normal': [mono(0, ['b', 'a']), mono(1, ['c', 'd'])],
}
res = {}
W.mkdir(parents=True, exist_ok=True)
for name, cuts in cases.items():
    f = W/f'{name}.jsonl.gz'
    with gzip.open(f, 'wt') as s:
        for c in cuts:
            s.write(json.dumps(c) + '\n')
    try:
        res[name] = dict(first_last=p._first_last(str(f), name), cut_items=p._cut_items(str(f), name))
    except Exception as e:
        res[name] = dict(error=repr(e))
OUT.write_text(json.dumps(res, indent=1) + '\n')
print(json.dumps(res, indent=1))
