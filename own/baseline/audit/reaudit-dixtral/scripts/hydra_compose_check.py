"""Compose base.yaml + decode/w_lora.yaml + decode/qa_ft.yaml (Hydra _global_ package, later overrides earlier) by hand and
diff with the resolved config.yaml of every scored group (A and B, three splits)."""
import sys
sys.dont_write_bytecode = True
import copy, json, hashlib
from pathlib import Path
import yaml
SRC = Path('/home/yereum/speech-official-XyMSS1/src/dixtral/configs')
def merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        if k == 'defaults':
            continue
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out
cfg = {}
for f in ['base.yaml', 'decode/w_lora.yaml', 'decode/qa_ft.yaml']:
    cfg = merge(cfg, yaml.safe_load((SRC/f).read_text()))
def flat(d, p=''):
    o = {}
    for k, v in d.items():
        o.update(flat(v, p+k+'.')) if isinstance(v, dict) else o.__setitem__(p+k, v)
    return o
official = flat(cfg)
res = {'config_sha256': {f: hashlib.sha256((SRC/f).read_bytes()).hexdigest() for f in ['base.yaml', 'decode/w_lora.yaml', 'decode/qa_ft.yaml']}}
OUT = Path('/home/yereum/speech-official-XyMSS1/outputs')
diffs = {}
for k in ['lsmix-1', 'lsmix-2', 'lsmix-3']:
    for role in ['primary', 'independent']:
        for c in sorted((OUT/f'dixtral-asr-torch210-{k}-{role}').glob('group-*/attempt-*/hydra/.hydra/config.yaml')):
            if not (c.parents[2]/'completed.json').exists():
                continue
            got = flat(yaml.safe_load(c.read_text()))
            d = tuple(sorted((key, str(official.get(key, '<absent>')), str(got.get(key, '<absent>')) if 'cutsets' not in key and 'output_dir' not in key and 'dixtral_base_model' not in key else '<run-specific>')
                             for key in set(official) | set(got) if official.get(key, '<absent>') != got.get(key, '<absent>')))
            diffs.setdefault(d, []).append(f'{k}-{role}')
res['distinct_diff_sets'] = [dict(diff=[list(x) for x in d], runs=sorted(set(v)), n_groups=len(v)) for d, v in diffs.items()]
Path(sys.argv[1]).write_text(json.dumps(res, indent=1)+'\n')
for r in res['distinct_diff_sets']:
    print(r['n_groups'], r['runs'])
    for x in r['diff']:
        print('   ', x)
