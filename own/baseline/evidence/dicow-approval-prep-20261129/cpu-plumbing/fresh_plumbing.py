"""CPU plumbing test of the drafted DiCoW fresh-sample entry (sandbox only): 1 cut per sample, no GPU leases, CUDA hidden,
outputs under the scratchpad. Numerics differ on CPU, so the identity verdict here means nothing; only that it runs end to end."""
import os, sys, json
from pathlib import Path
sandbox = Path(sys.argv[1]); out = Path(sys.argv[2])
src = (sandbox/'tools/fresh_sample_check.py').read_text()
prefix = src[:src.index('CHECKS = dict(')]
prefix = prefix.replace("base = Path(__file__).resolve().parents[1]", f"base = Path({str(sandbox)!r})")
for old, new in (("    k = 16\n", "    k = 1\n"), ("decode('oracle', 16, False)", "decode('oracle', 1, False)"), ("cuts[:4]", "cuts[:1]"),
                 ("files=[same, 4]", "files=[same, 1]"), ("recordings=4,", "recordings=1,"),
                 ("    leases = ['flock', str(r/'large-gpu.lock'), 'flock', str(r/'dicow-second-gpu.lock')]\n", "    leases = []\n"),
                 ("                   'training.save_visualizations=false', 'training.do_train=false', 'training.decode_only=true']\n        if segments:",
                  "                   'training.save_visualizations=false', 'training.do_train=false', 'training.decode_only=true', 'training.bf16=false', 'training.bf16_full_eval=false', 'training.use_flash_attention=false']\n        if segments:"),
                 ("    out['segment_driver'] = dict(", "    return dict(out, stored_files=stored_files)\n    out['segment_driver'] = dict(")):
    assert prefix.count(old) == (2 if old == "cuts[:4]" else 1), old
    prefix = prefix.replace(old, new)
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4')
g = dict(__name__='plumbing')
exec(compile(prefix, 'fresh_sample_check_prefix', 'exec'), g)
g['top'] = out
g['ENV']['CUDA_VISIBLE_DEVICES'] = ''
res = g['dicow']()
(out/'result.json').write_text(json.dumps(res, indent=1, default=str))
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != 'command'}) for k, v in res.items() if k != 'stored_files'}, default=str))
print('stored files', len(res['stored_files']))
