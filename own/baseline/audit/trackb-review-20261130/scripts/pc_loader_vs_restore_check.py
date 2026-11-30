"""Reviewer: the 95 tensors restored by the unmodified load_model in Track B (A/loader-check.json, re-confirmed by
pc_reinfer.py) against the per-tensor hashes of the released OCDBT arrays in the 2026-11-26 restore check."""
import json, re, sys
old = json.load(open('/home/yereum/speech-official-XyMSS1/outputs/phase-restore-check.json'))['all_tensors']
new = json.load(open('/home/yereum/speech-official-XyMSS1/outputs/phasecoder-trackb-20261130/A/loader-check.json'))['tensors_fingerprint']
norm = lambda n: '.'.join(re.findall(r"\['?([^'\]]+)'?\]", n.split('.value')[0])) + '.value'
O = {o['key']: (o['dtype'], o['shape'], o['sha256']) for o in old}
N = {norm(n['name']): (n['dtype'], n['shape'], n['sha256']) for n in new}
diff = sorted(k for k in O if O[k] != N.get(k))
res = dict(old_tensors=len(O), new_tensors=len(N), same_names=set(O) == set(N), equal=len(O) - len(diff),
           differing={k: dict(restore_check=O[k][:2], trackb=N.get(k, (None, None))[:2]) for k in diff})
print(json.dumps(res, indent=1)); json.dump(res, open(sys.argv[1], 'w'), indent=1)
