"""VoxConverse B: every resumed recording's final RTTM and native trace equal the prior raw attempt's files; prior attempts ran env B."""
import hashlib, json, sys
from pathlib import Path
O = (Path(sys.argv[1])/'.artifacts/outputs').resolve()
fin = O/'community-benchmark-independent-voxconverse'
rr = json.loads((fin/'raw-resumption.json').read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
bad, ok = [], 0
for uid, rec in rr['previous_raw'].items():
    old = O/rec['attempt']
    po = json.loads((old/'protocol.json').read_text())
    a = sha(old/'Evalvoxconverse.SpeakerDiarization.Benchmark.test/rttm'/(uid+'.rttm')) == sha(fin/'Evalvoxconverse.SpeakerDiarization.Benchmark.test/rttm'/(uid+'.rttm')) == rec['rttm_sha256']
    no = json.loads((old/'native-details'/(uid+'.json')).read_text()); nf = json.loads((fin/'native-details'/(uid+'.json')).read_text())
    b = no['segments'] == nf['segments'] and sha(old/'native-details'/(uid+'.json')) == rec['native_trace_sha256']
    c = po['python'].endswith('env/community-independent/bin/python')
    if a and b and c: ok += 1
    else: bad.append((uid, a, b, c))
new_ok = all((fin/'native-details'/(u+'.json')).exists() for u in rr['new_raw'])
res = dict(previous=len(rr['previous_raw']), new=len(rr['new_raw']), identical_previous=ok, bad=bad, new_have_traces=new_ok,
           union_is_232=len(set(rr['previous_raw'])|set(rr['new_raw']))==232, disjoint=not (set(rr['previous_raw'])&set(rr['new_raw'])))
Path(sys.argv[2]).write_text(json.dumps(res, indent=1)+'\n'); print(res)
