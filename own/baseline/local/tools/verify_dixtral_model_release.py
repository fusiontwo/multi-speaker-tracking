"""Trace differences between the checkpoint's model definition and the paper repository on an identical raw query."""
import ast
import difflib
import hashlib
import json
from pathlib import Path

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
src=root/'src/dixtral/src/models/dixtral'
pkg=root/'models/dixtral'
raw=[(folder/'modeling_dixtral.py').read_text() for folder in (src,pkg)]
def methods(code):
    tree=ast.parse(code)
    return {(c.name,m.name):ast.dump(m) for c in tree.body if isinstance(c,ast.ClassDef)
            for m in c.body if isinstance(m,ast.FunctionDef)}
before,after=map(methods,raw)
assert before.keys()==after.keys()
changes=[list(k) for k in before if before[k]!=after[k]]
assert changes==[['DixtralForConditionalGeneration','prepare_inputs_for_generation']]
assert (src/'configuration_dixtral.py').read_bytes()==(pkg/'configuration_dixtral.py').read_bytes()
folders=[root/'outputs'/name for name in ('dixtral-git-pilot','dixtral-gpu-pilot-3')]
rows=[]
for folder in folders:
    lines=(folder/'predictions.jsonl').read_text().splitlines()
    assert len(lines)==1
    rows.append(json.loads(lines[0]))
git,hub=rows
assert git.keys()==hub.keys() and {k:v for k,v in git.items() if k!='generated'}=={k:v for k,v in hub.items() if k!='generated'}
commands=[json.loads((f/'command.json').read_text()) for f in folders]
assert commands[0][:3]==commands[1][:3] and commands[0][4:]==commands[1][4:]+['--git-implementation']
match=git['generated']==hub['generated']
proof=json.loads((folders[0]/'configuration.json').read_text())
assert not any(proof['weight_loading'].values())
result=dict(**proof,changed_methods=changes,source_diff=list(difflib.unified_diff(raw[0].splitlines(),raw[1].splitlines(),
    fromfile='paper repository',tofile='packaged checkpoint',n=1,lineterm='')),cut=git['cut'],speaker=git['speaker'],
    input_audio_sha256=git['input_audio_sha256'],device=git['device'],identical_generated_text=match,
    generated_sha256=[hashlib.sha256(r['generated'].encode()).hexdigest() for r in rows],
    generated_utf8_bytes=[len(r['generated'].encode()) for r in rows])
(base/'evidence/inputs/dixtral-git-hub-probe.json').write_text(json.dumps(result,indent=2)+'\n')
print(result['cut'],changes,match,result['generated_utf8_bytes'],flush=True)
