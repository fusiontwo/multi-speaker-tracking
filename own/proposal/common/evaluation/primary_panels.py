"""Serve frozen shared context and external array panels from one 30B runtime."""
import json
import sqlite3
import subprocess
import sys
from language_batch import ROOT,run,gguf,dest

root=ROOT
e3=next((root/'experiments').glob('E03*/src/infer.py'))
mark=run/'checkpoints/primary_panels_complete.json'
if mark.exists():raise SystemExit(0)
r=json.loads((dest(8)/'recordings.json').read_text())
ami=[('base10',j['meeting_id'],j['utterance_id']) for j in json.loads((dest(8)/'language_requests.json').read_text()) if r[j['meeting_id']]['array']]
probe=[(j['condition'],j['meeting_id'],j['utterance_id']) for j in json.loads((dest(9)/'ten_speaker_probe/language_requests.json').read_text())]
assert len(ami)==55 and len(probe)==19
options=json.loads((gguf.BASE/'config.json').read_text())
with gguf.server('30b',options,2,16384) as url:
    subprocess.run([sys.executable,str(e3),'--url',url,'--model','30b','--threads','2','--astra-targets-only'],check=True)
    for i,name,keys in [(8,'ami_full_array',ami),(9,'ten_registered_probe',probe)]:
        plan=run/'configs'/('frozen_'+name+'.json')
        if plan.exists():assert json.loads(plan.read_text())==[list(k) for k in keys]
        else:
            tmp=plan.with_suffix('.partial');tmp.write_text(json.dumps(keys,indent=2)+'\n');tmp.replace(plan)
        subprocess.run([sys.executable,str(root/'common/evaluation/language_batch.py'),str(i),'--model','30b','--url',url,
                        '--keys-file',str(plan),'--request-timeout','1200'],check=True)
with sqlite3.connect(run/'checkpoints/batch_30b.sqlite') as db:
    for i,keys in [(8,ami),(9,probe)]:
        assert set(keys)<=set(db.execute('select condition,meeting,utterance from jobs where experiment=?',(i,)))
base=json.loads((gguf.DEST/'astra_panel_complete.json').read_text())
assert base['committed']==282
with sqlite3.connect(gguf.DEST/'30b.sqlite') as db:
    keys={(m,u) for m,u in [(json.loads(p.read_text())['meeting_id'],json.loads(p.read_text())['utterance_id']) for p in (gguf.DEST/'astra_context').glob('*_base10.json')]}
    results=set(db.execute('select meeting_id,utterance_id,condition from records'))
    assert len(keys)==47 and all((m,u,c) in results for m,u in keys for c in ['base10','ctx0','ctx3','ctx20','ctx30','full'])
tmp=mark.with_suffix('.partial');tmp.write_text(json.dumps(dict(context=282,full_array=55,physical_whole=19))+'\n');tmp.replace(mark)
