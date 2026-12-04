"""Finish one frozen panel in the existing quantized 4B journal under the shared worker."""
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from language_batch import RID,ROOT,dest,run

study = int(sys.argv[1]) if len(sys.argv)>1 else 9
if study == 9:
    rows = json.loads((dest(9)/'ten_speaker_probe/language_requests.json').read_text())
    keys = {(r['condition'],r['meeting_id'],r['utterance_id']) for r in rows}
    marker = dest(9)/'ten_speaker_probe/4b_panel_complete.json'
    assert len(keys)==len(rows)==19
elif study == 8:
    sources = json.loads((dest(8)/'recordings.json').read_text())
    rows = json.loads((dest(8)/'language_requests.json').read_text())
    keys = {('base10',r['meeting_id'],r['utterance_id']) for r in rows if sources[r['meeting_id']]['array']}
    assert len(keys)==55
    replay = json.loads((dest(8)/'earnings16/language_requests.json').read_text())
    keys.update((r['condition'],r['meeting_id'],r['utterance_id']) for r in replay)
    assert len(keys)==72
    marker = dest(8)/'array_and_earnings_4b_ready.json'
else:
    raise ValueError(study)
with sqlite3.connect(run/'checkpoints/batch_4b-control.sqlite') as db:
    existing=set(db.execute('select condition,meeting,utterance from jobs where experiment=?',(study,)))
missing=len(keys-existing)
cmd = [sys.executable, str(Path(__file__).with_name('language_batch.py')), str(study),
       '--model','4b-control','--threads','2','--limit',str(missing)]
if missing:
    subprocess.run(cmd, check=True)
with sqlite3.connect(run/'checkpoints/batch_4b-control.sqlite') as db:
    available = set(db.execute('select condition,meeting,utterance from jobs where experiment=?',(study,)))
if keys <= available:
    p = marker
    tmp = p.with_suffix('.partial')
    tmp.write_text(json.dumps({'expected':len(keys),'checked':len(keys & available),'model':'Qwen 4B Q4'})+'\n')
    tmp.replace(p)
