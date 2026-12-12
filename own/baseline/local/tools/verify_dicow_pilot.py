"""Require identical released and memory-fixed token-scoring outputs on the raw 30s pilot."""
import csv
import hashlib
import json
from pathlib import Path

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
earlier=root/'outputs/dicow-paper-pilot-3'
corrected=root/'outputs/dicow-paper-ctc-fixed-pilot'
results={}
for name in ('ref.json','tcp_wer_hyp.json','tc_orc_wer_hyp.json','all_session_wer.csv'):
    old=list(earlier.rglob(name))
    new=list(corrected.rglob(name))
    assert len(old)==len(new)==1
    a,b=old[0],new[0]
    if name.endswith('.json'):
        assert json.loads(a.read_bytes())==json.loads(b.read_bytes())
    else:
        with a.open() as f,b.open() as g:
            left=list(csv.DictReader(f));right=list(csv.DictReader(g))
        assert len(left)==len(right)==1
        for key in left[0]:
            if key.endswith('_json'):continue
            assert left[0][key]==right[0][key],key
        assert int(left[0]['tcp_errors'])==32 and int(left[0]['tcp_length'])==111
    results[name]=dict(before_sha256=hashlib.sha256(a.read_bytes()).hexdigest(),after_sha256=hashlib.sha256(b.read_bytes()).hexdigest())
(base/'evidence/inputs/dicow-ctc-pilot.json').write_text(json.dumps(results,indent=2)+'\n')
