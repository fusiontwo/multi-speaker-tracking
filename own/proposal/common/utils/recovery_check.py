"""Verify durable records before resuming a run after a host reboot."""
import csv, hashlib, json, os, sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path
root=Path(__file__).resolve().parents[2]
rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
run=root/'runs'/rid
out=lambda i:next((root/'experiments').glob(f'E{i:02}_*'))/'results'/rid
record={'time':datetime.now().astimezone().isoformat(),'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'sqlite':{},'json':{},'partial_files':[]}
for p in sorted({*run.joinpath('checkpoints').rglob('*.sqlite'),*(p for i in range(15) for p in out(i).rglob('*.sqlite'))}):
    db=sqlite3.connect('file:'+str(p)+'?mode=ro',uri=True)
    msg=db.execute('pragma integrity_check').fetchall()
    assert msg==[('ok',)],(p,msg)
    tables=[r[0] for r in db.execute("select name from sqlite_master where type='table'")]; counts={}
    for t in tables:
        assert t.isidentifier()
        counts[t]=db.execute('select count(*) from '+t).fetchone()[0]
    record['sqlite'][str(p.relative_to(root))]=counts;db.close()
for i in range(15):
    counts=Counter()
    for p in out(i).rglob('*'):
        if p.suffix=='.partial':record['partial_files'].append(str(p.relative_to(root)))
        if p.suffix=='.json':
            json.loads(p.read_bytes());counts['json']+=1
        elif p.suffix=='.jsonl':
            with p.open() as f:
                for line in f:
                    if line.strip():json.loads(line);counts['jsonl_rows']+=1
    record['json'][f'E{i:02}']=dict(counts)
record['original_prediction_checks']={}
spec=json.loads((out(0)/'provenance.json').read_text())
bases={'Qwen':'llm-only/comparison-30b/results/30b','Astra':'llm-only/frontier/results','Spatial':'spatial-only/results','Acoustic':'acoustic-only/results','Qwen4B':'llm-only/results'}
for m,loc in bases.items():
    p=root/loc/'predictions.csv';value=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
    assert value==spec[m]['predictions_sha256']
    with p.open() as f: rows=list(csv.DictReader(f))
    assert len({(r['meeting_id'],r['utterance_id']) for r in rows})==len(rows)==902
    record['original_prediction_checks'][m]=value
dest=run/'environment'/('recovery_'+record['boot_id']+'.json')
dest.write_text(json.dumps(record,indent=2)+'\n')
print(record['sqlite'],record['partial_files'],flush=True)
