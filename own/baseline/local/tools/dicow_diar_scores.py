"""Read the authors' intermediate DiariZen metrics from full, freshly aligned cutsets."""
import gzip
import hashlib
import json
from pathlib import Path
import re

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
sets=[('ami-sdm',16,10.4,.38,'dicow-align-ami','ami/ami-sdm_cutset_test'),
      ('ami-ihm',16,21.9,.69,'dicow-ami-ihm-masks','dicow-ami-ihm'),('nsf',160,12.6,.37,'dicow-nsf-masks','dicow-nsf')]
for name,n,der,msce in [('lsmix-1',2620,12.2,0.),('lsmix-2',2620,13.2,.01),('lsmix-3',2620,21.7,.67),
                         ('libri2-both',3000,9.1,0.),('libri2-clean',3000,12.9,0.),('libri3-both',3000,27.6,.99),
                         ('libri3-clean',3000,29.6,.94)]:
    sets.append((name,n,der,msce,'dicow-align-'+name,name))
rows=[]
for name,n,der,msce,log,filename in sets:
    p=root/'data/manifests-diar'/(filename+'.jsonl.gz')
    row=dict(dataset=name,expected_recordings=n,DER_paper=der,MSCE_paper=msce)
    for f in [root/'logs'/(log+'.log'),root/'logs'/(log+'-cpu.log')]:
        if not f.is_file() or not p.is_file():continue
        txt=f.read_text()
        d=re.search(r'^DER: ([\d.]+), Miss: ([\d.]+), FA: ([\d.]+), Conf: ([\d.]+)',txt,re.M)
        m=re.search(r'^MSCE: ([\d.]+)$',txt,re.M)
        if d and m:
            with gzip.open(p,'rt') as inp:ids=[json.loads(s)['id'] for s in inp]
            assert len(ids)==len(set(ids))==n
            row.update(DER_percent_as_printed=100*float(d[1]),miss_percent_as_printed=100*float(d[2]),
                       false_alarm_percent_as_printed=100*float(d[3]),confusion_percent_as_printed=100*float(d[4]),
                       MSCE_observed=float(m[1]),
                       cutset_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),log_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
            break
    rows.append(row)
(base/'evidence/inputs/dicow-diarization-intermediates.json').write_text(json.dumps(rows,indent=2)+'\n')
