"""Extract the published final-model DERs and speaker-count columns from LS-EEND Tables IV–VI."""
import hashlib
import json
from pathlib import Path
import subprocess


base = Path(__file__).resolve().parents[1]
pdf = base/'.artifacts/docs/lseend.pdf'
paper_sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
index = json.loads((base/'evidence/paper-files.json').read_text())
assert [r['sha256'] for r in index if r['file']==pdf.name] == [paper_sha]
text = subprocess.check_output(['pdftotext','-raw',pdf,'-'],text=True)
rows = []
for number, title, dataset, ckpt, columns, cohorts in [
    ('IV','CALLHOME','CALLHOME Part 2','ch',[f'DER_{i}_spk_percent' for i in range(2,7)],
     ['8 kHz, 0.25 s collar, median filter']),
    ('V','DIHARD II','DIHARD II eval','dih2',['DER_at_most_4_spk_percent','DER_at_least_5_spk_percent'],
     ['8 kHz, no median filter','8 kHz, no median filter, oracle SAD']),
    ('VI','DIHARD III','DIHARD III eval','dih3',['DER_at_most_4_spk_percent','DER_at_least_5_spk_percent'],
     ['8 kHz, no median filter','8 kHz, no median filter, oracle SAD']),
]:
    table = text.split(f'TABLE {number}: DERs (%) on {title}.',1)[1].split('TABLE ',1)[0]
    columns = [*columns, 'DER_percent']
    expected_header = '2 3 4 5 6 all' if ckpt=='ch' else '≤ 4 ≥ 5 all'
    assert expected_header in table
    blocks = table.split('Online (with oracle SAD)')
    assert len(blocks) == len(cohorts)
    for block, condition in zip(blocks,cohorts,strict=True):
        line, = [s for s in block.splitlines() if s.startswith('LS-EEND (prop.) ')]
        latency, *values = map(float,line.removeprefix('LS-EEND (prop.) ').split())
        assert latency==1
        rows.append(dict(table=number,dataset=dataset,checkpoint=ckpt+'.ckpt',condition=condition,
                         latency_seconds=latency,metrics=dict(zip(columns,values,strict=True))))
report = dict(paper='2410.06670v2',pdf_sha256=paper_sha,units=rows)
(base/'evidence/inputs/lseend-real-paper-targets.json').write_text(json.dumps(report,indent=2)+'\n')
print(len(rows),sum(len(u['metrics']) for u in rows))
