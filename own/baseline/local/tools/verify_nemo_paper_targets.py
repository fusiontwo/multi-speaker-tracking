"""Read the eight per-dataset DER columns in the original paper and compare the release card."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
pdf = root/'docs/nemotron.pdf'
card = root/'models/nemotron/README.md'
digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
papers = json.loads((base/'evidence/paper-files.json').read_text())
assert [r['sha256'] for r in papers if r['file']==pdf.name] == [digest]
paper = subprocess.check_output(['pdftotext','-layout',pdf,'-'],text=True)
table = paper.split('Table 1. DER (%)',1)[1].split('Reported using the original/default',1)[0]
header = ('System', 'Latency', 'DH3', 'CH', 'Ali-Near', 'Ali-Far', 'AMI-MHM', 'AMI-SDM', 'NSF1-MHM', 'NSF1-SC')
assert any(line.split()==list(header) for line in table.splitlines())
datasets = ('DIHARD III','CALLHOME-Part2','AliMeeting Test Near','AliMeeting Test Far',
            'AMI Test MHM','AMI Test SDM','NOTSOFAR1 MHM','NOTSOFAR1 SC')
paper_targets = {}
for line in table.splitlines():
    if line.strip().startswith('Nemotron 3 Diarization'):
        fields = line.strip().removeprefix('Nemotron 3 Diarization').split()
        assert len(fields)==10 and fields[1]=='s' and fields[0] not in paper_targets
        paper_targets[fields[0]] = dict(zip(datasets,map(float,fields[2:]),strict=True))
assert set(paper_targets)=={'30.4','1.04','0.32'}
card_targets = {}
section = None
for line in card.read_text().splitlines():
    if line.startswith('#'):
        section = line.removeprefix('#### ').strip()
    if section not in datasets or not line.startswith('| `Nemotron-3-Diarization`'):
        continue
    fields = [v.strip().replace('**','') for v in line.strip('|').split('|')]
    latency, = re.findall(r'^(\d+\.\d+) s$',fields[1])
    column = card_targets.setdefault(latency,{})
    assert section not in column
    column[section] = float(fields[-3])
assert set(card_targets)=={'30.4','1.04','0.64','0.32'} and all(set(r)==set(datasets) for r in card_targets.values())
assert all(values==card_targets[latency] for latency,values in paper_targets.items())
report = dict(paper='2611.12246v1', pdf_sha256=digest, model_card_sha256=hashlib.sha256(card.read_bytes()).hexdigest(),
              table=1, metric='DER_percent', paper_targets=paper_targets, additional_release_card_DER=card_targets['0.64'])
(base/'evidence/inputs/nemo-paper-table1.json').write_text(json.dumps(report,indent=2)+'\n')
print('24 identical paper/card DER values. Eight additional DER values appear at 0.64 s on the release card.')
