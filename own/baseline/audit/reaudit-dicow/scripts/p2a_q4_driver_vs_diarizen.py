"""Re-audit phase 2a, question 4: the AMI SDM segment-driver RTTMs (release utils/diarizen_diar.py, batch 32, expandable_segments)
against the approved DiariZen s80-md batch-32 measurement of the same meetings (outputs/diarizen-b32-sdm = installation A,
outputs/diarizen-independent-b32-sdm = B), turn by turn with the file-id field ignored (the release driver writes <NA>; recipes/ami.py
the meeting id). Only finished driver attempts (passed record) are compared. Read-only; writes out/phase2a/q4_driver_vs_diarizen.json.
    python3 audit/reaudit-dicow/scripts/p2a_q4_driver_vs_diarizen.py"""
import json
from pathlib import Path
base = Path('/home/yereum/proj/multi-speaker/own/baseline')
out_dir = Path('/home/yereum/speech-official-XyMSS1/outputs')
turns = lambda p: sorted(tuple(l.split()[i] for i in (3, 4, 7)) for l in p.read_text().splitlines() if l.startswith('SPEAKER'))
res = {}
for inst, label in (('a', ''), ('b', '-b')):
    for ch in ('sdm',):
        rec_p = base/'evidence/inputs'/f'dicow-official-diarizen-driver{label}-dicow-ami-{ch}-diar-direct-ctc-native.json'
        rec = json.loads(rec_p.read_bytes())
        if not rec.get('passed'):
            res[f'{ch}:{inst}'] = dict(state='driver not finished/passed', attempt=rec.get('attempt'))
            continue
        drv = Path(rec['attempt'])/'rttm'
        rows = {}
        for ref_run in ('diarizen-b32-sdm', 'diarizen-independent-b32-sdm'):
            same = diff = 0
            detail = []
            for p in sorted(drv.glob('*.rttm')):
                meeting = p.stem.removeprefix('sdm_')
                q = out_dir/ref_run/f'{meeting}.rttm'
                if not q.is_file():
                    detail.append((meeting, 'missing in approved run')); diff += 1; continue
                a, b = turns(p), turns(q)
                if a == b:
                    same += 1
                else:
                    diff += 1
                    detail.append((meeting, len(a), len(b), len(set(a) ^ set(b))))
            rows[ref_run] = dict(identical_turns=same, differing=diff, detail=detail)
        res[f'{ch}:{inst}'] = dict(state='compared', attempt=rec['attempt'], rttm=len(list(drv.glob('*.rttm'))), against=rows)
(base/'audit/reaudit-dicow/out/phase2a/q4_driver_vs_diarizen.json').write_text(json.dumps(res, indent=1)+'\n')
print(json.dumps(res, indent=1))
