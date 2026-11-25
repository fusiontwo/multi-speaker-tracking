"""Verify the first and independent AISHELL-4 full runs and preserve their per-meeting differences."""
import hashlib
import json
from pathlib import Path
import re


base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
ref = root / 'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AISHELL4/rttm'
refs = {}
for line in ref.read_text().splitlines():
    fields = line.split()
    refs.setdefault(fields[1], set()).add(fields[7])


def read(name, score_name):
    dest = root / 'outputs' / name
    records = {r['uri']: r for r in json.loads((dest / 'recordings.json').read_text())}
    prep = {r['uri']: r for r in map(json.loads, (dest / 'preprocessing.jsonl').read_text().splitlines())}
    report = (dest / score_name).read_text()
    summary = re.search(r'^\*+ OVERALL \*+\s+([\d.]+)', report, re.M)
    scores = {f[0]: float(f[1]) for f in map(str.split, report.splitlines()) if f and f[0] in refs}
    assert set(records) == set(prep) == set(scores) == set(refs) and len(records) == 20
    data = {}
    for uid, r in records.items():
        output = (dest / (uid + '.rttm')).read_bytes()
        assert hashlib.sha256(output).hexdigest() == r['output_sha256']
        assert r['input_sha256'] == prep[uid]['lossless_sha256']
        data[uid] = dict(raw_sha256=prep[uid]['source_sha256'], mono_sha256=r['input_sha256'],
                         rttm_sha256=r['output_sha256'], speakers=len({line.split()[7] for line in output.splitlines()}),
                         DER=scores[uid])
    return float(summary[1]), data


first, primary = read('diarizen-aishell4-sox', 'dscore-precise.txt')
second, repeat = read('diarizen-independent-aishell4', 'dscore.txt')
rows = []
for uid in sorted(refs):
    a, b = primary[uid], repeat[uid]
    assert a['raw_sha256'] == b['raw_sha256']
    rows.append(dict(uid=uid, reference_speakers=len(refs[uid]), primary=a, independent=b, DER_delta_pp=b['DER']-a['DER']))
report = dict(target_DER=9.8, tolerance_pp=0.10, primary_DER=first, independent_DER=second,
              reference_sha256=hashlib.sha256(ref.read_bytes()).hexdigest(), rows=rows)
(base / 'evidence/inputs/diarizen-aishell-independent.json').write_text(json.dumps(report, indent=2) + '\n')
print(first, second, max(rows, key=lambda r: abs(r['DER_delta_pp']))['uid'])
