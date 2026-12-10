"""Verify the first and independent AISHELL-4 full runs and preserve their per-meeting differences."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--model', choices=('diarizen', 'diarizen-v2'), default='diarizen')
model = parser.parse_args().model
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


first_name = model + '-aishell4-sox'
second_name = model + '-independent-aishell4'
first_score = 'dscore-precise.txt' if (root / 'outputs' / first_name / 'dscore-precise.txt').is_file() else 'dscore.txt'
first, primary = read(first_name, first_score)
second, repeat = read(second_name, 'dscore.txt')
rows = []
for uid in sorted(refs):
    a, b = primary[uid], repeat[uid]
    assert a['raw_sha256'] == b['raw_sha256']
    rows.append(dict(uid=uid, reference_speakers=len(refs[uid]), primary=a, independent=b, DER_delta_pp=b['DER']-a['DER']))
report = dict(target_DER=9.8 if model == 'diarizen' else 10.1, tolerance_pp=0.10, primary_DER=first, independent_DER=second,
              reference_sha256=hashlib.sha256(ref.read_bytes()).hexdigest(), rows=rows)
focus = max(rows, key=lambda r: abs(r['DER_delta_pp']))['uid']
control = root / 'outputs' / (model + '-sox-single-recording-score-control')
control.mkdir(exist_ok=True)
scorer = root / 'src/diarizen/dscore/score.py'
hypotheses = [root/'outputs'/(second_name if uid == focus else first_name)/(uid+'.rttm')
             for uid in sorted(refs)]
cmd = list(map(str, [root/'env/diarizen-independent/bin/python', scorer, '-r', ref, '-s', *hypotheses,
                     '--collar', '0', '--n_digits', '15']))
identity = dict(command=cmd, scorer_sha256=hashlib.sha256(scorer.read_bytes()).hexdigest(),
                hypothesis_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in hypotheses])
command_file = control/'command.json'
if command_file.exists():
    assert json.loads(command_file.read_text()) == identity
else:
    command_file.write_text(json.dumps(identity, indent=2)+'\n')
score_file = control/'dscore.txt'
if not score_file.exists():
    pending = score_file.with_suffix('.pending')
    with pending.open('w') as stream:
        subprocess.run(cmd, stdout=stream, check=True)
    pending.replace(score_file)
value = float(re.search(r'^\*+ OVERALL \*+\s+([\d.]+)', score_file.read_text(), re.M)[1])
report['single_hypothesis_substitution'] = dict(uid=focus, unchanged_primary_hypotheses=19,
                                              DER=value, shift_pp=value-first, complete_run_shift_pp=second-first,
                                              scorer_output_sha256=hashlib.sha256(score_file.read_bytes()).hexdigest())
(base / 'evidence/inputs' / (model + '-aishell-independent.json')).write_text(json.dumps(report, indent=2) + '\n')
print(first, second, max(rows, key=lambda r: abs(r['DER_delta_pp']))['uid'])
