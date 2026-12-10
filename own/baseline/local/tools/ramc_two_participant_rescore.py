"""Re-score the stored RAMC test outputs against the two-participant reference (no inference).

    python3 tools/ramc_two_participant_rescore.py

Reference: .artifacts/data/ramc-speaker-reference (publisher RTTM rows without the placeholder G00000000), the definition
shown in evidence/inputs/ramc-official-reference-definition.json.  Each run is scored by its own installation:
  DiariZen   official recipe line  score.py -r <reference rttm> -s <system rttm ...> --collar 0   (no UEM, as in run_stage.sh)
  Community  pyannote.metrics DiarizationErrorRate(collar=0, skip_overlap=False) with the benchmark UEM of the stored run,
             on the RTTM the official benchmark wrote and, where the run kept it, on the unrounded in-memory annotation.
Writes evidence/inputs/ramc-two-participant-rescore.json and one new text file per DiariZen run folder.
"""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
out = root/'outputs'
reference = root/'data/ramc-speaker-reference'
definition = json.loads((base/'evidence/inputs/ramc-official-reference-definition.json').read_bytes())
placeholder = json.loads((base/'evidence/inputs/ramc-placeholder.json').read_bytes())
G = 'G00000000'


def sha(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


assert definition['pyannote_benchmark_protocol']['regions']['all']['disagree_B'] == 0
uids = sorted(placeholder['rows'])
assert len(uids) == 43 and sha(reference/'rttm') == placeholder['participant_rttm_sha256']
for uid in uids:
    assert sha(reference/f'{uid}.rttm') == placeholder['rows'][uid]['participant_rttm_sha256']
runs = {}

for name in ('diarizen-ramc', 'diarizen-independent-ramc', 'diarizen-v2-ramc', 'diarizen-v2-independent-ramc'):
    run = out/name
    records = {r['uri']: r for r in json.loads((run/'recordings.json').read_bytes())}
    assert sorted(records) == uids
    systems = [run/f'{uid}.rttm' for uid in uids]
    for uid, path in zip(uids, systems):
        assert sha(path) == records[uid]['output_sha256']
    python = json.loads((run/'command.json').read_bytes())[0]
    assert Path(python).parent.parent.name == ('diarizen-independent' if 'independent' in name else 'diarizen-gpu')
    command = [python, str(root/'src/diarizen/dscore/score.py'), '-r', str(reference/'rttm'), '-s', *map(str, systems), '--collar', '0']
    text = subprocess.check_output(command+['--n_digits', '15'], text=True)
    target = run/'dscore-two-participants.txt'
    if target.exists():  # dscore's auxiliary columns vary in the 15th digit between calls; DER and JER must not
        columns = lambda t: [line.split()[:3] for line in t.splitlines() if line.startswith(('CTS-', '*** OVERALL'))]
        assert columns(target.read_text()) == columns(text)
        text = target.read_text()
    else:
        target.write_text(text)
    rows = [line.split() for line in text.splitlines() if line.startswith('CTS-')]
    assert sorted(r[0] for r in rows) == uids
    overall = re.search(r'^\*+ OVERALL \*+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)', text, re.M)
    registered = float(re.search(r'^\*+ OVERALL \*+\s+([\d.]+)', (run/'dscore.txt').read_text(), re.M)[1])
    runs[name] = dict(python=python, scorer='dscore score.py --collar 0, no UEM (recipes/diar_ssl/run_stage.sh L87-90)',
                      scorer_sha256=sha(root/'src/diarizen/dscore/score.py'), recordings=len(rows),
                      DER_percent=float(overall[1]), JER_percent=float(overall[2]),
                      publisher_reference_DER_percent_two_digits=registered, score_file=str(target.relative_to(out)),
                      score_sha256=sha(target),
                      system_rttm_sha256=hashlib.sha256(''.join(records[u]['output_sha256'] for u in uids).encode()).hexdigest())

program = r'''
import json, sys
from pathlib import Path
from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate
run, reference = map(Path, sys.argv[1:3])
records = json.loads((run/'recordings.json').read_bytes())
uem_file, = (run/'protocol').glob('*.uem')
regions = load_uem(uem_file)
keys = ('total', 'correct', 'missed detection', 'false alarm', 'confusion')
result = {}
for source in ('benchmark_rttm', 'in_memory'):
    if source == 'in_memory' and not (run/'native-details').is_dir():
        continue
    for truth_name in ('publisher', 'participants'):
        total = dict.fromkeys(keys, 0.0)
        for item in records:
            uid = item['uri']
            published = load_rttm(run/'protocol/truth'/(uid+'.rttm'))[uid]
            truth = published if truth_name == 'publisher' else load_rttm(reference/(uid+'.rttm'))[uid]
            assert len(truth.labels()) == (3 if truth_name == 'publisher' else 2)
            if truth_name == 'participants':
                turns = lambda a: sorted((s.start, s.end, who) for s, _, who in a.itertracks(yield_label=True))
                assert turns(truth) == turns(published.subset([s for s in published.labels() if s != 'G00000000']))
            if source == 'benchmark_rttm':
                system = load_rttm(run/item['observation_file'])[uid]
            else:
                system = Annotation(uri=uid)
                for start, end, track, label in json.loads((run/'native-details'/(uid+'.json')).read_bytes())['segments']:
                    system[Segment(start, end), track] = label
            detail = DiarizationErrorRate(collar=0.0, skip_overlap=False)(truth, system, uem=regions[uid], detailed=True)
            for key in keys:
                total[key] += detail[key]
        total['DER_percent'] = 100*(total['missed detection']+total['false alarm']+total['confusion'])/total['total']
        result[source+':'+truth_name] = total
print(json.dumps(result))
'''
for name in ('community-benchmark-ramc', 'community-benchmark-independent-ramc'):
    run = out/name
    protocol = json.loads((run/'protocol.json').read_bytes())
    records = json.loads((run/'recordings.json').read_bytes())
    assert sorted(r['uri'] for r in records) == uids
    for item in records:
        assert sha(run/item['observation_file']) == item['output_sha256']
    uem, = (run/'protocol').glob('*.uem')
    assert sha(uem) == protocol['uem_sha256']
    score = json.loads((run/'score.json').read_bytes())
    scores = json.loads(subprocess.check_output([protocol['python'], '-c', program, str(run), str(reference)], text=True,
                                                env={'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '2', 'PATH': '/usr/bin:/bin'}))
    if 'in_memory:publisher' in scores:  # the unrounded annotation reproduces the official benchmark value
        assert abs(scores['in_memory:publisher']['DER_percent']-score['DER_percent']) < 1e-9
    runs[name] = dict(python=protocol['python'], scorer='pyannote.metrics DiarizationErrorRate(collar=0, skip_overlap=False), benchmark UEM',
                      uem_sha256=protocol['uem_sha256'], recordings=len(records), official_benchmark_DER_percent=score['DER_percent'],
                      scores=scores, system_rttm_sha256=hashlib.sha256(''.join(r['output_sha256'] for r in sorted(
                          records, key=lambda r: r['uri'])).encode()).hexdigest())

result = dict(reference=dict(folder=str(reference.relative_to(root)), sha256=placeholder['participant_rttm_sha256'], recordings=43,
                             definition='evidence/inputs/ramc-official-reference-definition.json',
                             definition_sha256=sha(base/'evidence/inputs/ramc-official-reference-definition.json')),
              runs=runs, tool_sha256=sha(__file__), command=[sys.executable, 'tools/ramc_two_participant_rescore.py'])
(base/'evidence/inputs/ramc-two-participant-rescore.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
for name, run in runs.items():
    print(name, run.get('DER_percent') or {k: round(v['DER_percent'], 6) for k, v in run['scores'].items()})
