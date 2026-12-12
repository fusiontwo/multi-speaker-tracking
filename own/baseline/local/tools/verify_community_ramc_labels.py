"""Measure annotation effects with identical new RAMC predictions and the official evaluation regions."""
import csv
import hashlib
import json
from pathlib import Path

from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
run = root/'outputs/community-benchmark-ramc'
inputs = json.loads((run/'recordings.json').read_text())
score = json.loads((run/'score.json').read_text())
protocol = json.loads((run/'protocol.json').read_text())
native_csv = run/score['official_csv']
assert hashlib.sha256(native_csv.read_bytes()).hexdigest() == score['csv_sha256']
with native_csv.open() as stream:
    table = list(csv.reader(stream))
native = {row[0]:float(row[1]) for row in table if row[0].startswith('CTS-')}
assert protocol['records'] == len(native) == len(inputs) == 43
uem_file, = (run/'protocol').glob('*.uem')
regions = load_uem(uem_file)
assert hashlib.sha256(uem_file.read_bytes()).hexdigest() == protocol['uem_sha256']
metrics = [DiarizationErrorRate(collar=0, skip_overlap=False) for _ in range(2)]
rows = []
for item in inputs:
    uid = item['uri']
    raw = Path(item['source'])
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == item['input_sha256']
    ref_file = run/'protocol/truth'/(uid+'.rttm')
    pred_file = run/item['observation_file']
    assert hashlib.sha256(pred_file.read_bytes()).hexdigest() == item['output_sha256']
    assert hashlib.sha256(ref_file.read_bytes()).hexdigest() == item['reference_sha256']
    reference = load_rttm(ref_file)[uid]
    prediction = load_rttm(pred_file)[uid]
    assert 'G00000000' in reference.labels() and len(reference.labels()) == 3
    participants = reference.subset([s for s in reference.labels() if s != 'G00000000'])
    original, restricted = [100*metric(ref, prediction, uem=regions[uid])
                            for metric,ref in zip(metrics,(reference,participants))]
    rows.append(dict(uid=uid, raw_sha256=item['input_sha256'], rttm_sha256=item['output_sha256'],
                     reference_sha256=item['reference_sha256'], reported_live_der=native[uid],
                     serialized_der=original, participants_only_der=restricted))
original, restricted = [100*abs(metric) for metric in metrics]
report = dict(recordings=len(rows), uem_sha256=protocol['uem_sha256'], published_der=20.8,
              official_csv_sha256=score['csv_sha256'], official_live_der=score['DER_percent'],
              serialized_der=original, serialization_delta_pp=original-score['DER_percent'],
              participants_only_der=restricted, removing_placeholder_delta_pp=restricted-original,
              placeholder='G00000000', rows=rows)
(base/'evidence/inputs/community-ramc-reference-control.json').write_text(json.dumps(report,indent=2)+'\n')
print({k:v for k,v in report.items() if k!='rows'})
