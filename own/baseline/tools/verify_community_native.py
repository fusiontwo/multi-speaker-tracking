"""Compare the native raw-audio benchmark with previously measured serialized-RTTM controls."""
import hashlib
import json
from pathlib import Path

from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
out = root/'outputs'
pilot = out/'community-native-pilot'
read = lambda p: json.loads(p.read_text())
config = read(pilot/'protocol.json')
measured = read(pilot/'score.json')
row, = read(pilot/'recordings.json')
uid = row['uri']
native = pilot/row['observation_file']
legacy = out/'community-msdwild'/(uid+'.rttm')
assert config['pilot'] and measured['in_memory'] and measured['scorer'] == 'DiarizationErrorRate'
def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
def labels(p):
    speakers = {}
    rows = []
    for line in p.read_text().splitlines():
        r = line.split()
        speaker = speakers.setdefault(r[7],len(speakers))
        rows.append([r[1],r[3],r[4],speaker])
    return rows
assert labels(native) == labels(legacy)
hyp = load_rttm(native)[uid]
ref = load_rttm(pilot/'protocol/truth'/(uid+'.rttm'))[uid]
uem = load_uem(pilot/'protocol/test.uem')[uid]
metric = DiarizationErrorRate()
rounded = 100*metric(ref,hyp,uem=uem)
controls = {}
for mode in ('sdm','ihm','alimeeting','aishell4-preload','msdwild','ava'):
    folder = out/('community-'+mode)
    old = folder/'score-greedy.json'
    if not old.is_file():
        old = folder/'score.json'
    data = read(old)
    assert data['scorer'] == 'GreedyDiarizationErrorRate'
    corrected = folder/'score-hungarian-rttm.json'
    other = read(corrected)
    assert other['scorer'] == 'DiarizationErrorRate'
    controls[mode] = dict(recordings=len(read(folder/'recordings.json')),
        greedy_rttm=data['DER_percent'], optimal_rttm=other['DER_percent'],
        greedy_sha256=sha(old), optimal_sha256=sha(corrected))
result = dict(official_repository='https://github.com/pyannote/pyannote-audio', source=config['source_commit'],
    benchmark_module_sha256=config['benchmark_sha256'], metric='DiarizationErrorRate on live speaker_diarization',
    pilot=dict(recording=uid, input_sha256=row['input_sha256'], reference_sha256=row['reference_sha256'],
        native_der=measured['DER_percent'], rounded_rttm_der=rounded, difference_pp=rounded-measured['DER_percent'],
        turns=len(labels(native)), same_turns_up_to_speaker_permutation=True, native_sha256=sha(native),
        earlier_sha256=sha(legacy), official_csv_sha256=measured['csv_sha256']),
    archived_controls=controls)
(base/'evidence/inputs/community-benchmark-scorer.json').write_text(json.dumps(result,indent=2)+'\n')
print(result['pilot'])
