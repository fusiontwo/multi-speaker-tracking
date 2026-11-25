"""Compare the release benchmark's native annotations to its own serialized AMI output."""
import argparse
import hashlib
import json
from pathlib import Path

from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate
from diarization_score_files import community_score_file

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
parser = argparse.ArgumentParser()
parser.add_argument('mode',choices=('sdm','ihm'))
parser.add_argument('--independent',action='store_true')
args = parser.parse_args()
role = 'independent-' if args.independent else ''
name = 'community-benchmark-'+role+args.mode
folder = root/'outputs'/name
score = json.loads(community_score_file(folder).read_text())
roster = json.loads((folder/'recordings.json').read_text())
assert len(roster)==16
regions = load_uem(folder/'protocol/test.uem')
metric = DiarizationErrorRate()
for row in roster:
    uid = row['uri']
    predicted = folder/row['observation_file']
    correct = folder/'protocol/truth'/(uid+'.rttm')
    for key, path in [('output_sha256',predicted), ('reference_sha256',correct), ('input_sha256',Path(row['source']))]:
        with path.open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==row[key]
    metric(load_rttm(correct)[uid],load_rttm(predicted)[uid],uem=regions[uid])
rounded = 100*abs(metric)
result = dict(mode=args.mode,role='independent' if args.independent else 'primary',
              published_DER_percent={'sdm':19.9,'ihm':17.0}[args.mode],
              official=score,native_rttm_DER_percent=rounded,serialization_difference_pp=rounded-score['DER_percent'],
              protocol=json.loads((folder/'protocol.json').read_text()),recordings=roster)
(base/'evidence/inputs'/(name+'.json')).write_text(json.dumps(result,indent=2)+'\n')
print(name,score['DER_percent'],rounded,flush=True)
