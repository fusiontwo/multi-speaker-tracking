"""Compare the release benchmark's native annotations to its own serialized AMI output."""
import argparse
import csv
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
if args.independent:
    primary = root / 'outputs' / ('community-benchmark-' + args.mode)
    first_score = json.loads(community_score_file(primary).read_text())
    first_protocol = json.loads((primary/'protocol.json').read_text())
    assert first_protocol['python'] == str(root/'env/community/bin/python')
    assert result['protocol']['python'] == str(root/'env/community-independent/bin/python')
    for key in ('source_commit','benchmark_sha256','mode','uem_sha256','device','metric','num_speakers','optimize'):
        assert first_protocol[key] == result['protocol'][key]
    for filename in ('database.yml','test.lst','test.uem'):
        before = (primary/'protocol'/filename).read_text().replace(str(primary),'{run}')
        after = (folder/'protocol'/filename).read_text().replace(str(folder),'{run}')
        assert before == after
    def per_meeting(directory, report):
        with (directory/report['official_csv']).open(newline='') as stream:
            source = csv.reader(stream)
            headers, units = next(source), next(source)
            der_index = list(zip(headers, units)).index(('diarization error rate','%'))
            assert next(source)[0] == 'item'
            return {fields[0]:float(fields[der_index]) for fields in source if fields[0] != 'TOTAL'}
    first = {r['uri']:r for r in json.loads((primary/'recordings.json').read_text())}
    first_der, repeat_der = per_meeting(primary, first_score), per_meeting(folder, score)
    assert set(first) == first_der.keys() == repeat_der.keys() == {r['uri'] for r in roster}
    differences = []
    for r in roster:
        uid = r['uri']
        initial = first[uid]
        for key in ('source','input_sha256','reference_sha256'):
            assert initial[key] == r[key]
        assert not (primary/initial['observation_file']).samefile(folder/r['observation_file'])
        differences.append(dict(uri=uid, rttm_identical=r['output_sha256']==initial['output_sha256'],
                                primary_DER_percent=first_der[uid],repeat_DER_percent=repeat_der[uid],
                                delta_pp=repeat_der[uid]-first_der[uid]))
    result['paired_execution'] = dict(primary_python=first_protocol['python'], repeat_python=result['protocol']['python'],
        primary_csv_sha256=first_score['csv_sha256'], repeat_csv_sha256=score['csv_sha256'],
        identical_rttms=sum(r['rttm_identical'] for r in differences),
        max_absolute_DER_delta_pp=max(abs(r['delta_pp']) for r in differences), per_meeting=differences)
(base/'evidence/inputs'/(name+'.json')).write_text(json.dumps(result,indent=2)+'\n')
print(name,score['DER_percent'],rounded,flush=True)
