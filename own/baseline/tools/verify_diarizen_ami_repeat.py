"""Check both independent AMI SDM raw executions, their scored files and per-meeting DER."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from diarization_score_files import diarizen_score_file


base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
parser = argparse.ArgumentParser()
parser.add_argument('model',choices=['diarizen','diarizen-v2'])
model = parser.parse_args().model
primary, repeat = (('diarizen-gpu-batch4-sdm','diarizen-independent-sdm-3') if model=='diarizen'
                   else ('diarizen-v2-sdm','diarizen-v2-independent-sdm'))
roster = {r['session']:r for r in json.loads((base/'evidence/inputs/ami-recordings.json').read_text()) if r['channel']=='sdm'}
assert len(roster)==16


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


for r in roster.values():
    assert sha(root/'data/ami'/r['file'])==r['sha256']
measurements = []
sessions = {}
for name,env in [(primary,'diarizen-gpu'),(repeat,'diarizen-independent')]:
    folder = root/'outputs'/name
    score = diarizen_score_file(folder,'sdm',base)
    assert score and score.is_file()
    records = {r['uri']:r for r in json.loads((folder/'recordings.json').read_text())}
    assert len(records)==len(roster) and set(records)==set(roster)
    text = score.read_text()
    values = {parts[0]:float(parts[1]) for line in text.splitlines() if (parts:=line.split()) and parts[0] in roster}
    assert set(values)==set(roster)
    overall = float(re.search(r'^\*+ OVERALL \*+\s+([\d.]+)',text,re.M)[1])
    logs = [p for p in sorted((root/'logs').glob(name+'*.log')) if (str(root/'env'/env)+'/lib/') in p.read_text(errors='replace')]
    assert logs
    command = folder/'command.json'
    if command.exists():
        argv = json.loads(command.read_text())
        assert Path(argv[0]) == root/'env'/env/'bin/python' and argv[2:4] == [model,'sdm']
    else:
        argv = None
    measures = dict(name=name,environment=env,command=argv,score_sha256=sha(score),der_percent=overall,
                    raw_inference_log_sha256={p.name:sha(p) for p in logs},recordings_sha256=sha(folder/'recordings.json'))
    measurements.append(measures)
    for uid,record in records.items():
        obs = folder/(uid+'.rttm')
        assert sha(obs) == record['output_sha256'] and record['input_sha256'] == roster[uid]['sha256']
        sessions.setdefault(uid,{'input_sha256':record['input_sha256']})[name]=dict(der_percent=values[uid],rttm_sha256=sha(obs))
for uid, data in sessions.items():
    a = root/'outputs'/primary/(uid+'.rttm')
    b = root/'outputs'/repeat/(uid+'.rttm')
    assert not a.samefile(b)
    data['delta_pp']=data[repeat]['der_percent']-data[primary]['der_percent']
    data['identical_rttm']=data[repeat]['rttm_sha256']==data[primary]['rttm_sha256']
release=json.loads((base/'locks/hub.json').read_text())
assets={}
for component in [model,'embedding']:
    for file,entry in release[component]['files'].items():
        if 'sha256' in entry:
            assert sha(root/'models'/component/file)==entry['sha256']
            assets[component+'/'+file]=entry['sha256']
assert assets
ref = root/'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AMI/rttm'
report = dict(model=model,revision=release[model]['revision'],artifact_sha256=assets,reference_sha256=sha(ref),
              runs=measurements,identical_outputs=sum(d['identical_rttm'] for d in sessions.values()),
              max_abs_DER_delta_pp=max(abs(d['delta_pp']) for d in sessions.values()),meetings=sessions)
(base/'evidence/inputs'/(model+'-ami-pair.json')).write_text(json.dumps(report,indent=2)+'\n')
print(measurements[0]['der_percent'],measurements[1]['der_percent'],report['identical_outputs'],report['max_abs_DER_delta_pp'])
