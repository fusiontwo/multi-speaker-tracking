"""Check the native microphone-1 pilot and compare its output with the preserved downmix."""
import hashlib
import json
from pathlib import Path

import yaml
from pyannote.database.util import load_rttm,load_uem
from pyannote.metrics.diarization import DiarizationErrorRate

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
pilot=root/'outputs/community-aishell-channel1-native-pilot'
control=root/'outputs/community-aishell4-preload'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
origin=read(base/'evidence/inputs/community-aishell-channel.json')
cfg=read(pilot/'protocol.json')
registry=pilot/'protocol/database.yml'
assert cfg['registry_sha256']==origin['pilot_registry_sha256']==sha(registry)
test=yaml.safe_load(registry.read_text())['Protocols']['Evalaishell4']['SpeakerDiarization']['Benchmark']['test']
assert test['channel']==0 and cfg['pilot'] and cfg['records']==1 and cfg['device']=='cpu'
record,=read(pilot/'recordings.json')
uid=record['uri']
earlier,=(r for r in read(control/'recordings.json') if r['uri']==uid)
assert uid==origin['pilot_uri'] and record['input_sha256']==earlier['input_sha256']==origin['rows'][uid]['original_sha256']
truth=pilot/'protocol/truth'/(uid+'.rttm')
assert sha(truth)==record['reference_sha256']
reference=load_rttm(truth)[uid]
uem=load_uem(pilot/'protocol/test.uem')[uid]
measured=read(pilot/'score.json')
assert measured['in_memory'] and measured['csv_sha256']==sha(pilot/measured['official_csv'])
outputs={}
for key,path,digest in [('microphone1',pilot/record['observation_file'],record['output_sha256']),
                        ('downmix',control/(uid+'.rttm'),earlier['output_sha256'])]:
    assert sha(path)==digest
    prediction=load_rttm(path)[uid]
    score=100*DiarizationErrorRate()(reference,prediction,uem=uem)
    outputs[key]=dict(DER_from_exported_RTTM_percent=score,turns=len(prediction),RTTM_sha256=digest)
report=dict(uri=uid,source_sha256=record['input_sha256'],reference_sha256=sha(truth),uem_sha256=cfg['uem_sha256'],
            native=measured,per_input=outputs,registry_sha256=sha(registry),microphone=1)
(base/'evidence/inputs/community-aishell-channel-pilot.json').write_text(json.dumps(report,indent=2)+'\n')
print(report,flush=True)
