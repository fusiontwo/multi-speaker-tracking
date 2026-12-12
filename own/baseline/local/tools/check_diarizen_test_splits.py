"""Measure the test corpus statistics from the raw-audio headers and the scored RTTMs."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import soundfile as sf


base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
data = root/'data'
official = root/'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test'
# Table I test columns: recordings, minimum and maximum speakers, hours, minutes per recording.
published = dict(AMI=(16,3,4,9.1,34.1), AISHELL4=(20,5,7,12.7,38.2),
                 AliMeeting=(20,2,4,10.8,32.4), nsf=(160,3,7,16.7,6.3),
                 msdwild=(490,2,4,9.9,1.2), ramc=(43,2,2,20.6,28.8),
                 voxconverse=(232,1,21,43.5,11.3))
results = {}
for name, expected in published.items():
    if name == 'AMI':
        manifest = json.loads((data/'ami/manifest.json').read_text())
        files = {r['session']:data/'ami'/r['file'] for r in manifest if r['channel']=='sdm'}
        reference = official/name/'rttm'
    elif name in ('AliMeeting','AISHELL4'):
        reference = official/name/'rttm'
        uids = [line.split()[0] for line in (official/name/'wav.scp').read_text().splitlines()]
        folder = data/('alimeeting/far' if name=='AliMeeting' else 'aishell4/test/wav')
        files = {uid:folder/(uid+'.flac') for uid in uids}
    elif name == 'voxconverse':
        manifest = json.loads((data/name/'manifest.json').read_text())
        files = {r['uid']:data/name/'audio'/(r['uid']+'.flac') for r in manifest}
        reference = root/'outputs/diarizen-voxconverse/reference.txt'
    else:
        folder = data/'diarization-benchmarks'/name
        manifest = json.loads((folder/'manifest.json').read_text())
        files = {r['uid']:Path(r['file']) for r in manifest}
        reference = (data/'diarizen-nsf-reference' if name=='nsf' else folder)/'rttm'
    speakers = defaultdict(set)
    for line in reference.read_text().splitlines():
        fields = line.split()
        if fields:
            speakers[fields[1]].add(fields[7])
    assert set(files) == set(speakers)
    records = []
    for uid,path in sorted(files.items()):
        info = sf.info(path)
        records.append(dict(uid=uid,frames=info.frames,sample_rate=info.samplerate,
                            duration_s=info.frames/info.samplerate, speakers=len(speakers[uid])))
    duration = sum(r['duration_s'] for r in records)
    counts = [r['speakers'] for r in records]
    measured = (len(records),min(counts),max(counts),duration/3600,duration/60/len(records))
    rounded = [round(v,1) for v in measured]
    results[name] = dict(published=expected, observed=measured, matches_at_printed_precision=[v==p for v,p in zip(rounded,expected)],
                         reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),recordings=records)
    print(name,expected,measured,results[name]['matches_at_printed_precision'])
(base/'evidence/inputs/diarizen-test-splits.json').write_text(json.dumps(results,indent=2)+'\n')
