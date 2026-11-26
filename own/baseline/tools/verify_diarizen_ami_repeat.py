"""Verify the inputs, outputs and per-recording DER of two complete DiariZen executions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from diarization_score_files import diarizen_score_file


base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
parser = argparse.ArgumentParser()
parser.add_argument('model',choices=['diarizen','diarizen-v2'])
parser.add_argument('--corpus', choices=('sdm','alimeeting','voxconverse','msdwild','ramc','nsf'), default='sdm')
args = parser.parse_args()
model = args.model


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


primary, repeat = model+'-'+args.corpus, model+'-independent-'+args.corpus
report_name = args.corpus
official_refs = root/'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test'
if args.corpus == 'sdm':
    primary, repeat = (('diarizen-gpu-batch4-sdm','diarizen-independent-sdm-3') if model=='diarizen'
                       else ('diarizen-v2-sdm','diarizen-v2-independent-sdm'))
    roster = {r['session']:r for r in json.loads((base/'evidence/inputs/ami-recordings.json').read_text()) if r['channel']=='sdm'}
    assert len(roster)==16
    for row in roster.values():
        assert sha(root/'data/ami'/row['file'])==row['sha256']
    ref, report_name = official_refs/'AMI/rttm', 'ami'
elif args.corpus == 'alimeeting':
    from verify_alimeeting import SHA256, pcm_hash
    dataset = root/'data/alimeeting'
    source = json.loads((dataset/'manifest.json').read_text())
    assert source['archive_sha256']==SHA256
    official = json.loads((base/'evidence/inputs/alimeeting-microphone1.json').read_bytes())
    assert official['archive_sha256']==SHA256 and official['channel']==0
    assert set(official['files'])=={r['file'] for r in source['files'] if r['channels']==8}
    roster = {}
    for row in source['files']:
        if row['channels'] != 8:
            continue
        path = dataset/row['file']
        selected = pcm_hash(path)
        assert selected['channels']==1 and selected['frames']==row['frames']
        member = official['files'][row['file']]
        assert member['member']==row['member'] and member['frames']==row['frames']
        assert member['original_wav_sha256']==row['original_wav_sha256']
        assert member['multichannel_pcm_sha256']==row['pcm_sha256'] and member['selected_pcm_sha256']==selected['pcm_sha256']
        if 'selected_pcm_sha256' in row:
            assert selected['pcm_sha256']==row['selected_pcm_sha256']
        roster[path.stem]=dict(sha256=sha(path), microphone1_pcm_sha256=selected['pcm_sha256'],
                               original_eight_channel_pcm_sha256=row['pcm_sha256'], original_wav_sha256=row['original_wav_sha256'])
    assert len(roster)==20
    ref = official_refs/'AliMeeting/rttm'
elif args.corpus == 'voxconverse':
    corpus = root/'data/voxconverse'
    origin = json.loads((base/'evidence/inputs/voxconverse-original-pcm.json').read_text())
    roster = {}
    for uid,row in origin['recordings'].items():
        assert sha(corpus/'audio'/(uid+'.flac')) == row['inference_flac_sha256']
        assert row['original_pcm_sha256']==row['inference_pcm_sha256'] and row['different_sample_values']==0
        roster[uid] = dict(sha256=row['inference_flac_sha256'])
    assert len(roster)==origin['files']==232
    ref = root/'outputs'/primary/'reference.txt'
    assert sha(ref)==sha(root/'outputs'/repeat/'reference.txt')
    verified = json.loads((base/'evidence/inputs/diarizen-vox-reference.json').read_text())
    assert sha(ref)==verified['scored_reference_sha256']
elif args.corpus == 'nsf':
    corpus = root/'data/diarization-benchmarks/nsf'
    roster = {r['uid']:r for r in json.loads((corpus/'manifest.json').read_bytes())}
    evidence = json.loads((base/'evidence/inputs/diarizen-nsf-challenge-eval.json').read_bytes())
    official = {r['uid']:r for r in evidence['rows']}
    assert len(roster)==evidence['recordings']==160 and roster.keys()==official.keys()
    assert evidence['all_mapped_turns_identical'] and evidence['meetings']==80
    refs = root/'data/diarizen-nsf-reference'
    ref = refs/'rttm'
    assert sha(ref)==evidence['scored_rttm_sha256']
    for uid,row in roster.items():
        assert sha(Path(row['file']))==row['sha256']==official[uid]['audio_sha256']
        assert sha(refs/(uid+'.rttm'))==official[uid]['scored_rttm_sha256']
else:
    corpus = root/'data/diarization-benchmarks'/args.corpus
    rows = json.loads((corpus/'manifest.json').read_text())
    roster = {r['uid']:r for r in rows}
    assert len(rows)==len(roster)=={'msdwild':490,'ramc':43}[args.corpus]
    for r in rows:
        assert sha(Path(r['file']))==r['sha256'] and sha(Path(r['ref']))==r['reference_sha256']
    ref = corpus/'rttm'
    ref_turns = sorted(line.split() for line in ref.read_bytes().splitlines() if line.strip())
    from_members = sorted(line.split() for r in rows for line in Path(r['ref']).read_bytes().splitlines() if line.strip())
    assert ref_turns==from_members
measurements = []
sessions = {}
for name,env in [(primary,'diarizen-gpu'),(repeat,'diarizen-independent')]:
    folder = root/'outputs'/name
    score = diarizen_score_file(folder,args.corpus,base)
    assert score and score.is_file()
    recorded = json.loads((folder/'recordings.json').read_text())
    records = {r['uri']:r for r in recorded}
    assert len(recorded)==len(records)==len(roster) and set(records)==set(roster)
    text = score.read_text()
    values = {parts[0]:float(parts[1]) for line in text.splitlines() if (parts:=line.split()) and parts[0] in roster}
    assert set(values)==set(roster)
    overall = float(re.search(r'^\*+ OVERALL \*+\s+([\d.]+)',text,re.M)[1])
    candidates = set((root/'logs').glob(name+'*.log'))
    if name=='diarizen-independent-voxconverse':
        candidates.update(root/'logs'/f for f in ('diarizen-vox-side.log','diarizen-vox-ramc-side.log'))
    logs = [p for p in sorted(candidates) if (str(root/'env'/env)+'/lib/') in p.read_text(errors='replace')]
    assert logs
    command = folder/'command.json'
    if command.exists():
        argv = json.loads(command.read_text())
        assert Path(argv[0]) == root/'env'/env/'bin/python' and argv[2:4] == [model,args.corpus]
    else:
        historical=json.loads((base/'evidence/inputs/diarizen-original-commands.json').read_bytes())[name]
        argv=historical['argv']
        assert historical['corroborating_log_sha256']==sha(root/'logs'/(name+'.log'))
        assert Path(argv[0])==root/'env'/env/'bin/python' and argv[2:4]==[model,args.corpus]
    measures = dict(name=name,environment=env,command=argv,score_sha256=sha(score),der_percent=overall,
                    raw_inference_log_sha256={p.name:sha(p) for p in logs},recordings_sha256=sha(folder/'recordings.json'))
    measures['recordings_by_device']={}
    for record in recorded:
        device=record.get('device','unrecorded')
        measures['recordings_by_device'][device]=measures['recordings_by_device'].get(device,0)+1
    measurements.append(measures)
    for uid,record in records.items():
        obs = folder/(uid+'.rttm')
        assert sha(obs) == record['output_sha256'] and record['input_sha256'] == roster[uid]['sha256']
        sessions.setdefault(uid,{'input_sha256':record['input_sha256']})[name]=dict(der_percent=values[uid],rttm_sha256=sha(obs),
                                                                                   device=record.get('device','unrecorded'))
for uid, data in sessions.items():
    a = root/'outputs'/primary/(uid+'.rttm')
    b = root/'outputs'/repeat/(uid+'.rttm')
    assert not a.samefile(b)
    data['delta_pp']=data[repeat]['der_percent']-data[primary]['der_percent']
    data['identical_rttm']=data[repeat]['rttm_sha256']==data[primary]['rttm_sha256']
    if not data['identical_rttm']:
        turns = [Counter(path.read_text().splitlines()) for path in (a,b)]
        differences = [turns[0]-turns[1], turns[1]-turns[0]]
        data['rttm_turns'] = dict(total=[sum(t.values()) for t in turns],
                                  unmatched_count=[sum(t.values()) for t in differences],
                                  first_unmatched_lines=[sorted(t.elements())[:4] for t in differences])
    if args.corpus == 'alimeeting':
        data.update({name:value for name,value in roster[uid].items() if name!='sha256'})
release=json.loads((base/'locks/hub.json').read_text())
assets={}
for component in [model,'embedding']:
    for file,entry in release[component]['files'].items():
        if 'sha256' in entry:
            assert sha(root/'models'/component/file)==entry['sha256']
            assets[component+'/'+file]=entry['sha256']
assert assets
report = dict(model=model,revision=release[model]['revision'],artifact_sha256=assets,reference_sha256=sha(ref),
              runs=measurements,identical_outputs=sum(d['identical_rttm'] for d in sessions.values()),
              max_abs_DER_delta_pp=max(abs(d['delta_pp']) for d in sessions.values()),meetings=sessions)
(base/'evidence/inputs'/f'{model}-{report_name}-pair.json').write_text(json.dumps(report,indent=2)+'\n')
print(measurements[0]['der_percent'],measurements[1]['der_percent'],report['identical_outputs'],report['max_abs_DER_delta_pp'])
