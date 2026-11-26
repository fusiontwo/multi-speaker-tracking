"""Compare full independent PhaseCoder inferences and the prespecified diagnostic scores."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


parser = argparse.ArgumentParser()
parser.add_argument('corpus', choices=('rsl', 'locata'))
args = parser.parse_args()
base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
evidence = base/'evidence/inputs'
rsl = args.corpus == 'rsl'
count = 80 if rsl else 31
corpus = root/'data'/('rsl2019-origin' if rsl else 'locata')
primary = root/'outputs'/f'phase-{args.corpus}-fractional'
repeat = primary.with_name(primary.name+'-independent')
config = read(repeat/'command.json')
assert config['python']==str(root/'env/phasecoder-independent/bin/python')
assert config['fractional_pcm'] and not config['pilot'] and config['reused_pilot'] is None
assert config['manifest_sha256']==sha(corpus/'manifest.json')
layout = read(primary/'layout.json')
assert layout==read(repeat/'layout.json') and layout['layout']=='release jnp.repeat'
files = read(corpus/'manifest.json')
if rsl:
    key, audio_sha = 'file', 'raw_sha256'
    roster = {Path(r['member']).name:r['sha256'] for r in files['files']}
    assert read(primary/'array-geometry.json')==read(repeat/'array-geometry.json')
else:
    key, audio_sha = 'source', 'input_sha256'
    roster = {r['file']:r['sha256'] for r in files if r['file'].endswith('/audio_array_benchmark2.wav')}
first = {r[key]:r for r in read(primary/'recordings.json')}
second = {r[key]:r for r in read(repeat/'recordings.json')}
assert first.keys()==second.keys()==roster.keys() and len(roster)==count
rows = []
for uid, expected in sorted(roster.items()):
    a,b = first[uid],second[uid]
    assert a[audio_sha]==b[audio_sha]==expected==sha(corpus/uid)
    assert a['channels']==b['channels'] and a['frames']==b['frames'] and b['fractional_pcm']
    assert 'pilot_source' not in b
    ap,bp = primary/a['output'],repeat/b['output']
    assert not os.path.samefile(ap,bp) and a['sha256']==sha(ap) and b['sha256']==sha(bp)
    with np.load(ap,allow_pickle=False) as left,np.load(bp,allow_pickle=False) as right:
        x,y = left['azimuth'],right['azimuth']
    assert x.shape==y.shape==(a['frames'],38) and np.isfinite(x).all() and np.isfinite(y).all()
    rows.append(dict(recording=uid,frames=len(x),audio_sha256=expected,primary_sha256=a['sha256'],
                     independent_sha256=b['sha256'],max_abs=float(np.max(np.abs(x-y))),
                     changed_probabilities=int(np.count_nonzero(x!=y)),
                     changed_direction=int(np.count_nonzero(x[:,:37].argmax(1)!=y[:,:37].argmax(1))),
                     changed_class=int(np.count_nonzero(x.argmax(1)!=y.argmax(1)))))
if rsl:
    def masks(folder):
        return {(r['file'],r['mode']):r['mask_sha256'] for r in read(folder/'webrtc-diagnostic.json')['records']}
    first_masks = masks(primary)
    assert first_masks==masks(repeat) and len(first_masks)==4*count
    paper_comparison = evidence/'phase-rsl-appendix-directions.json'
    separate = repeat/'conditional.json'
    first_report,second_report = read(paper_comparison),read(separate)
    assert first_report['angle_bins_degrees']==second_report['angle_bins_degrees']
    values = dict(primary=first_report['modes'],independent=second_report['modes'])
else:
    paper_comparison = evidence/'phase-locata-appendix-directions.json'
    separate = repeat/'single-active-diagnostic.json'
    first_report,second_report = read(paper_comparison),read(separate)
    assert first_report==read(primary/'single-active-diagnostic.json')
    assert first_report['angle_bins_degrees']==second_report['angle_bins_degrees']
    fields = ('equal_split_average','per_split','summary')
    values = {tag:{k:r[k] for k in fields} for tag,r in [('primary',first_report),('independent',second_report)]}
report = dict(recordings=len(rows),frames=sum(r['frames'] for r in rows),classes=38,
              max_abs_probability_difference=max(r['max_abs'] for r in rows),
              changed_probabilities=sum(r['changed_probabilities'] for r in rows),
              changed_direction=sum(r['changed_direction'] for r in rows),changed_class=sum(r['changed_class'] for r in rows),
              command=config,model=layout,primary_diagnostics_sha256=sha(paper_comparison),
              independent_diagnostics_sha256=sha(separate),metrics=values,rows=rows)
if not rsl:
    import soundfile as sf

    manifest = {r['file']:r for r in files}
    geometry_counts, speech_counts = Counter(),Counter()
    task2 = []
    for uid in sorted(roster):
        if '/task2/' not in uid:
            continue
        directory = Path(uid).parent
        poses = sorted((corpus/directory).glob('position_source_*.txt'))
        info = sf.info(corpus/uid)
        active = []
        for pose in poses:
            stem = pose.stem.removeprefix('position_source_')
            path = pose.with_name(f'VAD_benchmark2_{stem}.txt')
            assert sha(pose)==manifest[str(directory/pose.name)]['sha256']
            assert sha(path)==manifest[str(directory/path.name)]['sha256']
            with path.open() as stream:
                assert stream.readline().strip()=='VAD'
                labels=np.fromstring(stream.read(),dtype=np.int8,sep=' ')
            assert len(labels)==info.frames and np.isin(labels,[0,1]).all()
            active.append(labels)
        speaking=sum(int(labels.any()) for labels in active)
        geometry_counts[len(poses)]+=1
        speech_counts[speaking]+=1
        task2.append(dict(source=uid,position_tracks=len(poses),tracks_with_speech=speaking,
                          maximum_simultaneous_annotated_speakers=int(np.sum(active,axis=0).max())))
    assert len(task2)==15
    report['task2_source_counts']=dict(position_tracks=dict(sorted(geometry_counts.items())),
                                     tracks_with_speech=dict(sorted(speech_counts.items())),rows=task2)
    records = {r['source']:r for r in first_report['per_recording']}
    assert records.keys() == roster.keys() and records == {r['source']:r for r in second_report['per_recording']}
    def split_average(omitted):
        splits = []
        for split in ('dev','eval'):
            selected = [row for uid,row in records.items() if uid != omitted and uid.startswith(split+'/')]
            n = sum(r['evaluated_centers'] for r in selected)
            splits.append((math.fsum(r['external_vad_error_sum'] for r in selected)/n,
                           100*sum(r['external_vad_correct'] for r in selected)/n))
        return dict(MAE_deg=(splits[0][0]+splits[1][0])/2, Acc10_percent=(splits[0][1]+splits[1][1])/2)
    baseline = split_average(None)
    assert math.isclose(baseline['MAE_deg'],first_report['equal_split_average']['external_vad_37_class_MAE_deg'])
    assert math.isclose(baseline['Acc10_percent'],first_report['equal_split_average']['external_vad_37_class_Acc10_percent'])
    candidates = {uid:split_average(uid) for uid in sorted(records) if '/task2/' in uid}
    assert len(candidates) == 15
    published = dict(MAE_deg=7.44, Acc10_percent=86.96)
    report['task2_omission_diagnostic'] = dict(
        scope='All 15 possible omissions evaluated on fixed single-active-center decisions; no roster selected.',
        full_31=baseline, published=published, leave_one_out=candidates,
        ranges={k:[min(r[k] for r in candidates.values()),max(r[k] for r in candidates.values())] for k in published},
        minimum_absolute_delta={k:min(abs(r[k]-v) for r in candidates.values()) for k,v in published.items()},
        candidates_within_tolerance_for_both=sum(all(abs(row[k]-v)<=.1 for k,v in published.items()) for row in candidates.values()))
target = evidence/f'phase-{args.corpus}-independent.json'
target.write_text(json.dumps(report,indent=2)+'\n')
print({k:v for k,v in report.items() if k not in ('command','rows','metrics','task2_omission_diagnostic')})
