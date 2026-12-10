"""Attribute unmatched AMI tracks to reference silence, single-speaker time and overlap."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

from pyannote.core import Segment, Timeline
from pyannote.database.util import load_rttm

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
inputs = base / 'evidence/inputs'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seconds_by_activity(track, reference, hypothesis, matched_labels):
    reference = {k:v.support() for k,v in reference.items()}
    hypothesis = {k:v.support() for k,v in hypothesis.items()}
    total = defaultdict(float)
    speakers = defaultdict(float)
    first = None
    for span in track.support():
        edges = {span.start,span.end}
        events = defaultdict(list)
        for kind, streams in (('ref',reference),('hyp',hypothesis)):
            for label, timeline in streams.items():
                for segment in timeline.crop(span,mode='intersection'):
                    edges.update((segment.start,segment.end))
                    events[segment.start].append((kind,label,True))
                    events[segment.end].append((kind,label,False))
        live = {'ref':set(),'hyp':set()}
        positions = sorted(edges)
        for a,b in zip(positions, positions[1:]):
            for kind,label,on in events[a]:
                if on: live[kind].add(label)
                else: live[kind].discard(label)
            refs = sorted(live['ref'])
            part = 'silence' if not refs else 'single' if len(refs)==1 else 'overlap'
            total[part] += b-a
            if len(refs)==1:
                speaker, = refs
                speakers[speaker] += b-a
                if matched_labels.get(speaker) in live['hyp']:
                    total['single_with_assigned_hypothesis'] += b-a
                else:
                    total['single_without_assigned_hypothesis'] += b-a
            if first is None:
                first = dict(start=a,end=b,reference=refs,other_hypotheses=sorted(live['hyp']))
    for k in ('silence','single','overlap','single_with_assigned_hypothesis','single_without_assigned_hypothesis'):
        total.setdefault(k,0.)
    duration = track.support().duration()
    assert math.isclose(total['silence']+total['single']+total['overlap'],duration,abs_tol=1e-7)
    assert math.isclose(total['single_with_assigned_hypothesis']+total['single_without_assigned_hypothesis'],total['single'],abs_tol=1e-7)
    return dict(duration_s=duration,seconds=dict(total),reference_single_speaker_seconds=dict(speakers),first_interval=first)


def controls():
    timeline = lambda *bounds: Timeline([Segment(a,b) for a,b in bounds])
    ref = {'A':timeline((1,4)),'B':timeline((3,5))}
    hyp = {'0':timeline((2,3))}
    example = seconds_by_activity(timeline((0,5)),ref,hyp,{'A':'0','B':'1'})
    assert example['seconds'] == dict(silence=1.,single=3.,overlap=1.,single_with_assigned_hypothesis=1.,
                                      single_without_assigned_hypothesis=2.)
    assert example['reference_single_speaker_seconds'] == {'A':2.,'B':1.}
    return example


def main():
    unit = json.loads((inputs/'nemo-ami-unmatched-tracks.json').read_bytes())
    matrix_path = inputs/'nemo-count-region-matrix.json'
    matrix = json.loads(matrix_path.read_bytes())['matrix']
    measurements = []
    for row in matrix:
        if row['dataset'] not in ('AMI Test SDM','AMI Test MHM'):
            continue
        channel = 'sdm' if row['dataset']=='AMI Test SDM' else 'ihm'
        latency = row['latency'].removesuffix(' s')
        stem = 'sdm-tiled' if (channel,latency)==('sdm','30.4') else channel+'-'+latency
        folders = [root/'outputs'/('nemo-'+prefix+stem) for prefix in ('','independent-')]
        if (channel,latency)==('sdm','30.4'):
            folders[1] = root/'outputs/nemo-independent-sdm-30.4'
        old = unit[folders[0].name]
        per_run = []
        for folder in folders:
            roster = {Path(r['audio_filepath']).stem:r for r in map(json.loads,(folder/'audio.jsonl').read_bytes().splitlines())}
            assert len(roster)==16
            recordings = []
            for entry in old['count_errors']:
                uid = entry['uid']
                ref_file = Path(roster[uid]['rttm_filepath'])
                hyp_file = folder/'rttm'/(uid+'.rttm')
                assert digest(ref_file)==entry['reference_sha256'] and digest(hyp_file)==entry['hypothesis_sha256']
                ref = load_rttm(ref_file)[uid]
                hyp = load_rttm(hyp_file)[uid]
                inverse = {ref_label:hyp_label for hyp_label,ref_label in entry['optimal_hyp_to_ref'].items()}
                region = Segment(roster[uid]['offset'],roster[uid]['offset']+roster[uid]['duration'])
                ref_streams = {k:ref.label_timeline(k).crop(region,mode='intersection') for k in ref.labels()}
                hyp_streams = {k:hyp.label_timeline(k).crop(region,mode='intersection') for k in hyp.labels()}
                details = []
                for track in entry['unmatched']:
                    key = track['label']
                    others = {k:v for k,v in hyp_streams.items() if k!=key}
                    info = seconds_by_activity(hyp_streams[key],ref_streams,others,inverse)
                    assert math.isclose(info['duration_s'],track['duration_s'],abs_tol=1e-6)
                    details.append(dict(label=key,segments=track['segment_count'],peak=track['peak_probability'],**info))
                recordings.append(dict(uid=uid,reference_count=entry['reference_count'],hypothesis_count=entry['predicted_count'],
                                       reference_sha256=digest(ref_file),hypothesis_sha256=digest(hyp_file),unmatched=details))
            per_run.append(recordings)
        assert per_run[0]==per_run[1]
        measurements.append(dict(channel=channel,latency=latency,runs=[p.name for p in folders],recordings=per_run[0]))
    assert len(measurements)==8
    result=dict(synthetic=controls(),count_matrix_sha256=digest(matrix_path),
                retained_probability_audit_sha256=digest(inputs/'nemo-ami-unmatched-tracks.json'),
                scope='Time intersected with forced reference and manifest bounds. Mapping is the existing optimal whole-session label assignment. Author hypotheses are unavailable.',
                measured=measurements)
    (inputs/'nemo-ami-extra-track-attribution.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for row in measurements:
        if (row['channel'],row['latency'])==('sdm','0.32'):
            for record in row['recordings']:
                print(record['uid'],[(t['label'],t['seconds'],t['reference_single_speaker_seconds']) for t in record['unmatched']])

if __name__=='__main__':
    controls()
    main()
