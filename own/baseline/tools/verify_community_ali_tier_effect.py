"""Isolate the AliMeeting reference speaker namespace at the release mapping and RTTM boundary."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import json

from pyannote.audio.pipelines.utils.diarization import SpeakerDiarizationMixin
from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate

from ramc_reference_components import base, out, inputs, read, sha
sys.path.insert(0,str(base/'recipes'))
from alimeeting_tier_reference import root, revision, write_reference


def timelines(annotation):
    result = defaultdict(list)
    for s,_,label in annotation.itertracks(yield_label=True):
        result[label].append((f'{s.start:.3f}',f'{s.duration:.3f}'))
    return {name:tuple(sorted(turns)) for name,turns in result.items()}


def mapped(ref, hyp):
    _, mapping = SpeakerDiarizationMixin.optimal_mapping(ref,hyp,return_mapping=True)
    return hyp.rename_labels(mapping={k:mapping.get(k,k) for k in hyp.labels()})


def compare_raw_pilot():
    uid = 'R8004_M8006_MS805'
    run = out/'community-ali-plaquet-tier-pilot'
    baseline = out/'community-benchmark-independent-alimeeting'
    expected = read(inputs/'community-alimeeting-tier-effect-pilot.json')['meetings'][uid]
    validated = read(inputs/'community-alimeeting-tier-raw-pilot.json')
    protocol = read(run/'protocol.json')
    assert protocol['pilot'] and protocol['pilot_uri']==uid and protocol['alimeeting_tier_names']
    record, = read(run/'recordings.json')
    assert record['uri']==uid and validated['recordings']==1 and validated['run']==run.name
    assert record['input_sha256']==expected['input_sha256']
    assert record['reference_sha256']==expected['original_reference_sha256']
    reference = run/'protocol/truth'/(uid+'.rttm')
    assert sha(reference)==record['reference_sha256']
    traces = [p/'native-details'/(uid+'.json') for p in [baseline,run]]
    assert [sha(p) for p in traces]==[expected['trace_sha256'],record['unrounded_annotation_and_score_sha256']]
    before,after = [read(p)['segments'] for p in traces]
    source_names = {label for *_,label in after}
    restored = mapped(load_rttm(reference)[uid],annotation_from_segments(uid,before))
    wanted = [[s.start,s.end,track,label] for s,track,label in restored.itertracks(yield_label=True)]
    native = validated['DER_percent']
    other = 100*expected['components']['tier_native']['diarization error rate']
    assert set(source_names)==set(expected['source_speakers']) and len(set(map(str,source_names)))==len(source_names)
    rttm = run/record['observation_file']
    assert sha(rttm)==record['output_sha256']
    result=dict(run=str(run),uri=uid,input_sha256=record['input_sha256'],reference_sha256=sha(reference),
                validated_native_score_sha256=sha(inputs/'community-alimeeting-tier-raw-pilot.json'),
                execution_sha256={n:sha(run/n) for n in ('command.json','protocol.json','recordings.json','score.json')},
                original_segments_after_tier_mapping=len(wanted),new_raw_segments=len(after),exact_segments_equal=after==wanted,
                predicted_and_raw_rttm_sha256=[expected['source_rttm_sha256'],sha(rttm)],
                raw_native_DER_percent=native,raw_minus_fixed_output_native_pp=native-other,
                raw_serialized_DER_percent=validated['serialized_rttm_DER_percent'],
                raw_speakers=sorted(source_names,key=str),scope='New raw-audio inference for one affected meeting.')
    (inputs/'community-alimeeting-tier-raw-comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['exact_segments_equal'],native,result['raw_serialized_DER_percent'])


def annotation_from_segments(uid,segments):
    result=Annotation(uri=uid)
    for start,end,track,label in segments:
        result[Segment(start,end),track]=label
    return result


def main(pilot):
    uid_pilot = 'R8004_M8006_MS805'
    run = out/'community-benchmark-independent-alimeeting'
    direct = out/'community-alimeeting'
    pair = read(inputs/'community-alimeeting-independent-full-native.json')
    assert pair['paired_run']['matched_counts']==dict(same_segments=20,same_components=20,same_rttm=20)
    converted = {row['uid']:row for row in read(inputs/'community-alimeeting-plaquet-textgrid-full.json')['rows']}
    raw = {row['uri']:row for row in read(run/'recordings.json')}
    old_runs = {row['uri']:row for row in read(direct/'recordings.json')}
    repo = root/'src/community'
    historical = root/'src/community-benchmark-20250814'
    releases = [read(run/'protocol.json')['source_commit'],subprocess.check_output(
        ['git','-C',historical,'rev-parse','HEAD'],text=True).strip()]
    assert releases[1]=='365704d3364f2d71e9b1aced6cca4ddbea6d3e6c'
    sources = []
    for src,version in zip((repo,historical),releases,strict=True):
        driver = src/'src/pyannote/audio/__main__.py'
        pipeline = src/'src/pyannote/audio/pipelines/speaker_diarization.py'
        for f in (driver,pipeline):
            assert f.read_bytes()==subprocess.check_output(['git','-C',src,'show',version+':'+str(f.relative_to(src))])
        bench = driver.read_text().split('def benchmark(',1)[1]
        write = bench.index('speaker_diarization.write_rttm(')
        score = bench.index('_ = metric(',write)
        assert 'speaker_diarization,' in bench[score:score+190] and 'load_rttm' not in bench[write:score]
        assert 'mapping = {key: mapping.get(key, key) for key in diarization.labels()}' in pipeline.read_text()
        sources.append(dict(commit=version,benchmark_sha256=sha(driver),pipeline_sha256=sha(pipeline)))
    regions=load_uem(run/'protocol/test.uem')
    metrics={k:DiarizationErrorRate() for k in ('numeric_native','numeric_saved_rttm','tier_native','tier_saved_rttm')}
    rows={}
    with TemporaryDirectory() as tmp:
        for uid in ([uid_pilot] if pilot else sorted(raw)):
            record=raw[uid]
            trace=run/'native-details'/(uid+'.json')
            assert sha(trace)==record['unrounded_annotation_and_score_sha256']
            detail=read(trace)
            hyp=annotation_from_segments(uid,detail['segments'])
            numeric_path=run/'protocol/truth'/(uid+'.rttm')
            tier_path=Path(tmp)/(uid+'.rttm')
            write_reference(uid,tier_path)
            assert sha(numeric_path)==record['reference_sha256'] and sha(tier_path)==converted[uid]['converted_rttm_sha256']
            numeric_ref,tier_ref=(load_rttm(p)[uid] for p in (numeric_path,tier_path))
            assert sorted(timelines(numeric_ref).values())==sorted(timelines(tier_ref).values())
            assert all(not label.isdecimal() for label in tier_ref.labels())
            neutral=direct/(uid+'.rttm')
            assert sha(neutral)==old_runs[uid]['output_sha256'] and record['input_sha256']==old_runs[uid]['input_sha256']
            direct_labels=timelines(load_rttm(neutral)[uid])
            recorded=timelines(hyp)
            same=sorted(direct_labels.values())==sorted(recorded.values())
            if same:
                ids={turns:int(name.removeprefix('SPEAKER_')) for name,turns in direct_labels.items()}
                assert len(ids)==len(direct_labels)
                original=hyp.rename_labels(mapping={name:ids[turns] for name,turns in recorded.items()})
            else:
                # Independent source-only inference differed on these meetings. Re-map only the saved exact segments.
                assert all(isinstance(name,str) for name in recorded)
                original=hyp
            previous=mapped(numeric_ref,original)
            assert previous==hyp
            restored=mapped(tier_ref,original)
            assert sorted(timelines(restored).values())==sorted(recorded.values())
            before=run/record['observation_file']
            assert sha(before)==record['output_sha256'] and hyp.to_rttm()==before.read_text()
            after=Path(tmp)/'serialized.rttm'
            after.write_text(restored.to_rttm())
            components={}
            for key,ref,pred in [('numeric_native',numeric_ref,hyp),('numeric_saved_rttm',numeric_ref,load_rttm(before)[uid]),
                                 ('tier_native',tier_ref,restored),('tier_saved_rttm',tier_ref,load_rttm(after)[uid])]:
                components[key]=metrics[key](ref,pred,uem=regions[uid],detailed=True)
            assert components['numeric_native']==detail['components']
            for k in detail['components']:
                assert math.isclose(components['numeric_native'][k],components['tier_native'][k],abs_tol=1e-8)
            rows[uid]=dict(input_sha256=record['input_sha256'],trace_sha256=sha(trace),direct_rttm_sha256=sha(neutral),
                           source_only_labels_matched_by_timeline=same,original_reference_sha256=sha(tier_path),
                           numeric_speakers=hyp.labels(),source_speakers=restored.labels(),
                           numeric_rttm_sha256=sha(before),source_rttm_sha256=sha(after),components=components)
    assert rows[uid_pilot]['source_only_labels_matched_by_timeline']
    result=dict(scope='Same decoded speaker intervals; actual upstream reference mapping, two label namespaces, two serialization paths.',
                published_der=20.3,reference_converter_commit=revision,implementations=sources,meetings=rows,
                DER_percent={k:100*abs(v) for k,v in metrics.items()})
    (inputs/('community-alimeeting-tier-effect'+('-pilot' if pilot else '')+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(len(rows),result['DER_percent'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--pilot',action='store_true')
    mode.add_argument('--verify-raw-pilot',action='store_true')
    args=parser.parse_args()
    if args.verify_raw_pilot:
        compare_raw_pilot()
    else:
        main(args.pilot)
