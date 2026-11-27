"""Evaluate AliMeeting TextGrid conversion against published per-meeting and current native evidence."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate, GreedyDiarizationErrorRate
import soundfile as sf

from ramc_reference_components import base, inputs, read, sha

ROOT = (base/'.artifacts').resolve()
REV = '5f1b1b33216d05afb121d629c58e418fc96e77bf'


def speaker_turns(annotation):
    turns = Counter()
    for speaker in annotation.labels():
        timeline = tuple(sorted((round(seg.start*1000), round(seg.end*1000))
                                for seg in annotation.label_timeline(speaker)))
        turns[timeline] += 1
    return turns


def evaluate(full):
    repo = ROOT/'src/plaquet-datasets-pyannote'
    files = ['alimeeting/setup.sh', 'alimeeting/database.yml', 'src/datasets_pyannote/rttm.py',
             'src/datasets_pyannote/cli/variant_matching.py', 'src/datasets_pyannote/uem.py']
    for name in files:
        assert (repo/name).read_bytes() == subprocess.check_output(['git','-C',repo,'show',REV+':'+name])
    # Load only the pure Python release used by the data preparation environment.
    init, = (ROOT/'env/data/lib').glob('python*/site-packages/textgrid/__init__.py')
    spec = importlib.util.spec_from_file_location('textgrid', init, submodule_search_locations=[str(init.parent)])
    module = importlib.util.module_from_spec(spec)
    sys.modules['textgrid'] = module
    spec.loader.exec_module(module)
    sys.path.insert(0,str(repo/'src'))
    from datasets_pyannote.rttm import textgrid_to_annotation

    run = ROOT/'outputs/community-benchmark-alimeeting'
    roster = {r['uri']:r for r in read(run/'recordings.json')}
    corpus = ROOT/'data/alimeeting'
    archive = read(corpus/'annotations.json')
    original = {Path(r['file']).stem:r for r in archive['files'] if r['file'].startswith('TextGrid/far/')}
    regions = load_uem(run/'protocol/test.uem')
    historical = next(r for r in read(inputs/'pyannote-scorer-protocol.json') if r['dataset']=='AliMeeting')
    for name, expected in historical['published_files'].items():
        assert sha(ROOT/'docs'/name)==expected
    old = load_rttm(ROOT/'docs/pyannote-v3-AliMeeting.rttm')
    printed = {p[0]:[float(v) for v in p[1:]] for line in (ROOT/'docs/pyannote-v3-AliMeeting.eval').read_text().splitlines()
               if (p:=line.split()) and p[0] in old}
    assert len(original)==20 and set(old)==set(printed)==set(regions)==set(roster)
    metrics = {name:(GreedyDiarizationErrorRate() if name.startswith('prior') else DiarizationErrorRate())
               for name in ('current_recipe','current_existing','prior_recipe','prior_existing')}
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        for uid in sorted(roster) if full else ['R8004_M8006_MS805']:
            original_id = uid.rsplit('_',1)[0]
            record = roster[uid]
            grid = corpus/original[original_id]['file']
            assert sha(grid)==original[original_id]['sha256']
            converted=textgrid_to_annotation(str(grid))
            assert converted.uri==original_id
            converted.uri=uid
            path=Path(tmp)/(uid+'.rttm')
            path.write_text(converted.to_rttm())
            truth=load_rttm(path)[uid]
            existing_path=run/'protocol/truth'/(uid+'.rttm')
            assert sha(existing_path)==record['reference_sha256']
            existing=load_rttm(existing_path)[uid]
            trace=run/'native-details'/(uid+'.json')
            assert sha(trace)==record['unrounded_annotation_and_score_sha256']
            source=Path(record['source'])
            assert sha(source)==record['input_sha256']
            audio=sf.info(source)
            region=regions[uid]
            interval,=region
            assert interval.start==0 and abs(interval.end-audio.frames/audio.samplerate)<1e-9
            raw=read(trace)
            current=Annotation(uri=uid)
            for start,end,track,label in raw['segments']:
                current[Segment(start,end),track]=label
            scores={name:metric(truth if name.endswith('recipe') else existing,
                                old[uid] if name.startswith('prior') else current,
                                uem=region,detailed=True) for name,metric in metrics.items()}
            assert scores['current_existing']==raw['components']
            components=['total','correct','false alarm','missed detection','confusion']
            errors={name:{c:scores[name][c]-printed[uid][i] for c,i in zip(components,[1,2,4,6,8],strict=True)}
                    for name in ('prior_existing','prior_recipe')}
            rows.append(dict(uid=uid,source_textgrid_sha256=sha(grid),existing_rttm_sha256=sha(existing_path),
                             converted_rttm_sha256=sha(path),trace_sha256=sha(trace),audio_sha256=sha(source),
                             turns=[len(existing),len(truth)],speaker_turn_lists_identical_ms=speaker_turns(existing)==speaker_turns(truth),
                             historical_component_errors_seconds=errors,scores=scores))
    result=dict(upstream_revision=REV,source_sha256={n:sha(repo/n) for n in files},grid_module_sha256=sha(init.parent/'textgrid.py'),
                corpus_sha256=archive['archive_sha256'],prior_release_revision=historical['revision'],records=len(rows),
                recordings_with_identical_speaker_timelines_ms=sum(r['speaker_turn_lists_identical_ms'] for r in rows),
                der_percent={k:100*abs(m) for k,m in metrics.items()},rows=rows,
                scope='Conversion and scoring control on saved hypotheses. Release 3.1 provides per-recording targets. Community-1 has aggregate targets.')
    out=inputs/('community-alimeeting-plaquet-textgrid-'+('full' if full else 'pilot')+'.json')
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(result['records'],result['recordings_with_identical_speaker_timelines_ms'],result['der_percent'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    evaluate(parser.parse_args().full)
