"""Compare the release JSON inverse to full-precision traces of completed raw runs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
from pyannote.audio import Pipeline
from pyannote.audio.core.task import Problem, Resolution, Specifications

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
sys.path.insert(0,str(base/'recipes'))
from community_recovery import annotation_from_release, exact_segments


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(folder, frames):
    config = json.loads((folder/'protocol.json').read_bytes())
    recording_path = folder/'recordings.json'
    score_path = folder/'score.json'
    score = json.loads(score_path.read_bytes())
    assert sha(folder/score['official_csv']) == score['csv_sha256']
    rows = json.loads(recording_path.read_bytes())
    assert len(rows)==config['records']
    count = 0
    for row in rows:
        uid = row['uri']
        observation = folder/row['observation_file']
        export = observation.parent.parent/'json'/(uid+'.json')
        native = folder/'native-details'/(uid+'.json')
        assert sha(native)==row['unrounded_annotation_and_score_sha256']
        assert sha(observation)==row['output_sha256']
        raw = json.loads(native.read_bytes())['segments']
        recovered = annotation_from_release(uid,json.loads(export.read_bytes())['diarization'],frames)
        if exact_segments(recovered)!=raw or observation.read_bytes()!=recovered.to_rttm().encode():
            raise ValueError(f'{folder.name}/{uid}: exact track or RTTM mismatch')
        count += len(raw)
    return dict(recordings=len(rows),turns=count,recordings_sha256=sha(recording_path),
                official_csv_sha256=score['csv_sha256'],source_commit=config['source_commit'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    with torch.serialization.safe_globals([Problem,Resolution,Specifications]):
        pipeline=Pipeline.from_pretrained(str(root/'models/community'))
    frame=pipeline._segmentation.model.receptive_field
    checks={}
    for name in args.runs:
        checks[name]=verify(root/'outputs'/name,frame)
        print(name,checks[name],flush=True)
    result=dict(checkpoint_sha256=sha(root/'models/community/segmentation/pytorch_model.bin'),
                grid=dict(start=frame.start,duration=frame.duration,step=frame.step),runs=checks,
                validation='Every binary64 boundary, track and typed speaker label matched the raw trace, with identical exported RTTM.')
    pending=args.output.with_suffix('.partial')
    pending.write_text(json.dumps(result,indent=2)+'\n')
    pending.replace(args.output)
