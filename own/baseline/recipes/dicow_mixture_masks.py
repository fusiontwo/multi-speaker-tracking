"""Render mixed cuts with TS-ASR's audio path and invoke the released DiariZen model."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
parser=argparse.ArgumentParser()
parser.add_argument('reference',type=Path)
parser.add_argument('output',type=Path)
parser.add_argument('--expected',type=int,required=True)
parser.add_argument('--worker',action='store_true')
parser.add_argument('--worker-python',type=Path,default=root/'env/diarizen-gpu/bin/python')
args=parser.parse_args()

def digest(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

if args.worker:
    import torch
    import toml
    from diarizen.pipelines.inference import DiariZenPipeline
    from pyannote.audio.core.task import Resolution,Problem,Specifications
    with redirect_stdout(sys.stderr),torch.serialization.safe_globals([Resolution,Problem,Specifications,torch.torch_version.TorchVersion]):
        options=toml.load(root/'models/diarizen/config.toml')
        options['inference']['args']['batch_size']=4
        pipeline=DiariZenPipeline(root/'models/diarizen',str(root/'models/embedding/pytorch_model.bin'),config_parse=options)
    for line in sys.stdin:
        record=json.loads(line)
        with redirect_stdout(sys.stderr):
            result=pipeline(record['path'])
        output=args.output/(record['uid']+'.rttm')
        result.uri=record['uid']
        with output.with_suffix('.rttm.partial').open('w') as f:result.write_rttm(f)
        output.with_suffix('.rttm.partial').replace(output)
        print(json.dumps({'uid':record['uid'],'output_sha256':digest(output)}),flush=True)
    raise SystemExit(0)

from lhotse import CutSet
from lhotse.cut import MixedCut
args.output.mkdir(parents=True,exist_ok=True)
writer_lock=(args.output/'.mask.lock').open('a')
fcntl.flock(writer_lock,fcntl.LOCK_EX)
cuts=CutSet.from_file(args.reference)
assert len(cuts)==args.expected
rows=args.output/'recordings.jsonl'
records=[json.loads(line) for line in rows.read_text().splitlines()] if rows.exists() else []
done={r['uri']:r for r in records}
assert len(records)==len(done)
for uid,record in done.items():assert digest(args.output/(uid+'.rttm'))==record['output_sha256']
cmd=[str(args.worker_python),str(Path(__file__).resolve()),str(args.reference),str(args.output),'--expected',str(args.expected),'--worker']
identity=args.output/'command.json'
locked=dict(command=cmd,input_cutset_sha256=digest(args.reference))
if identity.is_file():assert json.loads(identity.read_text())==locked
else:identity.write_text(json.dumps(locked,indent=2)+'\n')
complete=args.output/'recordings.json'
if complete.is_file():
    assert len(records)==args.expected and json.loads(complete.read_text())==records
    raise SystemExit(0)
with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1) as worker,tempfile.TemporaryDirectory() as tmp:
    for cut in cuts:
        uid=cut.id if isinstance(cut,MixedCut) else cut.recording_id
        if uid in done:continue
        if isinstance(cut,MixedCut):
            path=Path(tmp)/'mixed.wav'
            cut.save_audio(path)
        else:path=Path(cut.recording.sources[0].source)
        record=dict(uri=uid,input_sha256=digest(path),cut_id=cut.id)
        worker.stdin.write(json.dumps({'uid':uid,'path':str(path)})+'\n')
        worker.stdin.flush()
        response=worker.stdout.readline()
        if not response:raise RuntimeError(f'DiariZen failed at {uid}')
        result=json.loads(response)
        assert result['uid']==uid
        record['output_sha256']=result['output_sha256']
        with rows.open('a') as f:f.write(json.dumps(record)+'\n')
        records.append(record)
        if len(records)%50==0:print(len(records),flush=True)
    worker.stdin.close()
    assert worker.wait()==0
assert len(records)==len({r['uri'] for r in records})==args.expected
(args.output/'recordings.json').write_text(json.dumps(records,indent=2)+'\n')
