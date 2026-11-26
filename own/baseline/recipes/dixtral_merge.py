"""Verify disjoint raw CPU and GPU decodes against all 758 published speaker-summary inputs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import fcntl
import tempfile

parser=argparse.ArgumentParser()
parser.add_argument('cutset',type=Path)
parser.add_argument('output',type=Path)
parser.add_argument('shards',type=Path,nargs='+')
args=parser.parse_args()
with gzip.open(args.cutset,'rt') as f:cuts=[json.loads(s) for s in f]
assert len(cuts)==160
expected={}
for cut in cuts:
    audio=Path(cut['recording']['sources'][0]['source'])
    with audio.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    for speaker,questions in cut['custom']['speakers'].items():
        refs=[q for q in questions if q['qa_type']=='summary']
        if refs:
            assert len(refs)==5
            key=(cut['id'],speaker)
            assert key not in expected
            expected[key]=(digest,refs)
observed={}
receipts=[]
for shard in args.shards:
    rows=shard/'predictions.jsonl'
    records=[json.loads(s) for s in rows.read_text().splitlines()]
    for r in records:
        key=(r['cut'],r['speaker'])
        assert key in expected and key not in observed
        digest,refs=expected[key]
        assert r['input_audio_sha256']==digest and r['prompt']==refs[0]['prompt']
        assert r['refs']==[q['gt_answer'] for q in refs]
        if 'device' not in r:
            assert (shard/'cpu-prefix.json').is_file()
            r['device']='cpu'
        observed[key]=r
    receipts.append(dict(folder=str(shard),count=len(records),sha256=hashlib.sha256(rows.read_bytes()).hexdigest()))
assert len(expected)==758 and set(observed)==set(expected)
predictions=''.join(json.dumps(observed[key],ensure_ascii=False)+'\n' for key in expected)
manifest=json.dumps(dict(cutset_sha256=hashlib.sha256(args.cutset.read_bytes()).hexdigest(),
    files=receipts,recordings=len(cuts),prompts=len(observed)),indent=2)+'\n'
args.output.parent.mkdir(parents=True,exist_ok=True)
with (args.output.parent/('.'+args.output.name+'.merge.lock')).open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    if args.output.exists():
        assert (args.output/'predictions.jsonl').read_text()==predictions and (args.output/'shards.json').read_text()==manifest
    else:
        with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
            folder=Path(temp)/'complete'
            folder.mkdir()
            (folder/'predictions.jsonl').write_text(predictions)
            (folder/'shards.json').write_text(manifest)
            folder.rename(args.output)
