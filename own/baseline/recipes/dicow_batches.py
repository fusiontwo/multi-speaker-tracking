"""Decode whole benchmark recordings in bounded groups, preserving every failed attempt."""
import argparse
from contextlib import ExitStack
import csv
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
sys.path.insert(0,str(base/'tools'))
from dicow_runs import cuts, native_path, verify_decoder_inputs
from native_speaker_batches import native_batches
parser=argparse.ArgumentParser()
parser.add_argument('reference',type=Path)
parser.add_argument('output',type=Path)
parser.add_argument('--expected',type=int,required=True)
parser.add_argument('--group-size',type=int,default=32)
parser.add_argument('--diarization',type=Path)
parser.add_argument('--checkpoint-speaker-batches',action='store_true',help='Save verified native prediction batches inside each environment and recording group.')
parser.add_argument('--whole-benchmark-lease',action='store_true',help='Run the remaining groups consecutively on the same GPU lease.')
parser.add_argument('--gpu-lock',type=Path,default=Path(os.environ.get('DICOW_GPU_LOCK') or root/'large-gpu.lock'),
                    help='GPU lease file. DICOW_GPU_LOCK names a second lease so that two memory-bounded decodes can share the GPU.')
parser.add_argument('--while-process',action='append',type=int,default=[],help='Return 75 at a group boundary if any named colocated job ends.')
args=parser.parse_args()
assert args.group_size>0
def process_start(pid):
    try:
        return (Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[19]
    except FileNotFoundError:
        return None

hosts = {pid:process_start(pid) for pid in args.while_process}

def read(path):
    with gzip.open(path,'rt') as f:
        rows=[json.loads(line) for line in f]
    assert len(rows)==len({r['id'] for r in rows})==args.expected
    return {r['id']:r for r in rows}
def write(path,rows):
    with gzip.open(path,'wt') as f:
        for r in rows:f.write(json.dumps(r)+'\n')
def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def session(row):
    return row['id'] if row['type']=='MixedCut' else row['recording']['id']

refs=read(args.reference)
hyps=read(args.diarization) if args.diarization else None
if hyps:assert set(hyps)==set(refs)
dest=args.output.resolve()
legacy=None
if (dest/'cutsets.json').exists() and 'batch_order' not in json.loads((dest/'cutsets.json').read_text()):
    legacy=dest
    dest=native_path(dest)
elif dest.name.endswith('-native'):
    legacy=dest.with_name(dest.name.removesuffix('-native'))
dest.mkdir(parents=True,exist_ok=True)
# evidence/inputs/dicow-group-size-pilot.json: recordings per process change neither the speaker batches nor the tokens.
# A run that has already started keeps the grouping it recorded.
override=os.environ.get('DICOW_GROUP_SIZE' if args.expected>160 else 'DICOW_SESSION_GROUP_SIZE')
if override:
    started=dest/'cutsets.json'
    args.group_size=json.loads(started.read_bytes())['group_size'] if started.exists() else int(override)
    assert args.group_size>0
writer_lock=(dest/'.decode.lock').open('a')
fcntl.flock(writer_lock,fcntl.LOCK_EX)
identity={'ref':file_sha(args.reference),'diar':file_sha(args.diarization) if hyps else None,'group_size':args.group_size,
          'batch_order':'manifest order, two target speakers per evaluation batch'}
lock=dest/'cutsets.json'
if lock.exists():assert json.loads(lock.read_text())==identity
else:lock.write_text(json.dumps(identity,indent=2)+'\n')
if (dest/'score.json').is_file():
    sys.path.insert(0,str(base/'tools'))
    from dicow_runs import verify_run
    environment = Path(sys.executable).parent.parent.name
    assert verify_run(dest,args.reference,args.expected,environment,hyps is not None,args.diarization) is not None
    sys.exit(0)
inputs=list((hyps or refs).values())
order=[row['id'] for row in inputs]
all_scores=[]
lease=None
for start,end in native_batches(inputs,args.group_size):
    ids=order[start:end]
    expected={session(refs[k]) for k in ids}
    assert len(expected)==len(ids)
    work=dest/f'group-{start:05d}'
    work.mkdir(exist_ok=True)
    attempts=sorted(work.glob('attempt-*'))
    successes=[p for p in attempts if (p/'completed.json').exists()]
    assert len(successes)<=1
    if not successes and legacy:
        donors=sorted((legacy/work.name).glob('attempt-*/completed.json'))
        assert len(donors)<=1
        if donors:
            donor=donors[0].parent
            original=donor/'reference.jsonl.gz'
            rows=[refs[k] for k in ids]
            if cuts(original)==rows and ((donor/'diarization.jsonl.gz').exists()==bool(hyps)) and (
                    not hyps or cuts(donor/'diarization.jsonl.gz')==[hyps[k] for k in ids]):
                verify_decoder_inputs(donor,original,rows,hyps)
                runtime=json.loads((donor/'decode/runtime.json').read_text())
                assert runtime['python']==sys.executable
                assert runtime['weights']==json.loads((base/'locks/hub.json').read_bytes())['dicow']['revision']
                assert runtime['git']==json.loads((base/'locks/sources.json').read_bytes())['ts-asr']['commit']
                rec=json.loads(donors[0].read_text())
                assert file_sha(donor/rec['report'])==rec['sha256']
                with TemporaryDirectory(dir=work) as scratch:
                    staged=Path(scratch)/'attempt'
                    shutil.copytree(donor,staged,copy_function=os.link,symlinks=True)
                    (staged/'reused-group.json').write_text(json.dumps(dict(original=str(donor),
                        receipt_sha256=file_sha(donors[0]),reason='Identical ordered speaker batches, inputs and runtime.'))+'\n')
                    target=work/f'attempt-{len(attempts)+1:03d}'
                    staged.rename(target)
                successes=[target]
    if successes:
        attempt=successes[0]
        receipt=json.loads((attempt/'completed.json').read_text())
        assert cuts(attempt/'reference.jsonl.gz')==[refs[k] for k in ids]
        if hyps:
            assert cuts(attempt/'diarization.jsonl.gz')==[hyps[k] for k in ids]
    else:
        with ExitStack() as group:
            if args.whole_benchmark_lease:
                if lease is None:
                    lease=args.gpu_lock.open('a')
                    fcntl.flock(lease,fcntl.LOCK_EX)
            else:
                gpu=group.enter_context(args.gpu_lock.open('a'))
                fcntl.flock(gpu,fcntl.LOCK_EX)
            if any(start is None or process_start(pid)!=start for pid,start in hosts.items()):
                print('Colocated process finished. Completed groups are preserved.',flush=True)
                sys.exit(os.EX_TEMPFAIL)
            attempt=work/f'attempt-{len(attempts)+1:03d}'
            attempt.mkdir()
            cut=attempt/'reference.jsonl.gz'
            write(cut,[refs[k] for k in ids])
            command=['bash',str(base/'recipes/dicow_paper.sh'),str(cut),str(attempt/'decode')]
            if hyps:
                hyp=attempt/'diarization.jsonl.gz'
                write(hyp,[hyps[k] for k in ids])
                command.append(str(hyp))
            (attempt/'command.json').write_text(json.dumps(command,indent=2)+'\n')
            environment=dict(os.environ,DICOW_PYTHON=sys.executable)
            if args.checkpoint_speaker_batches:
                pilot=json.loads((base/'evidence/inputs/dicow-batch-checkpoint-pilot.json').read_bytes())
                assert pilot['wrapper_sha256']==file_sha(base/'recipes/dicow_batch_checkpoints.py')
                environment['DICOW_BATCH_CHECKPOINTS']=str(work/'speaker-batches')
            with (attempt/'decode.log').open('x') as log:
                run=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=environment)
        if run.returncode:
            (attempt/'failed.json').write_text(json.dumps({'returncode':run.returncode})+'\n')
            raise SystemExit(run.returncode)
        reports=list((attempt/'decode').rglob('all_session_wer.csv'))
        assert len(reports)==1
        receipt=dict(report=str(reports[0].relative_to(attempt)),sha256=file_sha(reports[0]))
    report=attempt/receipt['report']
    assert file_sha(report)==receipt['sha256']
    with report.open() as f:scores=list(csv.DictReader(f))
    assert len(scores)==len(expected) and {r['session_id'] for r in scores}==expected
    if not successes:(attempt/'completed.json').write_text(json.dumps(receipt,indent=2)+'\n')
    all_scores.extend(scores)
    print(len(all_scores),args.expected,flush=True)
assert len({r['session_id'] for r in all_scores})==args.expected
sys.path.insert(0,str(root/'src/ts-asr/src'))
import pandas as pd
from utils.wer_utils import aggregate_wer_metrics
table=pd.DataFrame(all_scores)
table.to_csv(dest/'all_session_wer.csv',index=False)
columns=[k for k in table if k.startswith(('tcp_','cp_')) and not k.endswith(('assignment','_json'))]
table[columns]=table[columns].apply(pd.to_numeric)
score=aggregate_wer_metrics(table,['tcp_wer','cp_wer'])
pending=dest/'score.json.pending'
pending.write_text(json.dumps(dict(recordings=len(table),metrics=score,tcpWER_percent=100*score['tcp_wer']),indent=2,default=float)+'\n')
pending.replace(dest/'score.json')
