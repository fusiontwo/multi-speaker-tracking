"""Run each canonical full recording through the paper decoder and aggregate author WER counts."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
parser=argparse.ArgumentParser()
parser.add_argument('reference',type=Path)
parser.add_argument('output',type=Path)
parser.add_argument('--diarization',type=Path)
parser.add_argument('--expected',type=int,choices=[16,160],required=True)
parser.add_argument('--score',action='store_true',help='aggregate the fresh per-recording decoder reports after a completed run')
args=parser.parse_args()
def read_cutset(path):
    with gzip.open(path,'rt') as f:raw=[json.loads(s) for s in f]
    indexed={r['id']:r for r in raw}
    if len(indexed)!=args.expected or len(raw)!=args.expected:raise ValueError('Unexpected evaluation roster')
    return indexed
def save_cut(row,path):
    with gzip.open(path,'wt') as f:f.write(json.dumps(row)+'\n')
refs=read_cutset(args.reference)
hyps=read_cutset(args.diarization) if args.diarization else {}
if hyps and set(refs)!=set(hyps):raise ValueError('Reference and diarization cuts differ')
args.output=args.output.resolve()
args.output.mkdir(parents=True,exist_ok=args.score)
scores=[]
for uid,ref in refs.items():
    if Path(uid).name!=uid:raise ValueError(uid)
    folder=args.output/uid
    if not args.score:
        folder.mkdir()
        refpath=folder/'meeting.jsonl.gz'
        save_cut(ref,refpath)
        cmd=['flock',str(root/'large-gpu.lock'),'bash',str(base/'recipes/dicow_paper.sh'),str(refpath),str(folder/'decode')]
        if hyps:
            hyp=folder/'diarization.jsonl.gz'
            save_cut(hyps[uid],hyp)
            cmd.append(str(hyp))
        (folder/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
        with (folder/'decode.log').open('x') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
    files=list((folder/'decode').rglob('all_session_wer.csv'))
    assert len(files)==1
    with files[0].open() as f:meeting=list(csv.DictReader(f))
    assert len(meeting)==1 and meeting[0]['session_id']==ref['recording']['id']
    scores.extend(meeting)
    print(uid,meeting[0]['tcp_errors'],meeting[0]['tcp_length'],flush=True)
assert len(scores)==args.expected
# Same multi-session aggregation that the training repository calls after decoding.
sys.path.insert(0,str(root/'src/ts-asr/src'))
import pandas as pd
from utils.wer_utils import aggregate_wer_metrics
table=pd.DataFrame(scores)
table.to_csv(args.output/'all_session_wer.csv',index=False)
numeric=[k for k in table if k.startswith(('cp_','tcp_')) and not k.endswith(('assignment','_json'))]
table[numeric]=table[numeric].apply(pd.to_numeric)
metrics=aggregate_wer_metrics(table,['tcp_wer','cp_wer'])
(args.output/'score.json').write_text(json.dumps(dict(recordings=len(scores),metrics=metrics,tcpWER_percent=100*float(metrics['tcp_wer'])),indent=2,default=float)+'\n')
