"""Apply per-speaker maximum-over-five ROUGE-L F1 to fresh raw-audio generations."""
import argparse
import fcntl
import json
from pathlib import Path
from rouge_score import rouge_scorer

parser=argparse.ArgumentParser()
parser.add_argument('folder',type=Path)
parser.add_argument('--pilot',action='store_true')
args=parser.parse_args()
lock=(args.folder/'.rouge.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX)
rows=[json.loads(s) for s in (args.folder/'predictions.jsonl').read_text().splitlines()]
expected=1 if args.pilot else 758
assert len(rows)==len({(r['cut'],r['speaker']) for r in rows})==expected
scorer=rouge_scorer.RougeScorer(['rougeL'],use_stemmer=False)
per=[]
for r in rows:
    assert len(r['refs'])==5
    scores=[scorer.score(ref,r['generated'])['rougeL'].fmeasure for ref in r['refs']]
    per.append(dict(cut=r['cut'],speaker=r['speaker'],scores=scores,best=max(scores)))
result=dict(metric='ROUGE-L F1, max of 5, no stemming',recordings=len({r['cut'] for r in rows}),
            prompts=len(per),rougeL_percent=100*sum(p['best'] for p in per)/len(per),items=per)
dest=args.folder/'rouge.json'
if dest.is_file():
    assert json.loads(dest.read_text())==result
else:
    temp=dest.with_suffix('.json.partial')
    temp.write_text(json.dumps(result,indent=2)+'\n')
    temp.replace(dest)
print(result['prompts'],result['rougeL_percent'])
