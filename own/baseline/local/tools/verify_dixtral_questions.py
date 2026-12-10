"""Match raw Table 4 generations to the released device, speaker, question, answer and audio."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
parser=argparse.ArgumentParser()
parser.add_argument('--pilot',action='store_true')
args=parser.parse_args()
roster=json.loads((base/'evidence/inputs/dixtral-eval-roster.json').read_text())
folder=root/'outputs/dixtral-table4-qa'
command=json.loads((folder/'command.json').read_text())
assert command[:2]==[str(root/'env/dixtral-gpu/bin/python'),'recipes/dixtral_summary.py']
assert command[3:]==[str(folder),'--device','cuda','--encoder-batch','1','--qa']
cutset=Path(command[2])

@lru_cache(maxsize=160)
def sha(path):
    with Path(path).open('rb') as audio:
        return hashlib.file_digest(audio,'sha256').hexdigest()

assert sha(cutset)==roster['cutset_sha256']
expected=Counter()
groups=Counter()
sources={}
with gzip.open(cutset,'rt') as file:
    for line in file:
        cut=json.loads(line)
        assert cut['id'] not in sources
        sources[cut['id']]=cut['recording']['sources'][0]['source']
        for speaker,questions in cut['custom']['speakers'].items():
            for q in questions:
                group='content' if q['qa_category']=='content' else q['qa_type']
                if group in ('content','emotion','gender'):
                    expected[(cut['id'],speaker,q['qa_category'],q['qa_type'],q['prompt'],q['gt_answer'])]+=1
                    groups[group]+=1
published=roster['public_annotation_counts']
assert len(sources)==160 and groups==dict(content=2*sum(published[k] for k in ('entity','topic','yes_no','detail')),
    emotion=2*published['emotion'],gender=2*published['gender'])
counts=Counter()
digest=hashlib.sha256()
with (folder/'predictions.jsonl').open('rb') as predictions:
    for line in predictions:
        row=json.loads(line)
        key=(row['cut'],row['speaker'],row['qa_category'],row['qa_type'],row['prompt'],row['refs'][0])
        assert expected[key]>0 and len(row['refs'])==1
        expected[key]-=1
        assert row['input_audio_sha256']==sha(sources[row['cut']])
        assert (row['device'],row['encoder_batch'])==('cuda',1) and isinstance(row['generated'],str)
        counts['content' if row['qa_category']=='content' else row['qa_type']]+=1
        digest.update(line)
        if args.pilot and counts.total()==3:
            break
if args.pilot:
    assert counts==dict(content=1,emotion=1,gender=1)
else:
    assert counts==groups and expected.total()==0
result=dict(cutset_sha256=roster['cutset_sha256'],published_device_questions=groups,decoded_questions=counts,
            prediction_bytes_sha256=digest.hexdigest(),official_judge_score=None)
output=base/'evidence/inputs/dixtral-table4-qa-pilot.json' if args.pilot else folder/'completed.json'
output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
