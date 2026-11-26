"""Recompute per-reference ROUGE-L from decoded text and check all paper-comparison inputs."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
parser=argparse.ArgumentParser()
parser.add_argument('folder',type=Path)
parser.add_argument('output',type=Path)
args=parser.parse_args()
cutset=root/'data/manifests/notsofar1/notsofar1_sdm_eval_set_240629.1_eval_small_with_GT_cutset_qa.jsonl.gz'
merged=json.loads((args.folder/'shards.json').read_text())
scored=json.loads((args.folder/'rouge.json').read_text())
assert merged['cutset_sha256']==hashlib.sha256(cutset.read_bytes()).hexdigest()
roster=json.loads((base/'evidence/inputs/dixtral-eval-roster.json').read_text())
assert roster['cutset_sha256']==merged['cutset_sha256']
devices={record['cut']:(meeting,microphone,record['audio_file_sha256'])
         for meeting,channels in roster['meetings'].items() for microphone,record in channels.items()}
expected={}
with gzip.open(cutset,'rt') as stream:
    for line in stream:
        cut=json.loads(line)
        for speaker,questions in cut['custom']['speakers'].items():
            refs=[q for q in questions if q['qa_type']=='summary']
            if refs:
                assert len(refs)==5 and len({q['prompt'] for q in refs})==1
                expected[(cut['id'],speaker)]=refs[0]['prompt'],[q['gt_answer'] for q in refs]

@lru_cache(maxsize=2400)
def tokens(text):
    return re.findall('[a-z0-9]+',text.lower())

def f1(prediction,reference):
    a,b=tokens(prediction),tokens(reference)
    if not a or not b:
        return 0.
    last=[0]*(len(b)+1)
    for word in a:
        row=[0]
        for idx,other in enumerate(b):
            row.append(last[idx]+1 if word==other else max(row[-1],last[idx+1]))
        last=row
    return 2*last[-1]/(len(a)+len(b))

rows=args.folder/'predictions.jsonl'
decoded=[json.loads(line) for line in rows.read_bytes().splitlines()]
assert len(decoded)==len(expected)==len(scored['items'])==merged['prompts']==758
assert merged['recordings']==scored['recordings']==160
assert len({(r['cut'],r['speaker']) for r in decoded})==758
assert len({r['cut'] for r in decoded})==160
best=[]
prompts=Counter()
lengths=[]
largest_diff=0.
per_microphone=defaultdict(list)
per_speaker=defaultdict(list)
for r,s in zip(decoded,scored['items'],strict=True):
    key=(r['cut'],r['speaker'])
    assert key==(s['cut'],s['speaker']) and (r['prompt'],r['refs'])==expected[key]
    scores=[f1(r['generated'],ref) for ref in r['refs']]
    assert len(scores)==len(s['scores'])==5
    largest_diff=max(largest_diff,*(abs(x-y) for x,y in zip(scores,s['scores'],strict=True)))
    best.append(max(scores))
    assert abs(best[-1]-s['best'])<1e-12
    meeting,microphone,audio_sha256=devices[r['cut']]
    assert r['input_audio_sha256']==audio_sha256
    per_microphone[microphone].append(best[-1])
    per_speaker[meeting,r['speaker']].append((r['cut'],r['generated'],best[-1],r['device']))
    prompts[r['prompt']]+=1
    lengths.append(len(r['generated'].split()))
observed=100*math.fsum(best)/len(best)
assert largest_diff<1e-12 and abs(observed-scored['rougeL_percent'])<1e-10
assert len(prompts)==1
assert len(per_speaker)==379 and all(len(pair)==2 for pair in per_speaker.values())
differences=[]
identical_summaries=0
hardware_groups=defaultdict(list)
for (_,speaker),((first,text_a,score_a,hardware_a),(second,text_b,score_b,hardware_b)) in per_speaker.items():
    assert devices[first][1]!=devices[second][1] and expected[first,speaker]==expected[second,speaker]
    differences.append(100*abs(score_a-score_b))
    identical_summaries+=text_a==text_b
    hardware_groups[' + '.join(sorted([hardware_a,hardware_b]))].append(differences[-1])
result=dict(recordings=160,speaker_device_pairs=len(decoded),reference_comparisons=5*len(best),
    prompt=next(iter(prompts)),rougeL_percent=observed,paper_rougeL_percent=41.4,delta_pp=observed-41.4,
    largest_per_reference_difference=largest_diff,empty_generations=sum(n==0 for n in lengths),
    whitespace_word_counts=dict(minimum=min(lengths),maximum=max(lengths),above_50=sum(n>50 for n in lengths)),
    predictions_sha256=hashlib.sha256(rows.read_bytes()).hexdigest(),cutset_sha256=merged['cutset_sha256'])
result['microphone_groups']={key:dict(summaries=len(values),rougeL_percent=100*math.fsum(values)/len(values))
                             for key,values in sorted(per_microphone.items())}
result['paired'] = dict(speakers=len(per_speaker),identical_summary_text=identical_summaries,
                        mean_absolute_ROUGE_L_difference=math.fsum(differences)/len(differences),
                        by_inference_device={key:dict(pairs=len(v),mean_absolute_ROUGE_L_difference=math.fsum(v)/len(v))
                                             for key,v in sorted(hardware_groups.items())})
args.output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
