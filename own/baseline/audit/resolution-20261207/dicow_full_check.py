"""Compare all timestamped transcript segments of the Plaza speaker under the decoder intervention."""
from decimal import Decimal
import hashlib
import json
from itertools import zip_longest
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'completion-20261203/dicow'))
import independent

def read(path):
    return json.loads(path.read_bytes(),parse_float=Decimal)

def main(variant="cross_and_linear"):
    base=read(here.parent/'final-20261206/dicow/comparison.json')
    receipt=read(here.parent/'completion-20261203/dicow/recovery/verified/nsf-diar-b.json')
    folder=here/'dicow-full'/variant/'pair'
    out=read(folder/'full-tokens.json')
    sid=base['session']
    original=Path(receipt['table']).parent/'wer'/sid
    files=[p for p in folder.rglob('tcp_wer_hyp.json') if p.parent.name==sid]
    fresh,=files
    full=read(fresh)
    target=base['target'][1]
    new=[s for s in full if str(s['speaker'])==target]
    old=read(original/'tcp_wer_hyp.json')
    recovered=[s for s in old if str(s['speaker'])!=target]+new
    counts,_=independent.compute(read(original/'ref.json'),recovered)
    def trim(row):
        end=next((i+1 for i,v in enumerate(row) if v in out['tokenizer_eos']),len(row))
        return row[:end]
    a,b=[trim(base['raw_tokens'][side]) for side in ('single','pair')]
    x=out['tokens'][0]
    target_only=[s for s in old if str(s['speaker'])==target]
    token_changes=[dict(index=i,single=v,modified=w) for i,(v,w) in enumerate(zip_longest(a,x)) if v!=w]
    segment_changes=[]
    for i,(left,right) in enumerate(zip_longest(target_only,new,fillvalue={})):
        changed={k:[left.get(k),right.get(k)] for k in sorted(left.keys()|right.keys()) if left.get(k)!=right.get(k)}
        if changed:
            segment_changes.append(dict(index=i,fields=changed))
    result=dict(target=base['target'],partner=base['partner'],native_single_tokens=len(a),native_pair_tokens=len(b),
                modified_tokens=len(x),exact_single_tokens=a==x,exact_pair_tokens=b==x,
                first_changed_single_token=next((i for i,(v,w) in enumerate(zip(a,x)) if v!=w),min(len(x),len(a)) if x!=a else None),
                single_segments=len(target_only),modified_segments=len(new),exact_single_segments=new==target_only,
                token_changes=token_changes,segment_changes=segment_changes,
                per_session_counts=counts,singleton_counts=base['singleton_counts'],native_pair_counts=base['pair_counts'],
                hypothesis=str(fresh.relative_to(here)),hypothesis_sha256=hashlib.sha256(fresh.read_bytes()).hexdigest())
    name='comparison.json' if variant=='cross_and_linear' else f'{variant}-comparison.json'
    (here/'dicow-full'/name).write_text(json.dumps(result,indent=1,default=str)+'\n')

if __name__=='__main__':main(*sys.argv[1:])
