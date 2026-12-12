from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import os
import numpy as np

here=Path(__file__).resolve().parent
src=here.parent/'completion-20261203/dicow'
sys.path[:0]=[str(src),str(here.parent/'dicow-direct-20261203')]
import direct
import independent
import speakers
read=lambda p: json.loads(p.read_bytes())
out=here/'dicow'
out.mkdir(exist_ok=True)
if (out/'comparison.json').exists():sys.exit(0)
receipt=read(src/'recovery/verified/nsf-diar-b.json')
details=read(src/'speakers/nsf-diar-b.json')
last,other=details['changed_companions'][0]['padded']
sid,=[s for s,v in receipt['per_session'].items() if v['cut_id']==last[0]]
rawdir=Path(receipt['table']).parent/'wer'/sid
tree,_,_=direct.install('b')
works=sorted(out.glob('pair-*'))
work=next((p for p in works if (p/'pair.npz').is_file() and any(p.rglob('tcp_wer_hyp.json'))),None)
if work is None:
    work=Path(tempfile.mkdtemp(prefix='pair-',dir=out))
    env=direct.environment(tree,'b',work)
    scratch=work/'tmp'
    scratch.mkdir()
    env.update(DICOW_BOUND_TAIL=json.dumps([last,other]),TMPDIR=str(scratch),CUDA_VISIBLE_DEVICES='0')
    gpu_free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    if gpu_free<14848:raise SystemExit(75)
    cmd=receipt['command']
    with tempfile.TemporaryDirectory(prefix='dcB-',dir='/tmp') as socket_root,(work/'decode.log').open('w') as log:
        alias=Path(socket_root)/'t'
        alias.symlink_to(scratch,target_is_directory=True)
        env['TMPDIR']=str(alias)
        subprocess.run([cmd[0],str(here/'dicow_view.py'),*cmd[1:]],cwd=work,env=env,
                       stdout=log,stderr=subprocess.STDOUT,check=True)
score_start=time.time()
fresh,=[p for p in work.rglob('tcp_wer_hyp.json') if p.parent.name==sid]
def decimal(p):
    return json.loads(p.read_bytes(),parse_float=Decimal)
old=decimal(rawdir/'tcp_wer_hyp.json')
padded=[s for s in decimal(fresh) if str(s['speaker'])==last[1]]
single=[s for s in old if str(s['speaker'])==last[1]]
new=[s for s in old if str(s['speaker'])!=last[1]]+padded
counts,_=independent.compute(decimal(rawdir/'ref.json'),new)
cache=direct.ROOT/'outputs/dicow-nsf-b-token-recovery/tokens'
with np.load(cache/'00388.npz') as z: left=z['tokens'][0].tolist()
with np.load(work/'pair.npz') as z:
    right=z['tokens'][0].tolist()
    masks={k:dict(shape=list(z[k].shape),nonzero=[int(np.count_nonzero(v)) for v in z[k]]) for k in z.files if 'mask' in k}
baseline=read(cache/'00388.json')['request']['inputs']
paired=read(work/'pair-inputs.json')
special=read(work/'special-ids.json') if (work/'special-ids.json').exists() else {}
eos=special.get('eos_token_id')
eos_set=set(eos if isinstance(eos,list) else [] if eos is None else [eos])
def until_eos(tokens):
    end=next((i+1 for i,v in enumerate(tokens) if v in eos_set),len(tokens))
    return tokens[:end]
def transcript(segments):
    return ' '.join(str(s['words']).strip() for s in sorted(segments,key=lambda s:(s['start_time'],s['end_time'])) if s['words'])
def firstdiff(x,y):
    return next((i for i,(a,b) in enumerate(zip(x,y)) if a!=b),min(len(x),len(y)) if len(x)!=len(y) else None)
r=dict(target=last,partner=other,session=sid,raw_tokens=dict(single=left,pair=right,identical=left==right,special=special,first_different_token=firstdiff(left,right),identical_through_eos=until_eos(left)==until_eos(right)),
       singleton_inputs=baseline,paired_target_inputs=paired,paired_masks=masks,
       segments_singleton=single,segments_paired=padded,identical=single==padded,first_changed_segment=firstdiff(single,padded),transcript_singleton=transcript(single),transcript_pair=transcript(padded),transcript_equal=transcript(single)==transcript(padded),
       singleton_counts=receipt['per_session'][sid],pair_counts=counts,decode_timing=read(work/'decode-timing.json'),evaluation_seconds=time.time()-score_start)
(out/'comparison.json').write_text(json.dumps(r,indent=1,default=str))
