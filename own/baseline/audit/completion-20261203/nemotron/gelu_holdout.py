"""Test a fixed, empirically measured GELU transfer on downstream native CUDA layers."""
from collections import Counter
import io
import json
import math
from pathlib import Path
import runpy
import zipfile

HERE=Path(__file__).resolve().parent
old=runpy.run_path(str(HERE/'archived_gelu.py'))
sha=old['sha']


def trace_pair(archive,calls,i,shape):
    values=[]
    earlier,activation=calls[i-1:i+1]
    assert earlier['cls']=='Linear' and activation['cls']=='GELU' and earlier['output_digest']==activation['input_digest']
    for call in (earlier,activation):
        (store,offset,observed,stride),=call['outputs']
        kind,dtype,key,device,n=store
        assert observed==shape and stride==(shape[1]*shape[2],shape[2],1)
        assert (kind,dtype,device,offset,n)==('storage','BFloat16Storage','cpu',0,math.prod(shape))
        data=archive.read('calls/data/'+key)
        assert sha(('torch.bfloat16'+str(shape)).encode()+data)==call['output_digest']
        values.append(memoryview(data).cast('H'))
    return values,(earlier['output_digest'],activation['output_digest'])


def main():
    previous=json.loads((HERE/'archived-gelu.json').read_bytes())
    assert sha((HERE/'archived_gelu.py').read_bytes())==previous['code_sha256']
    roster={'cu13':'cu12','cu12':'cu13'}
    maps={}
    for side in roster:
        x,y,meta=old['trace'](side)
        assert meta['metadata_sha256']==previous['trace_bindings'][side]['metadata_sha256']
        mapping={}
        for q,r in zip(x,y,strict=True):
            assert mapping.setdefault(q,r)==r
        maps[side]=mapping
    changed={q for q in maps['cu13'] if maps['cu13'][q]!=maps['cu12'][q]}
    assert changed=={v['input'] for v in previous['changed']}
    results={}
    for i,frames in [(464,380),(941,344)]:
        observed={}
        checks={}
        fingerprints={}
        for side,other in roster.items():
            with zipfile.ZipFile(old['TRACE']/side/'calls.pt') as archive:
                meta=archive.read('calls/data.pkl')
                assert sha(meta)==previous['trace_bindings'][side]['metadata_sha256']
                calls=old['Index'](io.BytesIO(meta)).load()
                shape=(1,frames,2048)
                last=max(c['index'] for c in calls if c['cls']=='GELU' and c['outputs'][0][2]==shape)
                assert i==last
                (x,y),fingerprints[side]=trace_pair(archive,calls,i,shape)
            observed[side]=(x,y)
            counts=Counter()
            for q,r in zip(x,y,strict=True):
                counts['all']+=1
                if q in maps[side]:
                    counts['eligible']+=1
                    counts['own_matches']+=maps[side][q]==r
                    counts['other_matches']+=maps[other][q]==r
                    if q in changed:
                        counts['changed_code_observations']+=1
                        counts['changed_own_matches']+=maps[side][q]==r
                        counts['changed_swapped_matches']+=maps[other][q]==r
            checks[side]=counts
        same=Counter()
        for xa,ya,xb,yb in zip(*observed['cu13'],*observed['cu12'],strict=True):
            if xa==xb:
                same['same_input']+=1
                if ya!=yb:
                    same['same_input_different_output']+=1
                    same['explained_by_first_seven']+=xa in changed and maps['cu13'][xa]==ya and maps['cu12'][xa]==yb
        results[i]=dict(shape=shape,sides=checks,same_input=same,tensor_digests=fingerprints)
    report=dict(prior_sha256=sha((HERE/'archived-gelu.json').read_bytes()),registration_sha256=sha((HERE/'gelu-holdout-registration.md').read_bytes()),
                verifier_sha256=sha(Path(__file__).read_bytes()),results=results)
    p=HERE/'gelu-holdout.json'
    temp=p.with_suffix('.pending')
    temp.write_text(json.dumps(report,indent=1)+'\n')
    temp.replace(p)
    for i,r in results.items():
        print(i,r['sides'],r['same_input'])

if __name__=='__main__':
    main()
