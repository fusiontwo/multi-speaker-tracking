"""Check if the physical bearings invert the requested source identity on the native training stream."""
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3

HERE=Path(__file__).resolve().parent


def margin(cue,angles):
    dist=[abs(math.remainder(cue-a,360)) for a in angles]
    return min(dist[1:])-dist[0]


def main():
    assert abs(margin(0,[359,5,140])-4) < 1e-10
    assert margin(0,[359,1,140]) == 0 and margin(10,[359,10,140]) < 0
    db=HERE/'population.sqlite'
    registered=json.loads((HERE/'verified.json').read_bytes())
    with db.open('rb') as stream:
        checksum=hashlib.file_digest(stream,'sha256').hexdigest()
    assert registered['verified'] and registered['db_sha256']==checksum
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as connection:
        records=connection.execute('select pos,data from checks order by pos')
        cells=defaultdict(Counter)
        tightest={}
        positive=0
        for i,(position,payload) in enumerate(records):
            assert i==position
            r=json.loads(payload)
            req=r['requested']
            physical=r['physical']
            assert r['source_ok'] and r['binding_ok'] and r['mask_ok'] and len(physical)==3
            assert 1+sum(value<0 for value in r['sir'])==r['target_rank']
            clipped=abs(math.remainder(req[0]-physical[0],360))>1e-8
            rank=r['target_rank']
            for key,cue in [('raw',req[0]),('official_integer',round(req[0])%360)]:
                gap=margin(cue,physical)
                state='target_nearest' if gap>1e-8 else ('tied' if gap>=-1e-8 else 'interferer_nearest')
                cell=cells[key,clipped,rank]
                cell[state]+=1
                group=(key,clipped)
                if group not in tightest or gap<tightest[group]['margin_deg']:
                    tightest[group]=dict(margin_deg=gap,epoch=r['epoch'],index=r['index'],stream_position=position,
                                         requested=req,physical=physical,target_rank=rank)
            positive+=margin(physical[1],physical)<-1e-8
    total=sum(sum(cell.values()) for (mode,clipped,rank),cell in cells.items() if mode=='official_integer')
    bad=sum(sum(cell.values()) for (mode,clipped,rank),cell in cells.items() if mode=='official_integer' and clipped)
    assert total==registered['scenes']['scenes']==6000 and bad==registered['scenes']['requested_target_clipped']==409
    by_rank={rank:dict(all=sum(sum(cells['official_integer',clip,rank].values()) for clip in (True,False)),
                       clipped=sum(cells['official_integer',True,rank].values())) for rank in (1,2,3)}
    for rank,item in by_rank.items():
        assert item['all']==registered['source0_loudness_rank'][str(rank)]
    assert positive==total
    out=dict(checked=total,clipped=bad,substituted_interferer_control=positive,db_sha256=checksum,
             classifications=[dict(mode=mode,clipped=clip,target_loudness_rank=rank,**c) for (mode,clip,rank),c in sorted(cells.items())],
             tightest=[dict(mode=mode,clipped=clip,**v) for (mode,clip),v in sorted(tightest.items())],
             loudness_ranks=by_rank,scope='Geometric nearest-bearing identity on epoch 0/1 single-target presentations. No inference about a learned decision.')
    dest=HERE/'cue-identity.json'
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(out,indent=1)+'\n')
    os.replace(tmp,dest)
    print([(r['mode'],r['clipped'],round(r['margin_deg'],6)) for r in out['tightest']],by_rank)
    print({mode:{state:sum(c.get(state,0) for (k,cl,ra),c in cells.items() if k==mode) for state in ('target_nearest','tied','interferer_nearest')} for mode in ('raw','official_integer')})


if __name__=='__main__':
    main()
