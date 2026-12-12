"""Bind both estimated NSF speaker masks to the original per-record RTTM intervals."""
from collections import Counter
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
RUN=HERE.parents[2]/'.artifacts/outputs/dicow-direct-20261203'

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def inspect(side):
    folder=RUN/side/'nsf/segments-1'
    outcome=json.loads((folder/'result.json').read_bytes())
    packed=next(folder.glob('*.jsonl.gz')).read_bytes()
    assert sha(packed)==outcome['segments']['mask_sha256']
    decoded=gzip.decompress(packed)
    cuts=[json.loads(line,parse_float=Decimal) for line in decoded.splitlines()]
    assert len(cuts)==len({c['id'] for c in cuts})==160
    records={}
    for cut in cuts:
        uid=cut['recording']['id']
        assert uid not in records and cut['start']==0
        src=(folder/'rttm'/(uid+'.rttm')).read_bytes()
        native=Counter()
        for line in src.decode().splitlines():
            if not line:continue
            fields=line.split()
            assert fields[0]=='SPEAKER'
            native[int(fields[2]),fields[7],Decimal(fields[3]),Decimal(fields[4])]+=1
        target=Counter()
        for s in cut['supervisions']:
            assert s['recording_id']==uid and isinstance(s['speaker'],str)
            target[s['channel'],s['speaker'],s['start'],s['duration']]+=1
        assert target==native,uid
        records[uid]=dict(cut=cut['id'],segments=sum(native.values()),speakers=len({k[1] for k in native}),
                          rttm_sha256=sha(src))
    assert sum(x['speakers'] for x in records.values())==outcome['segments']['mask_items']==777
    return packed,decoded,records

def main():
    a,da,ra=inspect('a')
    b,db,rb=inspect('b')
    assert da==db and ra==rb and a[:4]==b[:4] and a[8:]==b[8:]
    changed=[i for i,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y]
    assert changed and all(4<=i<8 for i in changed)
    # Exact interval identity must detect a one-millisecond change or a new speaker.
    row=(1,'2',Decimal('5.073'),Decimal('4.080'))
    for other in ((1,'3',row[2],row[3]),(1,'2',row[2]+Decimal('.001'),row[3])):
        assert Counter([row])!=Counter([other])
    out=dict(cuts=len(ra),speaker_tracks=sum(r['speakers'] for r in ra.values()),
             segments=sum(r['segments'] for r in ra.values()),different_gzip_offsets=changed,
             gzip_mtime_seconds=[int.from_bytes(x[4:8],'little') for x in (a,b)],
             archive_sha256=[sha(a),sha(b)],identical_uncompressed_sha256=sha(da),records=ra)
    temp=HERE/'nsf-mask-equivalence.pending'
    temp.write_text(json.dumps(out,indent=1)+'\n')
    temp.replace(HERE/'nsf-mask-equivalence.json')
    print(out['cuts'],out['speaker_tracks'],out['segments'],changed)

if __name__=='__main__':
    main()
