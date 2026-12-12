"""Compare the bound full A/B hypotheses, including speaker IDs and segment times."""
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

HERE=Path(__file__).resolve().parent
BOUND=HERE.parents[1]/'dicow-direct-reaudit-20261203/runs/651c6876a2f045e99dd02c224ff6dbbd'

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def segments(raw,sid):
    records=json.loads(raw,parse_float=Decimal)
    turns=[]
    for s in records:
        assert set(s)=={'session_id','speaker','start_time','end_time','words'} and s['session_id']==sid
        start,end=Decimal(s['start_time']),Decimal(s['end_time'])
        assert type(s['speaker']) in (str,int) and type(s['words']) is str and end>=start
        turns.append((s['speaker'],start,end,s['words']))
    return turns

def streams(turns):
    words=defaultdict(list)
    for ident,start,end,text in sorted(turns,key=lambda x:x[1]):
        words[ident].extend(text.split())
    return dict(words)

def compare(mode,bindings):
    sources=[(BOUND/f'nsf-{mode}-{side}.json').read_bytes() for side in ('a','b')]
    key={'sources':[sha(raw) for raw in sources],'script_sha256':sha(Path(__file__).read_bytes())}
    assert key['sources']==bindings
    dest=HERE/f'nsf-{mode}-hypotheses.json'
    if dest.exists():
        report=json.loads(dest.read_bytes())
        if key==report['identity']:
            return report
    a,b=map(json.loads,sources)
    assert set(a['per_session'])==set(b['per_session']) and len(a['per_session'])==160
    rows={}
    for sid in sorted(a['per_session']):
        pair=[]
        for r in (a,b):
            bound=r['per_session'][sid]
            folder=Path(r['table']).parent/'wer'/sid
            hyp=(folder/'tcp_wer_hyp.json').read_bytes()
            ref=(folder/'ref.json').read_bytes()
            assert sha(hyp)==bound['hyp_sha256'] and sha(ref)==bound['ref_sha256']
            pair.append((bound['cut_id'],bound['ref_sha256'],bound['hyp_sha256'],segments(hyp,sid),ref))
        left,right=pair
        assert left[0]==right[0],sid
        same_ref=left[1]==right[1] or json.loads(left[4],parse_float=Decimal)==json.loads(right[4],parse_float=Decimal)
        t,u=left[3],right[3]
        x,y=Counter(t),Counter(u)
        rows[sid]=dict(cut=left[0],reference_sha256=[left[1],right[1]],reference_identical=same_ref,
                       hypothesis_sha256=[left[2],right[2]],
                       raw_identical=left[2]==right[2],ordered_segments_identical=t==u,
                       segment_multiset_identical=x==y,speaker_word_streams_identical=streams(t)==streams(u),
                       segments_a=len(t),segments_b=len(u),only_in_a=sum((x-y).values()),only_in_b=sum((y-x).values()))
    keys=('reference_identical','raw_identical','ordered_segments_identical','segment_multiset_identical','speaker_word_streams_identical')
    counts={k:sum(row[k] for row in rows.values()) for k in keys}
    report=dict(identity=key,meetings=len(rows),equal_meetings=counts,records=rows)
    with NamedTemporaryFile('w',dir=dest.parent,prefix=dest.stem+'-',suffix='.pending',delete=False) as out:
        json.dump(report,out,indent=1)
        out.write('\n')
    Path(out.name).replace(dest)
    return report
