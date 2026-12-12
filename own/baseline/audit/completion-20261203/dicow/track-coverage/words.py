"""Resolve eight missing estimated tracks against original word times and the actual signal."""
import array
from collections import defaultdict
from decimal import Decimal
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import wave

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import assess
from assess import union,overlap,speakers


def us(t):return int((Decimal(str(t))*1000000).to_integral_value())


def mappings(weight,slot):
    n=len(weight)
    @lru_cache(None)
    def best(i,used):
        if i==n:return 0
        return max(cost+best(i+1,used|1<<j) for j,cost in enumerate(weight[i]) if not used>>j&1)
    maximum=best(0,0)
    possible=set()
    seen=set()
    def trace(i,used):
        if i>slot or (i,used) in seen:return
        seen.add((i,used))
        for j,cost in enumerate(weight[i]):
            if used>>j&1 or cost+best(i+1,used|1<<j)!=best(i,used):continue
            if i==slot:possible.add(j)
            else:trace(i+1,used|1<<j)
    trace(0,0)
    return maximum,possible


def clip(a,b):
    return union((max(x,z),min(y,w)) for x,y in a for z,w in b if min(y,w)>max(x,z))


def roster(p,targets):
    rows={}
    with gzip.open(p,'rt') as f:
        for line in f:
            if not any(t in line for t in targets):continue
            c=json.loads(line,parse_float=Decimal)
            if c['recording']['id'] in targets:
                rows[c['recording']['id']]=c
    assert set(rows)==targets
    return rows


def main():
    assert mappings([[6,1],[2,7]],0)==(13,{0})
    assert mappings([[3,0,0],[0,2,0],[0,0,0]],2)==(5,{2})
    assert mappings([[1,1],[2,2]],0)==(3,{0,1}) and overlap([(0,1)],[(1,2)])==0
    assert clip([(1,4)],[(2,3),(3,5)])==[(2,4)]
    origin=speakers.BOUND/'nsf-diar-a.json'
    base=speakers.load(origin)
    rr=speakers.load(HERE/'a.json')
    assert rr['receipt_sha256']==hashlib.sha256(origin.read_bytes()).hexdigest()
    refpath=Path(base['identity']['inputs']['manifest'])
    maskpath=Path(next(s for s in base['command'] if s.startswith('data.eval_diar_cutsets=[')).split('=[',1)[1][:-1])
    h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert h(refpath)==base['identity']['inputs']['manifest_sha256'] and h(maskpath)==base['mask_sha256']==rr['mask_sha256']
    ids={r['session'] for r in rr['missing_tracks']}
    ref,cuts=roster(refpath,ids),roster(maskpath,ids)
    details=[]
    for missing in rr['missing_tracks']:
        uid,target=missing['session'],missing['speaker']
        r,c=ref[uid],cuts[uid]
        assert r['id']==c['id'] and r['start']==c['start']==0
        masks=defaultdict(list)
        for v in c['supervisions']:
            masks[v['speaker']].append((us(v['start']),us(v['start']+v['duration'])))
        masks={k:union(v) for k,v in masks.items()}
        times=defaultdict(list)
        words=[]
        for seg in r['supervisions']:
            for i,(word,t,duration,*_) in enumerate(seg['alignment']['word']):
                if not any(x.isalnum() for x in word):continue
                a,b=us(t),us(t+duration)
                assert b>=a
                times[seg['speaker']].append((a,b))
                words.append((seg['id'],i,word,seg['speaker'],a,b))
        times={k:union(v) for k,v in times.items()}
        refs,hyps=sorted(times),sorted(masks)
        n=max(len(refs),len(hyps))
        weights=[[overlap(masks[hyps[i]],times[refs[j]]) if i<len(hyps) and j<len(refs) else 0 for j in range(n)] for i in range(n)]
        best,choices=mappings(weights,hyps.index(target))
        segs=masks[target]
        total=sum(b-a for a,b in segs)
        assert total==us(missing['mask_seconds']) and total>0
        joint=clip(segs,union(t for v in times.values() for t in v))
        others=union(t for k,v in masks.items() if k!=target for t in v)
        common=sum(b-a for a,b in joint)
        exclusive=common-overlap(joint,others)
        matched=[]
        for sid,ix,word,sp,a,b in words:
            length=overlap(segs,[(a,b)])
            if length:matched.append(dict(seg=sid,index=ix,word=word,reference_speaker=sp,overlap_us=length))
        audio=Path(r['recording']['sources'][0]['source'])
        squares=frames=0
        chunks=hashlib.sha256()
        with wave.open(str(audio)) as pcm:
            assert pcm.getnchannels()==1 and pcm.getsampwidth()==2 and pcm.getframerate()==16000
            for a,b in segs:
                i,j=(round(k*16000/1000000) for k in (a,b))
                pcm.setpos(i)
                data=pcm.readframes(j-i)
                chunks.update(data)
                vals=array.array('h',data)
                assert len(vals)==j-i
                squares+=sum(v*v for v in vals)
                frames+=len(vals)
        details.append(dict(session=uid,empty_track=target,mask_us=total,reference_word_us=common,
            word_time_without_other_estimated_activity_us=exclusive,overlap_per_true_speaker_us=dict(zip(refs,weights[hyps.index(target)][:len(refs)])),
            max_assignment_us=best,reference_speakers=refs,estimated_tracks=hyps,word_overlap_matrix_us=weights,optimal_assignment_choices=sorted(set(refs[j] if j<len(refs) else 'UNMATCHED' for j in choices)),
            words=matched,all_reference_speakers=len(refs),estimated_speakers=len(hyps),pcm_samples=frames,pcm_nonzero=squares>0,
            dbfs=10*math.log10(squares/(frames*32768**2)) if squares else None,pcm_slice_sha256=chunks.hexdigest()))
    tmp=HERE/'word-coverage.pending'
    tmp.write_text(json.dumps(dict(source=h(refpath),masks=h(maskpath),design=h(HERE/'word-registration.md'),code=h(Path(__file__)),
        results=details),indent=1,allow_nan=False)+'\n')
    tmp.replace(HERE/'word-coverage.json')
    print([(v['mask_us'],v['reference_word_us'],v['word_time_without_other_estimated_activity_us'],v['optimal_assignment_choices']) for v in details])


def verify():
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    path=HERE/'word-coverage.json'
    record=json.loads(path.read_bytes())
    rows=record['results']
    for r in rows:
        w=np.asarray(r['word_overlap_matrix_us'],dtype='i8')
        i=r['estimated_tracks'].index(r['empty_track'])
        x,y=linear_sum_assignment(w,maximize=True)
        mx=int(w[x,y].sum())
        assert mx==r['max_assignment_us']
        options=set()
        for k in range(len(w)):
            reduced=np.delete(np.delete(w,i,axis=0),k,axis=1)
            x,y=linear_sum_assignment(reduced,maximize=True)
            if w[i,k]+reduced[x,y].sum()==mx:
                options.add(r['reference_speakers'][k] if k<len(r['reference_speakers']) else 'UNMATCHED')
        assert sorted(options)==r['optimal_assignment_choices']
    stats=dict(track_count=len(rows),global_optimum_unmatched=sum(r['optimal_assignment_choices']==['UNMATCHED'] for r in rows),
        rms_nonzero=sum(r['pcm_nonzero'] for r in rows),mask_seconds=sum(r['mask_us'] for r in rows)/1e6,
        word_seconds=sum(r['reference_word_us'] for r in rows)/1e6,
        exclusive_word_seconds=sum(r['word_time_without_other_estimated_activity_us'] for r in rows)/1e6,
        word_intersection_tracks=sum(r['reference_word_us']>0 for r in rows),matched_word_occurrences=sum(len(r['words']) for r in rows),
        solver='SciPy linear_sum_assignment with every potential slot pairing constrained separately')
    record['independent']=stats
    temp=path.with_suffix('.pending')
    temp.write_text(json.dumps(record,indent=1,allow_nan=False)+'\n')
    temp.replace(path)
    print(stats)


if __name__=='__main__':
    verify() if '--verify' in sys.argv else main()
