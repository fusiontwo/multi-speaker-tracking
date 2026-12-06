"""Verify a duration-clipped annotated extent against all author frames and rescore the frozen hypotheses."""
from pathlib import Path
import itertools
import json
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from uem_extent import BASE,LOCAL,PUBLIC,DEST,sha,read,store,np,Segment,Timeline,Annotation,load_rttm,load_uem


def main():
    from pyannote.metrics.diarization import DiarizationErrorRate
    public=read(HERE/'uem-extents.json')
    ends=load_uem(str(LOCAL/'protocol/test.uem'))
    rows={}
    for uid,timeline in ends.items():
        ref=load_rttm(str(LOCAL/'protocol/truth'/(uid+'.rttm')))[uid]
        raw_end=timeline.extent().end
        last=ref.get_timeline().extent().end
        prev=read(DEST/(uid+'.json'))['differences']
        selected,other=('audio','zero_to_last') if raw_end<=last else ('zero_to_last','audio')
        endpoint=min(raw_end,last)
        ann=Annotation(uri=uid)
        ann[Segment(0,endpoint)]='uem'
        with np.load(PUBLIC/(uid+'.npz')) as f:
            masks=f['uem'].reshape(-1,293).astype(bool)
        count=0
        for i,old in enumerate(masks):
            mask=ann.discretize(support=Segment(i*1.25,i*1.25+5.),resolution=5./293,duration=5.,labels=['uem']).data[:,0]>.5
            count+=int((mask!=old).sum())
        assert count==prev[selected]
        rows[uid]=dict(audio=raw_end,last=last,end=endpoint,positive=count,negative=prev[other])
    exact=sum(r['positive']==0 for r in rows.values())
    scores={}
    if exact==490:
        for side,folder in [('A',LOCAL),('B',BASE/'community-benchmark-independent-msdwild')]:
            metrics={k:DiarizationErrorRate(collar=0,skip_overlap=False) for k in ('audio','clipped')}
            counts={}
            for uid,row in rows.items():
                ref=load_rttm(str(folder/'protocol/truth'/(uid+'.rttm')))[uid]
                detail=read(folder/'native-details'/(uid+'.json'))
                hyp=Annotation(uri=uid)
                for start,end,track,label in detail['segments']:
                    hyp[Segment(start,end),track]=label
                counts[uid]={}
                for k,limit in [('audio',row['audio']),('clipped',row['end'])]:
                    v=metrics[k].compute_components(ref,hyp,uem=Timeline([Segment(0,limit)],uri=uid))
                    if k=='audio':
                        assert all(abs(value-detail['components'][name])<1e-5 for name,value in v.items())
                    counts[uid][k]=v
            def result(k):
                names=next(iter(counts.values()))[k].keys()
                totals={name:sum(r[k][name] for r in counts.values()) for name in names}
                return dict(components=totals,DER=100*metrics[k].compute_metric(totals))
            scores[side]={k:result(k) for k in metrics}
            assert abs(scores[side]['audio']['DER']-read(folder/'score.json')['DER_percent'])<1e-7
            store(DEST.parent/('clipped-'+side+'.json'),counts)
    store(HERE/'clipped.json',dict(prior_sha256=sha(HERE/'uem-extents.json'),registration_sha256=sha(HERE/'clipped-registration.md'),
        exact=exact,negative_exact=sum(r['negative']==0 for r in rows.values()),recordings=len(rows),rows=rows,A_B=scores,
        score_scope='2024 public calibration mask applied to 2025 archived Community hypotheses',strict_change=False))
    print(exact,{s:{k:v['DER'] for k,v in d.items()} for s,d in scores.items()})
if __name__=='__main__':main()
