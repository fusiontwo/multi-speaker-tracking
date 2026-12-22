"""Post-score only. Partition original missed speaker-time into disjoint failure mechanisms."""
import csv,sys
from v12.score import references,identity,mapped,np,ordered,blocks,Path,write
from v12.diagnostic import references as past
out=Path('results/figure_data/obs4_risk')
def analyze(job):
    parts=[];times=[]
    for r,mask,y in (past if job in ('n01','fresh') else references)(job):
        with np.load(Path('v13/results')/(r['id']+'.npz')) as z:
            def get(key):return ordered(np.unpackbits(z['hyp_'+key],axis=2).astype(bool),mask)
            b=get('nemotron')
            alg=identity(y,b)
            old=mapped(y,b,alg)
            miss=y&~old
            valid=z['valid'].ravel()[:len(mask)][mask]
            who=np.repeat(z['slot'].ravel(),8)[:len(mask)][mask]
            offer=mapped(y,valid[:,None]&(np.arange(8)==who[:,None]),alg)
            can=offer&miss
            arms=mapped(y,get('A')|get('B'),alg)&miss
            actual=mapped(y,get('route'),alg)&miss
            h=b.sum(1)[:,None]
            causes=dict(silent=(h==0)&miss,multiple=(h>=2)&miss,
                 wrong_candidate=(h==1)&miss&~can,rejected=can&~arms,misrouted=arms&~actual,recovered=actual)
            assert np.array_equal(sum(causes.values()),miss)
            assert np.array_equal(get('route'),get('route')|b)
            length=np.zeros_like(y,dtype='i')
            for j in range(y.shape[1]):
                for lo,hi in blocks(y[:,j]):length[lo:hi,j]=hi-lo
            prior=np.vstack([np.zeros((1,y.shape[1]),bool),np.maximum.accumulate(old,axis=0)[:-1]])
            conditions={'all':y,'overlap':y&(y.sum(1)>=2)[:,None],'prior':y&prior,'never_detected_yet':y&~prior,'under10s_total':y&(y.sum(0)<1000)}
            for lo,hi in zip([0,25,50,75,100,200],[25,50,75,100,200,np.inf]):
                conditions['duration_gt_'+str(lo)+'_le_'+str(hi)+'cs']=y&(length>lo)&(length<=hi)
            for name,s in conditions.items():
                parts.append(dict(dataset=job,id=r['id'],group=name,ref=s.sum(),missed=(s&miss).sum(),**{k:(s&v).sum() for k,v in causes.items()}))
            times.append(dict(dataset=job,id=r['id'],utterances=sum(len(blocks(v)) for v in y.T),overlap_events=len(blocks(y.sum(1)>1))))
    write(out/(job+'_diagnosis.csv'),parts);write(out/(job+'_counts.csv'),times)
    print(job,{k:sum(row[k] for row in parts if row['group']=='all') for k in tuple(parts[0])[3:]},flush=True)
if __name__=='__main__':
    for job in sys.argv[1:]:analyze(job)
