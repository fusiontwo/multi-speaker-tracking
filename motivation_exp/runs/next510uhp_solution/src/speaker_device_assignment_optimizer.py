"""Exact branch assignment search for 10 speakers; never changes timeline."""
import itertools,json
import numpy as np
from common import R,PROJECT,dump

def merged_by_speaker(rows):
    out={}
    for sp in sorted({r['speaker'] for r in rows}):
        intervals=[]
        for r in sorted([r for r in rows if r['speaker']==sp],key=lambda r:r['start']):
            if intervals and r['start']<=intervals[-1][1]:intervals[-1][1]=max(intervals[-1][1],r['end'])
            else:intervals.append([r['start'],r['end']])
        out[sp]=intervals
    return out

def main():
    rows=json.loads((PROJECT/'datasets/longform_10speaker/utterance_timeline.json').read_text())
    spans=merged_by_speaker(rows);speakers=list(spans);n=len(speakers);events=[]
    for i,sp in enumerate(speakers):
        for a,b in spans[sp]:events.extend([(a,i,1),(b,i,-1)])
    events.sort();active=set();last=0;segments=[];dur=np.zeros(1<<n);pair=np.zeros((n,n));counts=np.zeros((n,n),int)
    for t,group in itertools.groupby(events,key=lambda x:x[0]):
        if t>last:
            mask=sum(1<<i for i in active);dur[mask]+=t-last;segments.append(dict(start=last,end=t,speakers=[speakers[i] for i in sorted(active)],mask=mask))
            for i,j in itertools.combinations(active,2):pair[i,j]+=t-last;pair[j,i]+=t-last
        for _,i,d in group:
            if d>0:active.add(i)
            else:active.remove(i)
        last=t
    for i,j in itertools.combinations(range(n),2):
        counts[i,j]=counts[j,i]=sum(max(a,c)<min(b,d) for a,b in spans[speakers[i]] for c,d in spans[speakers[j]])
    masks=np.flatnonzero(dur);pop=np.array([int(m).bit_count() for m in range(1<<n)])
    group_cost={mask:float(dur[(pop[np.arange(1<<n)&mask]>1)].sum()) for mask in range(1<<n)}
    best=None;best_pair=None;tested=0;full=set(range(n))
    for aa in itertools.combinations(range(n),4):
        rem=sorted(full-set(aa));ma=sum(1<<i for i in aa)
        for bb in itertools.combinations(rem,3):
            cc=sorted(set(rem)-set(bb))
            if tuple(bb)>tuple(cc):continue
            groups=[list(aa),list(bb),cc];ms=[sum(1<<i for i in g) for g in groups]
            bad=np.logical_or.reduce([pop[masks&m]>1 for m in ms]);union=float(dur[masks[bad]].sum())
            pairloss=float(sum(pair[i,j] for g in groups for i,j in itertools.combinations(g,2)))
            z=dict(groups=groups,conflict_union_s=union,conflict_pair_s=pairloss)
            if best is None or (union,pairloss)<(best['conflict_union_s'],best['conflict_pair_s']):best=z
            if best_pair is None or (pairloss,union)<(best_pair['conflict_pair_s'],best_pair['conflict_union_s']):best_pair=z
            tested+=1
    assignment={speakers[i]:g for g,ss in enumerate(best['groups']) for i in ss}
    device_groups=list(json.loads((R/'results/topology.json').read_text())['groups'].values())
    mapping={speakers[i]:dev for members,devices in zip(best['groups'],device_groups) for i,dev in zip(members,devices)}
    conflicts=[dict(**s,branch_speakers={str(g):[sp for sp in s['speakers'] if assignment[sp]==g] for g in range(3)}) for s in segments if any(sum(assignment[sp]==g for sp in s['speakers'])>1 for g in range(3))]
    maxclique=[]
    for size in range(1,n+1):
        for subset in itertools.combinations(range(n),size):
            if all(pair[i,j]>0 for i,j in itertools.combinations(subset,2)):maxclique=list(subset)
    # Exact graph coloring lower bound, unconstrained group sizes.
    order=sorted(range(n),key=lambda i:-np.count_nonzero(pair[i]));colors=[-1]*n
    def color(k,pos=0):
        if pos==n:return list(colors)
        i=order[pos]
        for c in range(k):
            if all(colors[j]!=c or pair[i,j]==0 for j in range(n)):
                colors[i]=c;got=color(k,pos+1)
                if got is not None:return got
                colors[i]=-1
        return None
    chromatic=None;coloring=None
    for k in range(len(maxclique),n+1):
        coloring=color(k)
        if coloring is not None:chromatic=k;break
    stats={str(k):float(dur[pop==k].sum()) for k in range(n+1)}
    result=dict(speakers=speakers,source='ICSI Buw001 2008..4108 s, human MRT intervals; existing pseudo-stems are not clean isolated sources',
        duration_s=2100,utterances=len(rows),activity_seconds=stats,pair_overlap_seconds=pair.tolist(),pair_overlap_count=counts.tolist(),
        partitions_tested=tested,best_union_objective=best,best_pair_objective=best_pair,mapping=mapping,
        branch_assignment=assignment,conflict_intervals=conflicts,chromatic_number=chromatic,one_coloring=coloring,
        max_clique=[speakers[i] for i in maxclique],
        preserves_every_overlap_under_observed_one_per_branch=best['conflict_union_s']==0,
        assumptions=['Static speaker-to-device mapping. Empirical capacity one active stream per nearest hub branch.',
                     'Zero initialization overhead here; finite startup/close time can only add constraints.',
                     'Graph-coloring impossibility is conditional on the measured branch capacity, not a claim that every hardware workaround is impossible.'])
    dump(R/'results/assignment_optimization.json',result);dump(R/'data/natural_activity_segments.json',segments)
    print('Exact partitions',tested,'best',best,'chromatic',chromatic,'clique',result['max_clique'],'activity',stats,flush=True)

if __name__=='__main__':main()
