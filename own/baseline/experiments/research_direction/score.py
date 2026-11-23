"""Reference-only scorer. Predictions are persisted and hashed before this program reads labels."""
import argparse
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .common import OUT, digest, read, save, sessions

MODES=('acoustic','spatial','fusion')
def ids(v):
    return set(filter(None,str(v).split('|')))


def assignment(pred, ref):
    pp=sorted(set().union(*pred)); rr=sorted(set().union(*ref))
    counts=np.zeros((len(pp),len(rr)),int)
    for p,r in zip(pred,ref):
        for a in p:
            for b in r:
                counts[pp.index(a),rr.index(b)]+=1
    i,j=linear_sum_assignment(-counts)
    return {pp[a]:rr[b] for a,b in zip(i,j) if counts[a,b]>0}


def annotated(row, df):
    df=df.copy()
    times=df.block.to_numpy()+.5
    valid=np.zeros(len(times),bool)
    for a,b in row['uem']:
        valid |= (times>=a)&(times<b)
    df=df[valid].copy()
    times=times[valid]
    refs=[set() for _ in times]
    turn_ids=[defaultdict(set) for _ in times]
    starts=[{} for _ in times]
    previous={}
    for u in sorted(row['utterances'],key=lambda u:u['start']):
        key=u['speaker'];a=u['start'];b=u['end']
        gap=a-previous[key] if key in previous else None
        for n in np.flatnonzero((times>=a)&(times<b)):
            refs[n].add(key);turn_ids[n][key].add(u['utterance_id'])
            if times[n]<a+2 and (gap is None or gap>=30):
                starts[n][key]='first' if gap is None else 'long'
        previous[key]=max(b,previous.get(key,0))
    base=[ids(s) for s in df.base]
    before=assignment(base,refs)
    leftovers=[r-set(before.values()) for r in refs]
    novel=[{k} if str(k).startswith('N') else set() for k in df.emit]
    mapping=before|assignment(novel,leftovers)
    out=[]; track_turns=defaultdict(set)
    for n,(_,v) in enumerate(df.iterrows()):
        r=refs[n]; predicted={before.get(k,'?'+k) for k in base[n]}
        truth=next(iter(r)) if len(r)==1 else ''
        memory={before.get(k,'?'+k) for k in ids(v.gallery)}
        event=starts[n].get(truth,'') if truth else ''
        target=mapping.get(v.emit,'?'+v.emit)
        gain=bool(v.emit and target in r-predicted)
        damage=bool(v.emit and target not in r-predicted)
        if gain and v.emit.startswith('N'):
            track_turns[v.emit].update(turn_ids[n][target])
        z=dict(session=row['session'],room=row['metadata']['Room'],split=row['split'],block=v.block,
               truth='|'.join(sorted(r)),base_ref='|'.join(sorted(predicted)),ref_k=len(r),base_k=len(base[n]),
               base_correct=(r==predicted),missing_count=len(r)>len(base[n]),confusion=min(len(r),len(base[n]))-len(r&predicted),
               miss=max(0,len(r)-len(base[n])),fa=max(0,len(base[n])-len(r)),
               gap=v.proposal=='gap',overlap=v.proposal=='overlap',emit=v.emit,birth=v.birth,
               gain=gain,damage=damage,damage_correct=damage and r==predicted,trial=bool(v.proposal),
               known=bool(truth and truth in memory),event=event,keep=bool(truth and truth in predicted),
               has_gallery=bool(memory),rank=v['rank'],vad=v.vad)
        for m in MODES:
            z[m]=bool(truth and before.get(v[m])==truth)
            z[m+'_score']=v[m+'_score']
        out.append(z)
    births=[dict(session=row['session'],track=k,reference=mapping.get(k,''),turns=len(track_turns[k]),
                 correct_blocks=sum(x['gain'] and x['emit']==k for x in out),
                 false_blocks=sum(x['damage'] and x['emit']==k for x in out)) for k in sorted(set.union(set(),*novel))]
    return out,births


def load(stage):
    f=OUT/('dev_candidates.csv.gz' if stage=='dev' else 'blind_decisions.csv.gz')
    assert digest(f)==read(OUT/(stage+'_decision_receipt.json'))['file']
    source=pd.read_csv(f,keep_default_na=False,dtype={k:str for k in ['base','gallery','emit',*MODES]})
    manifest=sessions();rows=[];tracks=[]
    for sid,v in source.groupby('session'):
        z,b=annotated(manifest[sid],v);rows+=z;tracks+=b
    return pd.DataFrame(rows),pd.DataFrame(tracks)


def bootstrap(v, num, den=None, cluster='session'):
    n=v.groupby(cluster)[num].sum()
    d=v.groupby(cluster)[den].sum() if den else pd.Series(1,index=n.index)
    rng=np.random.default_rng(20261123)
    idx=rng.integers(0,len(n),(6000,len(n)))
    q=n.to_numpy()[idx].sum(1)/d.to_numpy()[idx].sum(1)
    return [float(n.sum()/d.sum()),*np.quantile(q,[.025,.975]).tolist()]


def main(stage):
    if stage=='calibrate':
        d,_=load('dev')
        known=d[(d.ref_k==1)&d.known&(d.base_k==1)&(d.vad>=.6)]
        rank=d[(d.ref_k==1)&(d.base_k==1)]
        rule={m:float(known[m+'_score'].quantile(.1)) for m in MODES}
        rule['rank']=float(rank['rank'].quantile(.9))
        save(OUT/'calibration.json',dict(thresholds=rule,known_bins=len(known),rank_bins=len(rank),dev_sessions=sorted(d.session.unique()),
                                         dev_candidates=digest(OUT/'dev_candidates.csv.gz')))
        return
    d,tracks=load('blind')
    d['one']=1
    rule=read(OUT/'calibration.json')['thresholds']
    for m in MODES:
        d[m+'_accept']=d[m+'_score']>=rule[m]
        d[m+'_gated']=np.where(d[m+'_accept'],d[m],d.keep)
    d.to_csv(OUT/'scored_blocks.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    tracks.to_csv(OUT/'new_tracks.csv',index=False)
    d=d[d.split=='test'].copy()
    results=[];summary=[]
    for policy,mask in [('all',d.one==1),('inactive',d.base_k==0),('one active',d.base_k==1),('two or more active',d.base_k>=2)]:
        t=d[mask].copy()
        t['detected']=t.trial&t.missing_count;t['net']=t.gain.astype(int)-t.damage.astype(int)
        totals=t[['one','missing_count','trial','detected','gain','damage','damage_correct','birth','miss','fa','confusion','ref_k']].sum()
        summary.append(dict(stratum=policy,**totals.astype(int).to_dict(),net_per_meeting=bootstrap(t,'net'),
                            net_per_room=bootstrap(t,'net',cluster='room')))
    base=d[(d.ref_k==1)&(d.base_k==1)&d.has_gallery&(d.vad>=.6)].copy()
    for name,sub in [('all eligible',base),('first',base[base.event=='first']),('long',base[base.event=='long'])]:
        for m in ['keep',*MODES,*[k+'_gated' for k in MODES]]:
            t=sub.copy()
            t['delta']=t[m].astype(int)-t.keep.astype(int)
            t['over_acoustic']=t[m].astype(int)-t.acoustic.astype(int)
            t['over_acoustic_gated']=t[m].astype(int)-t.acoustic_gated.astype(int)
            support=t.groupby('session').size()
            results.append(dict(event=name,policy=m,bins=len(t),sessions=len(support),correct=int(t[m].sum()),
                                fixed=int((t[m]&~t.keep).sum()),damaged=int((~t[m]&t.keep).sum()),
                                accuracy=bootstrap(t,m,'one'),delta_keep=bootstrap(t,'delta','one'),
                                delta_acoustic=bootstrap(t,'over_acoustic','one'),delta_acoustic_gated=bootstrap(t,'over_acoustic_gated','one'),
                                room_delta_keep=bootstrap(t,'delta','one',cluster='room')))
    counts=[]
    for name,t in [('all',d),('eligible',base)]:
        for event in ['first','long']:
            q=t[t.event==event]
            counts.append(dict(cohort=name,event=event,n=len(q),sessions=q.session.nunique(),mapped_in_gallery=int(q.known.sum()),
                               **{m+'_unknown':int((~q[m+'_accept']).sum()) for m in MODES}))
    selected=tracks[tracks.session.isin(d.session)]
    save(OUT/'pilot_summary.json',dict(activity=summary,identity=results,open_set=counts,
                 novel=dict(emitted=len(selected),mapped=int(selected.reference.ne('').sum()),
                            repeated=int((selected.turns>=2).sum()),correct_blocks=int(selected.correct_blocks.sum()),
                            false_blocks=int(selected.false_blocks.sum()))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['calibrate','evaluate']);main(p.parse_args().stage)
