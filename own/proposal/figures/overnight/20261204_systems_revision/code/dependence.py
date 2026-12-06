"""Cluster sensitivity and exploratory multiplicity control. Tests never choose an operating point."""
from shared import *
from statistics_revision import fold
from conditions import durbin,gapbin
from itertools import product
import numpy as np,pandas as pd
membership=pd.read_csv(src(1)/'scoring_cluster_membership.csv').query("population=='B'")[['meeting_id','room','roster','alias_component']]
def tests(family,contrast,df,num,den,rows):
    z=df[['meeting_id']].assign(num=np.asarray(num),den=np.broadcast_to(np.asarray(den),len(df))).merge(membership,on='meeting_id',validate='many_to_one')
    for unit in ['meeting_id','room','roster','alias_component']:
        m=z.groupby(unit).num.sum().values;size=len(m);point,lo,hi=fold(z,z.num,z.den,unit=unit)
        if size<3:p=lo=hi=np.nan;exact=False
        else:
            nz=m[abs(m)>1e-9];exact=len(nz)<=15
            if len(nz)==0:p=1.
            else:
                rng=np.random.default_rng(SEED)
                draws=np.array(list(product([-1,1],repeat=len(nz)))) if exact else rng.choice([-1,1],size=(30000,len(nz)))
                hits=np.sum(np.abs(draws@nz)>=abs(nz.sum())-1e-8);p=hits/len(draws) if exact else (hits+1)/(len(draws)+1)
        rows.append(dict(family=family,contrast=contrast,unit=unit,clusters=size,point_pp=point,low=lo,high=hi,p=p,exact=exact))
def run():
    rows=[];d=pd.read_csv(DATA/'condition_targets.csv').query("split=='eval_set'");d['dur']=durbin(d.duration);d['gap']=gapbin(d.nearest_enrollment_gap_deg)
    for (duration,gap),g in d.groupby(['dur','gap'],observed=True):
        tests('natural joint grid',str(duration)+'s / '+str(gap)+'°',g,g.Acoustic.eq(g.speaker).astype(int)-g.Spatial.eq(g.speaker).astype(int),1,rows)
    raw=pd.DataFrame(json.loads(line) for p in (src(6)/'interventions').glob('*.jsonl') for line in p.read_text().splitlines());raw=raw[raw.kind=='crop'].merge(d[KEY+['speaker']],on=KEY,validate='many_to_one')
    for dur,g in raw.groupby('level'):
        g=g.assign(diff=(g.Acoustic==g.speaker).astype(int)-(g.Spatial==g.speaker).astype(int)).groupby(KEY,as_index=False).agg(diff=('diff','mean'))
        tests('controlled crop',str(dur),g,g['diff'],1,rows)
    raw['diff']=(raw.Acoustic==raw.speaker).astype(int)-(raw.Spatial==raw.speaker).astype(int)
    matched=raw.pivot_table(index=KEY,columns='level',values='diff').reset_index()
    tests('specified crop interaction','0.75 minus 0.25 s',matched,matched[.75]-matched[.25],1,rows)
    t=pd.read_csv(DATA/'projection_meetings.csv');baseline=t[t.method=='multi'].set_index('meeting_id')
    for method,g in t[t.method!='multi'].groupby('method'):
        tests('output cardinality',method,g,g.fixed_error-baseline.reindex(g.meeting_id).fixed_error.to_numpy(),g.den,rows)
    rates=pd.read_csv(DATA/'utility_gate_meetings.csv')
    for (gate,q),g in rates.groupby(['gate','budget']):
        a=g[g.method=='before + after'];b=g[g.method=='before only'].set_index('meeting_id').reindex(a.meeting_id)
        tests(gate+' paid veto budget',q,a,b.der.to_numpy()-a.der,a.den,rows)
    g=pd.read_csv(DATA/'channel_detected_meetings.csv');a=g[g.policy=='buffer'];b=g[g.policy=='fixed6'].set_index('meeting_id').reindex(a.meeting_id)
    tests('detected channel', 'buffer compared with fixed6',a,b.der.to_numpy()-a.der,a.den,rows)
    r=pd.DataFrame(rows);r['p_holm']=np.nan
    for _,x in r.dropna(subset='p').groupby(['family','unit']):
        x=x.sort_values('p');r.loc[x.index,'p_holm']=np.minimum(1,np.maximum.accumulate(x.p.to_numpy()*np.arange(len(x),0,-1)))
    r.to_csv(RES/'dependence_and_multiplicity.csv',index=False)
if __name__=='__main__':run()
