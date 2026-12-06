"""Paired Voice/Spatial attribution; held-out, legacy pooled, controlled and external populations stay separate."""
from shared import *
import re
import numpy as np,pandas as pd
from study import aligned,cluster,read_details
from common.data_adapters.audio_features import distance
def durbin(x):return pd.cut(x,[0,.5,.75,1,2,np.inf],labels=['≤0.5','0.5–0.75','0.75–1','1–2','>2'],include_lowest=True)
def gapbin(x):return pd.cut(x,[-1,15,30,60,181],labels=['≤15','15–30','30–60','>60'])
def write(df,file):df.to_csv(DATA/(file+'.csv'),index=False)
def run():
    d=aligned();truth=d[KEY+['speaker','source_speaker','duration','split','num_speakers','room','nearest_enrollment_gap_deg','Spatial','Acoustic']]
    en=readj(ROOT/'spatial-only/results/enrollment.json');cs=read_details('Acoustic')
    for r in truth.itertuples():
        profile=en[r.meeting_id];v=profile[r.speaker]['representative_deg'];adj=min(distance(v,info['representative_deg']) for s,info in profile.items() if s!=r.speaker)
        assert abs(adj-r.nearest_enrollment_gap_deg)<1e-6
    x=pd.read_csv(ROOT/'common/manifests'/RID/'master_evaluation_only_v2.csv');x=x[x.evaluation_status=='included']
    d=truth.merge(x[KEY+['estimated_snr','overlap_ratio','scenario']],on=KEY,validate='one_to_one').merge(pd.read_csv(src(6)/'enrollment_similarity.csv'),on=['meeting_id','speaker'],validate='many_to_one')
    d['correct_enroll_cosine']=[cs.loc[(r.meeting_id,r.utterance_id),'cosine_similarity'][r.speaker] for r in d.itertuples()]
    raw=pd.DataFrame(v for p in sorted((src(6)/'interventions').glob('*.jsonl')) for v in map(json.loads,p.read_text().splitlines()))
    assert not raw.duplicated(KEY+['kind','level','rep']).any()
    raw=raw.merge(truth.drop(columns=['Spatial','Acoustic']),on=KEY,validate='many_to_one')
    entries=[];joint=[]
    def prepare(g):
        s=g.Spatial.eq(g.speaker);v=g.Acoustic.eq(g.speaker)
        return g.assign(v_only=(v&~s).astype(float),s_only=(~v&s).astype(float),both=(v&s).astype(float),neither=(~v&~s).astype(float),v_error=(~v).astype(float),s_error=(~s).astype(float),advantage=v.astype(float)-s.astype(float))
    metrics=['v_only','s_only','both','neither','v_error','s_error','advantage']
    def emit(pop,axis,level,g,target):
        if len(g)==0:return
        t=g.groupby(KEY,as_index=False)[metrics].mean()
        row=dict(population=pop,axis=axis,level=str(level),n=len(t),meetings=t.meeting_id.nunique(),decisions=len(g))
        for c in metrics:
            val,lo,hi=cluster(t,t[c],np.ones(len(t)))
            row.update({c:val,c+'_lo':lo if row['meetings']>=2 else np.nan,c+'_hi':hi if row['meetings']>=2 else np.nan})
        assert abs(sum(row[c] for c in metrics[:4])-100)<1e-7
        row['direction_supported_descriptive']=len(t)>=20 and row['meetings']>=5 and (row['advantage_lo']>0 or row['advantage_hi']<0)
        target.append(row)
    def cross(pop,frame,timecat,gapcat):
        for duration in timecat.cat.categories:
            for gap in gapcat.cat.categories:
                before=len(joint);emit(pop,'duration x angular gap',duration,frame[(timecat==duration)&(gapcat==gap)],joint)
                if len(joint)==before:joint.append(dict(population=pop,axis='duration x angular gap',level=str(duration),n=0,decisions=0,meetings=0,direction_supported_descriptive=False))
                joint[-1].update(duration=str(duration),gap=str(gap))
    for scope,g in [('A all',d),('B official',d[d.split=='eval_set'])]:
        g=prepare(g);db=durbin(g.duration);gb=gapbin(g.nearest_enrollment_gap_deg);cross(scope,g,db,gb)
        factors={'natural duration':db,'registered gap':gb,'participants':g.num_speakers,'natural SNR proxy dB':pd.cut(g.estimated_snr,[-np.inf,0,5,10,20,np.inf]).astype(str),'true centroid cosine (diagnostic)':pd.cut(g.correct_enroll_cosine,[-1,.25,.5,.75,1.01]).astype(str),'enrollment dispersion':pd.cut(g.within_reference_dispersion,[-1,.1,.25,.5,2]).astype(str)}
        for axis,value in factors.items():
            for level,t in g.groupby(value,observed=True):emit(scope,axis,level,t,entries)
        for tag in ['NaturalMeeting','WalkAndTalk','TalkNearWhiteboard','LeaveAndJoin','ShortTurnsOverlap']:
            m=g.scenario.fillna('').str.contains('#'+tag+r'(?=[=,\s]|$)');emit(scope,'meeting scenario tag',tag,g[m],entries)
    for scope,g in [('A controlled',raw),('B controlled',raw[raw.split=='eval_set'])]:
        g=prepare(g)
        for (kind,level),t in g.groupby(['kind','level']):emit(scope,kind,level,t,entries)
        crop=g[g.kind=='crop'];cross(scope,crop,pd.Categorical(crop.level,ordered=True).to_series(index=crop.index) if hasattr(pd.Categorical(crop.level),'to_series') else crop.level.astype('category'),gapbin(crop.nearest_enrollment_gap_deg))
    external=pd.read_csv(src(8)/'scored_cross.csv')
    for dataset,g in external.groupby('dataset'):
        # Missing spatial input is distinct from an invalid prediction.
        g=prepare(g[g.sp_available==True]);emit(dataset+' full array','all','all',g,entries)
        for k,t in g.groupby(durbin(g.duration),observed=True):emit(dataset+' full array','natural duration',k,t,entries)
    post=pd.read_csv(src(5)/'ami_posture_matched_targets.csv');write(post.groupby(['meeting_id','annotation'],as_index=False).agg(n=('speaker','size'),speakers=('speaker','nunique'),spatial_errors=('s_error','sum'),voice_errors=('v_error','sum')),'ami_posture')
    write(pd.DataFrame(entries),'condition_summary');write(pd.DataFrame(joint),'condition_joint');write(d,'condition_targets')
    a=pd.DataFrame([json.loads(x) for x in (ROOT/'acoustic-only/results/details.jsonl').read_text().splitlines()]);assert len(a)==len(d)==902
if __name__=='__main__':run()
