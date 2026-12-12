"""Use independent AMI scenario and movement annotations to interpret coverage and errors."""
from xml.etree import ElementTree as ET
from study import *

ami=ROOT.parents[1]/'ami-test-data/amicorpus/ami_public_manual_1.6.2'
info={m.get('observation'):m for m in ET.parse(ami/'corpusResources/meetings.xml').iter('meeting')}
d=pd.read_csv(out(8)/'scored_cross.csv',keep_default_na=False).query("dataset=='AMI'").copy()
rows=[]
for (m,s),g in d.groupby(['meeting_id','source_alias']):
    meta=info[m];person=next((k for k in meta.findall('speaker') if k.get('nxt_agent')==s),None)
    f=ami/'movement'/f'{m}.{s}.movement.xml'
    events=[] if not f.exists() else [(float(k.get('starttime')),float(k.get('endtime')),k.get('type')) for k in ET.parse(f).iter('movement') if k.get('starttime') and k.get('endtime')]
    for r in g.itertuples():
        vals=sorted([(min(r.end_time,b)-max(r.start_time,a),name) for a,b,name in events if b>r.start_time and a<r.end_time],reverse=True)
        rows.append(dict(meeting_id=m,utterance_id=r.utterance_id,role=person.get('role','') if person is not None else '',camera=person.get('camera','') if person is not None else '',series=m[:-1],
                         meeting_type=meta.get('type',''),annotation=vals[0][1] if vals else 'unannotated',dominant_fraction=vals[0][0]/r.duration if vals else 0))
z=d.merge(pd.DataFrame(rows),on=KEY,validate='one_to_one')
csv(z[KEY+['speaker','role','camera','series','meeting_type','annotation','dominant_fraction']],out(8)/'ami_role_and_movement.csv')
res=[]
for criterion in ['role','meeting_type','annotation']:
    for val,g in z.groupby(criterion,dropna=False):
        for m in ['Qwen','Spatial','Acoustic']:
            part=g[g[m].ne('')].copy()
            if part.empty:continue
            wrong=part[m].ne(part.speaker);sae,lo,hi=cluster(part,wrong,np.ones(len(part)))
            res.append(dict(criterion=criterion,category=val,model=m,n=len(part),meetings=part.meeting_id.nunique(),unique_series=part.series.nunique(),errors=wrong.sum(),sae=sae,
                            low=lo if part.meeting_id.nunique()>1 else np.nan,high=hi if part.meeting_id.nunique()>1 else np.nan))
csv(pd.DataFrame(res),out(8)/'ami_role_and_movement_metrics.csv')
# Restrict the posture comparison to speakers observed in BOTH conditions in the
# same array-equipped meeting. Posture labels never reach SRP or enrollment.
details={}
for f in (out(8)/'audio_predictions').glob('*.json'):
    for r in json.loads(f.read_text())['predictions']:
        if r.get('angles'):details[(r['meeting_id'],r['utterance_id'])]=r['angles']
arr=z[z.sp_available.astype(str).str.lower().eq('true')&z.annotation.isin(['sit','stand_whiteboard'])].copy()
matched=arr.groupby(['meeting_id','source_alias']).annotation.transform('nunique').eq(2)
arr=arr[matched].copy();arr['s_error']=arr.Spatial.ne(arr.speaker);arr['v_error']=arr.Acoustic.ne(arr.speaker)
arr['distance_from_registered_deg']=[details[(r.meeting_id,r.utterance_id)][r.speaker] for r in arr.itertuples()]
csv(arr[KEY+['source_alias','role','speaker','annotation','dominant_fraction','duration','s_error','v_error','distance_from_registered_deg']],out(5)/'ami_posture_matched_targets.csv')
if len(arr):
    p=arr.groupby(['meeting_id','source_alias','annotation']).agg(samples=('s_error','size'),spatial_errors=('s_error','sum'),acoustic_errors=('v_error','sum'),median_registered_angle_error=('distance_from_registered_deg','median')).reset_index()
    csv(p,out(5)/'ami_posture_within_speaker.csv')
