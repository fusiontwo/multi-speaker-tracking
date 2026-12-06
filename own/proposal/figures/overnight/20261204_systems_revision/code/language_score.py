"""Score actual language interventions, invalid outputs included; human-labelled AMI strata and text-only proxies."""
from shared import *
import re,sqlite3
from xml.etree import ElementTree as ET
import numpy as np,pandas as pd
from statistics_revision import fold
from study import aligned
from scipy.stats import binomtest
ignore=set('the that are you she her them him these this have for how some very well with they there was were which when what why but not think really about just yeah like because could would should going your our their then all been want more from said can get it and into its know'.split())
def words(s):return re.findall(r"[a-z]+",re.sub(r'<[^>]+>',' ',s.lower()))
def tags(r):
    w=words(r['text']);prof={k:{q for text in x for q in words(text) if len(q)>=4 and q not in ignore} for k,x in r['profile'].items()}
    own=[max((len(set(w)&(ss-set.union(set(),*[other for k1,other in prof.items() if k1!=k]))),0)) for k,ss in prof.items()]
    hist=r['history'];prev=hist[-1] if hist else '';prev=prev if isinstance(prev,str) else str(prev)
    return dict(short_backchannel=bool(0<len(w)<=4 and set(w)<=set('yeah yes yep yup no okay ok right uh huh um hmm mhm sure exactly absolutely oh mm true'.split())),
                follows_question='?' in prev,profile_topic_word=max(own,default=0)>0)
def analysis():
    truth=aligned();truth=truth[truth.split=='eval_set'][KEY+['speaker','Acoustic','Spatial','Astra','Qwen']]
    sv=pd.read_csv(src(11)/'policy_predictions.csv').query("policy=='SV uniform'")[KEY+['prediction']].rename(columns={'prediction':'uniform'})
    truth=truth.merge(sv,on=KEY,validate='one_to_one')
    req=readj(src(3)/'blind_requests.json');tagsdf=pd.DataFrame([dict(meeting_id=r['meeting_id'],utterance_id=r['utterance_id'],**tags(r)) for r in req])
    truth=truth.merge(tagsdf,on=KEY,validate='one_to_one');rows=[]
    db=sqlite3.connect('file:'+str(RES/'language/responses.sqlite')+'?mode=ro',uri=True)
    q=pd.read_sql_query('select * from output',db).rename(columns={'meeting':'meeting_id','id':'utterance_id'})
    q=q.merge(truth,on=KEY,validate='many_to_one');q['source']='Qwen 4B Q4 new';q['status']=np.where(q.valid==1,'ok','invalid')
    archive=pd.read_csv(src(3)/'predictions.csv');archive=archive[(archive.model.isin(['Astra','Qwen']))&(archive.split=='eval_set')&archive.condition.isin(['ctx0','base10','full'])].copy()
    # Match all contrasts to the same one-per-meeting Astra context panel.
    officialkeys={(v['meeting_id'],v['utterance_id']) for p in (src(3)/'astra_context').glob('*_base10.json') for v in [readj(p)]}
    archive=archive[[tuple(v) in officialkeys for v in archive[KEY].itertuples(index=False,name=None)]]
    archive=archive[KEY+['model','condition','prediction','status','tokens']].merge(truth,on=KEY);archive['source']=archive.model+' original panel'
    a=[]
    for p in (RES/'astra_controls').glob('*.json'):
        if p.name in ('interruption.json','design.json'):continue
        r=readj(p);a.append(dict(meeting_id=r['meeting_id'],utterance_id=r['utterance_id'],condition=r['condition'],prediction=r['predicted_speaker'],status=r['inference_status'],paired_original=r['paired_original']))
    if a:
        a=pd.DataFrame(a).merge(truth,on=KEY);a['source']='Astra new matched'
    else:a=pd.DataFrame()
    allp=pd.concat([q,archive,a],ignore_index=True);allp.to_csv(DATA/'language_decisions.csv',index=False)
    tables=[]
    def score(g,reference,cond,baseline):
        wrong=(g.prediction!=g.speaker)|(g.status!='ok')
        old=reference.ne(g.speaker);recovered=old&~wrong;harmed=~old&wrong
        p,l,h=fold(g,recovered.astype(int)-harmed.astype(int),1)
        return dict(source=g.source.iloc[0],condition=cond,baseline=baseline,n=len(g),meetings=g.meeting_id.nunique(),errors=wrong.sum(),invalid=(g.status!='ok').sum(),base_errors=old.sum(),recovered=recovered.sum(),harmed=harmed.sum(),net_pp=p,low=l,high=h,exact_p=binomtest(recovered.sum(),(recovered|harmed).sum(),.5).pvalue if (recovered|harmed).any() and not g.meeting_id.duplicated().any() else np.nan)
    for (s,c),g in allp.groupby(['source','condition']):
        source=allp[allp.source==s]
        refs={'uniform S+V':g.uniform}
        if s=='Astra new matched':refs['matched archive without intervention']=g.paired_original
        else:
            for b in (['previous10','candidates_scores_alone','candidates_text','voice2_text','voice2_scores_alone'] if s.startswith('Qwen 4B') else ['base10']):
                orig=source[source.condition==b].set_index(KEY)
                baseline=orig.prediction.where(orig.status=='ok','[invalid]')
                refs[b]=pd.Series(baseline.reindex(pd.MultiIndex.from_frame(g[KEY])).to_numpy(),index=g.index)
        for b,ref in refs.items():
            for name,t in [('all',g),('backchannel proxy',g[g.short_backchannel]),('after question proxy',g[g.follows_question]),('distinctive enrollment term',g[g.profile_topic_word])]:
                t=t.loc[ref.reindex(t.index).notna()]
                if len(t):r=score(t,ref.loc[t.index],c,b);r['stratum']=name;tables.append(r)
    out=pd.DataFrame(tables);out.to_csv(RES/'language_contrasts.csv',index=False)
def ami():
    ami=ROOT.parents[1]/'ami-test-data/amicorpus/ami_public_manual_1.6.2';ns='{http://nite.sourceforge.net/}';actnames={n.get(ns+'id'):n.get('name') for n in ET.parse(ami/'ontologies/da-types.xml').iter('da-type')}
    d=pd.read_csv(src(8)/'scored_cross.csv',keep_default_na=False).query("dataset=='AMI'");roles=pd.read_csv(src(8)/'ami_role_and_movement.csv')[KEY+['role']]
    d=d.merge(roles,on=KEY);raw=[]
    for mid,g in d.groupby('meeting_id'):
        acts={};speaker_events=defaultdict(list)
        for alias in sorted(set(g.source_alias)|set('ABCD')):
            wp=ami/'words'/f'{mid}.{alias}.words.xml';dp=ami/'dialogueActs'/f'{mid}.{alias}.dialog-act.xml'
            if not wp.exists() or not dp.exists():continue
            wordset={int(n.get(ns+'id').rsplit('words',1)[-1]):(float(n.get('starttime')),float(n.get('endtime'))) for n in ET.parse(wp).getroot() if n.get('starttime') and n.get('endtime') and n.tag=='w'}
            for act in ET.parse(dp).iter('dact'):
                ds=[];kind=''
                for node in act:
                    href=node.get('href','')
                    if node.tag==ns+'pointer' and node.get('role')=='da-aspect':kind=actnames.get(href.split('#id(')[-1].rstrip(')'), '')
                    if node.tag==ns+'child':
                        ids=[int(u) for u in re.findall(r'words(\d+)\)',href)]
                        if ids:ds.extend(wordset[k] for k in range(ids[0],ids[-1]+1) if k in wordset)
                if ds:
                    uid=act.get(ns+'id');acts[uid]=kind
                    speaker_events[alias].append((min(x[0] for x in ds),max(x[1] for x in ds),uid,kind))
        ap=ami/'dialogueActs'/f'{mid}.adjacency-pairs.xml';reply=set()
        if ap.exists():
            for pair in ET.parse(ap).iter('adjacency-pair'):
                v={e.get('role'):e.get('href','').split('#id(')[-1].rstrip(')') for e in pair}
                if acts.get(v.get('source'),'').startswith('el.'):reply.add(v.get('target'))
        for r in g.itertuples():
            spans=sorted([(min(r.end_time,b)-max(r.start_time,a),i,k) for a,b,i,k in speaker_events[r.source_alias] if a<r.end_time and b>r.start_time],reverse=True)
            uid,kind=spans[0][1:] if spans and spans[0][0]>=.5*r.duration else ('','')
            content=set(words(r.text));roleterms={'interface','button','ergonomics','marketing','market','customer','industrial','battery','circuit','budget','prototype','remote','designer','design','user','price'}
            raw.append(dict(meeting_id=mid,utterance_id=r.utterance_id,act=kind,reply_to_annotated_elicit=uid in reply,role=r.role,role_terms=bool(content&roleterms) and pd.notna(r.role),backchannel=kind=='bck',true=r.speaker,voice=r.Acoustic,spatial=r.Spatial,qwen=r.Qwen,qstatus=r.Qwen_status))
    x=pd.DataFrame(raw);x.to_csv(DATA/'ami_language_annotations.csv',index=False);rows=[]
    for key,mask in [('all',np.ones(len(x),bool)),('annotated backchannel',x.backchannel),('annotated answer to elicitation',x.reply_to_annotated_elicit),('assigned role + domain term',x.role_terms)]:
        pop=x[mask];g=pop[pop.qstatus.ne('')]
        if len(g):
            wrong=g.qwen.ne(g.true)|g.qstatus.ne('ok');old=g.voice.ne(g.true);p,l,h=fold(g,old.astype(int)-wrong.astype(int),1)
            rows.append(dict(stratum=key,available=len(pop),inferred=len(g),meetings=g.meeting_id.nunique(),voice_errors=old.sum(),llm_errors=wrong.sum(),recovered=(old&~wrong).sum(),harmed=(~old&wrong).sum(),net_pp=p,low=l,high=h))
    pd.DataFrame(rows).to_csv(RES/'ami_language_strata.csv',index=False)
from collections import defaultdict
def ami_interventions():
    path=RES/'ami_language/responses.sqlite'
    if not path.exists():return
    with sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True) as db:
        q=pd.read_sql_query('select * from output',db).rename(columns={'meeting':'meeting_id','id':'utterance_id'})
    anno=pd.read_csv(DATA/'ami_language_annotations.csv')
    data=q.merge(anno,on=KEY,validate='many_to_one')
    data.to_csv(DATA/'ami_intervention_decisions.csv',index=False)
    rows=[]
    for k,g in data.groupby('condition'):
        for ref in ['previous10','shuffled10','enroll','voice']:
            prior=data[data.condition==ref].set_index(KEY) if ref!='voice' else None
            base=g.voice if ref=='voice' else pd.Series(prior.prediction.where(prior.valid==1,'[invalid]').reindex(pd.MultiIndex.from_frame(g[KEY])).to_numpy(),index=g.index)
            for stratum,v in [('any',g),('annotated backchannel',g[g.backchannel]),('annotated answer to elicitation',g[g.reply_to_annotated_elicit]),('assigned role + domain term',g[g.role_terms])]:
                v=v[base.loc[v.index].notna()]
                if v.empty:continue
                old=base.loc[v.index].ne(v.true);wrong=v.prediction.ne(v.true)|v.valid.ne(1)
                gain,lo,hi=fold(v,old.astype(int)-wrong.astype(int),1)
                rows.append(dict(condition=k,comparison=ref,stratum=stratum,n=len(v),meetings=v.meeting_id.nunique(),errors=wrong.sum(),invalid=v.valid.ne(1).sum(),recovered=(old&~wrong).sum(),harmed=(~old&wrong).sum(),net_pp=gain,low=lo,high=hi))
    pd.DataFrame(rows).to_csv(RES/'ami_language_interventions.csv',index=False)
if __name__=='__main__':analysis();ami();ami_interventions()
