"""Verify prompts, blind candidate coverage, stochastic repeat controls and the expected intervention census."""
from shared import *
import random,sqlite3
from scipy.special import softmax
import numpy as np,pandas as pd
from language import make,requests,voice,space,panel,conditions,official
from study import aligned
from statistics_revision import fold
def run():
    truth=aligned().set_index(KEY);rows=[];coverage=[];archive=[];restricted=[]
    cfg=readj(src(14)/'endpoint_config.json')
    def matched_audio(k,allowed,voice_only):
        labels=sorted(allowed);vs=np.array([voice[k][s] for s in labels])
        if voice_only:return labels[np.argmax(vs)]
        ang=np.array([space[k][s] for s in labels]);return labels[np.argmax(softmax(vs/cfg['voice_temp'])+softmax(-ang/cfg['spatial_temp']))]
    strata=pd.read_csv(DATA/'ami_language_annotations.csv')
    for domain,jobs,modes,name in [('NOTSOFAR B',panel,conditions,'language'),('AMI',readj(src(8)/'language_requests.json'),['previous10','shuffled10','enroll'],'ami_language')]:
        if domain=='AMI':
            strata=strata[strata.backchannel|strata.reply_to_annotated_elicit|strata.role_terms].set_index(KEY)
            jobs=[r for r in jobs if (r['meeting_id'],r['utterance_id']) in strata.index]
        with sqlite3.connect('file:'+str(RES/name/'responses.sqlite')+'?mode=ro',uri=True) as db:
            saved=pd.read_sql_query('select * from output',db).set_index(['meeting','id','condition'])
        count=0
        for r in jobs:
            k=(r['meeting_id'],r['utterance_id']);y=truth.loc[k,'speaker'] if domain=='NOTSOFAR B' else strata.loc[k,'true']
            for mode in modes:
                if mode=='other_past10' and len(r['history'])<20:continue
                key=(*k,mode);prompt,allowed=make(r,mode);q=saved.loc[key];assert q.input_sha==digest(prompt)
                assert bool(q.valid)==(q.raw.strip() in allowed) and q.prediction==q.raw.strip()
                if domain=='NOTSOFAR B' and (mode.startswith('voice2') or mode.startswith('candidates')):
                    baseline=matched_audio(k,allowed,mode.startswith('voice2'))
                    restricted.append(dict(domain=domain,meeting_id=k[0],utterance_id=k[1],condition=mode,baseline=baseline,real=q.prediction,truth=y,valid=bool(q.valid)))
                rows.append(dict(domain=domain,meeting_id=k[0],utterance_id=k[1],condition=mode,n_candidates=len(allowed),covered=y in allowed,prior_turns=len(r['history']),valid=q.valid,tokens=q.tokens,input_sha=q.input_sha,elapsed_s=q.seconds));count+=1
        assert count==len(saved)
    bk={(r['meeting_id'],r['utterance_id']):r for r in requests};keys={(r['meeting_id'],r['utterance_id']) for r in panel};gates=readj(src(11)/'selective_astra/blind_requests.json')
    orig=src(3)/'astra_context';controls=RES/'astra_controls';design=readj(controls/'design.json')
    for job in design:
        k=job['meeting_id'],job['utterance_id'];c=job['condition'];r=bk[k];q=readj(controls/(c+'_'+k[0]+'.json'));y=truth.loc[k,'speaker']
        if c=='shuffled10':
            old=readj(orig/(k[0]+'_base10.json'));h=list(r['history'][-10:]);random.Random(rankkey(*k,c)).shuffle(h)
            payload=dict(enrollment=r['profile'],previous_utterances=h,current_utterance=r['text']);allowed=sorted(r['profile'])
            archive.append(dict(meeting_id=k[0],utterance_id=k[1],same_ten_rerun=old['predicted_speaker'],original_ten=truth.loc[k,'Astra'],shuffled=q['predicted_speaker'],truth=y))
        else:
            z=next(a for a in gates if (a['meeting_id'],a['utterance_id'])==k and a['condition']=='sv_two_full')
            payload=json.loads(z['content']);allowed=z['roster']
            payload['candidate_scores']={a:dict(voice_cosine_higher_is_better=round(voice[k][a],4),direction_distance_degrees_lower_is_better=round(space[k][a],3)) for a in allowed}
            old=readj(src(11)/'selective_astra/responses'/('sv_two_full_'+k[0]+'_'+k[1]+'.json'))
        if c=='with_scores':
            restricted.append(dict(domain='Astra',meeting_id=k[0],utterance_id=k[1],condition=c,baseline=matched_audio(k,allowed,False),real=q['predicted_speaker'],truth=y,valid=q['inference_status']=='ok'))
        h=digest(json.dumps(payload,ensure_ascii=False));assert h==q['content_sha256']==job['content_sha256'] and old['predicted_speaker']==q['paired_original']
        rows.append(dict(domain='Astra '+c,meeting_id=k[0],utterance_id=k[1],condition=c,n_candidates=len(allowed),covered=y in allowed,prior_turns=len(r['history']),valid=q['inference_status']=='ok',tokens=q['token_usage']['inputTokens'],input_sha=h,elapsed_s=q['inference_time']))
    for tag,sel in [('all official',[(k,r) for k,r in bk.items() if k[0] in official]),('selected local panel',[(k,bk[k]) for k in sorted(keys)])]:
        for selector in ['voice top 2','voice + spatial ranks']:
            ll=[]
            for k,r in sel:
                cand=r['sv_candidates'] if selector=='voice + spatial ranks' else sorted(voice[k],key=lambda s:(-voice[k][s],s))[:2]
                ll.append(dict(meeting_id=k[0],correct=truth.loc[k,'speaker'] in cand))
            d=pd.DataFrame(ll);val,l,h=fold(d,d.correct,1);coverage.append(dict(population=tag,selector=selector,n=len(d),covered=d.correct.sum(),pct=val,low=l,high=h))
    pd.DataFrame(rows).to_csv(DATA/'language_prompt_receipts.csv',index=False);pd.DataFrame(coverage).to_csv(RES/'language_candidate_coverage.csv',index=False);pd.DataFrame(archive).to_csv(DATA/'astra_repeat_control.csv',index=False)
    d0=pd.DataFrame(restricted);d0.to_csv(DATA/'language_matched_audio.csv',index=False);ra=[]
    for (domain,mode),g in d0.groupby(['domain','condition']):
        old=g.baseline!=g.truth;new=(g.real!=g.truth)|~g.valid
        val,lo,hi=fold(g,old.astype(int)-new.astype(int),1)
        ra.append(dict(domain=domain,condition=mode,n=len(g),meetings=g.meeting_id.nunique(),audio_errors=old.sum(),llm_errors=new.sum(),recovered=(old&~new).sum(),harmed=(~old&new).sum(),net_pp=val,low=lo,high=hi))
    pd.DataFrame(ra).to_csv(RES/'language_vs_matched_audio.csv',index=False)
    d=pd.DataFrame(rows);summary=d.groupby(['domain','condition'],as_index=False).agg(n=('valid','size'),meetings=('meeting_id','nunique'),valid=('valid','sum'),covered=('covered','sum'),median_tokens=('tokens','median'),service_or_inference_s=('elapsed_s','sum'))
    summary.to_csv(RES/'language_input_audit.csv',index=False)
if __name__=='__main__':run()
