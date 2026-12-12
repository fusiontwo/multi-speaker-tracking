"""Compare both language models on exactly the same target and six verified transcript contexts."""
import hashlib
import sqlite3
from study import *
dst=out(3)
source=json.loads((dst/'blind_requests.json').read_text())
pack={(r['meeting_id'],r['utterance_id']):r for r in source}
system=json.loads((dst/'design.json').read_text())['system']
conditions=['ctx0','ctx3','base10','ctx20','ctx30','full']
score=pd.read_csv(dst/'predictions.csv',keep_default_na=False)
score=score[score.model.isin(['Qwen','Astra'])&score.condition.isin(conditions)].copy()
score['err']=score.prediction.ne(score.speaker)|score.status.ne('ok')
wide=score.pivot(index=KEY,columns=['model','condition'],values='err').reindex(columns=pd.MultiIndex.from_product([['Qwen','Astra'],conditions]))
complete=wide.dropna()
local=sqlite3.connect('file:'+str(dst/'30b.sqlite')+'?mode=ro',uri=True)
hashes={(m,u,c):h for c,m,u,h in local.execute('select condition,meeting_id,utterance_id,prompt_hash from records')}
local.close()
rows=[];audit=[]
for m,u in complete.index:
    q=pack[m,u]
    for condition in conditions:
        length={'ctx0':0,'ctx3':3,'base10':10,'ctx20':20,'ctx30':30,'full':len(q['history'])}[condition]
        history=q['history'][-length:] if length else []
        payload=json.dumps(dict(enrollment=q['profile'],previous_utterances=history,current_utterance=q['text']),ensure_ascii=False)
        body_hash=hashlib.sha256(payload.encode()).hexdigest()
        receipt=json.loads((dst/'astra_context'/(m+'_'+condition+'.json')).read_text())
        assert receipt['utterance_id']==u and receipt['content_sha256']==body_hash
        rendered='<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\n'+payload+'<|im_end|>\n<|im_start|>assistant\n'
        assert hashes[m,u,condition]==hashlib.sha256(rendered.encode()).hexdigest()
        audit.append(dict(meeting_id=m,utterance_id=u,condition=condition,actual_prior_turns=len(history),shared_input_sha256=body_hash))
assignment=score.drop_duplicates(KEY).set_index(KEY).split
for cohort in ['all','eval_set']:
    t=complete if cohort=='all' else complete[assignment.reindex(complete.index).eq(cohort)]
    if t.empty:continue
    for condition in conditions:
        q0=t['Qwen','base10'].astype(float);a0=t['Astra','base10'].astype(float)
        qc=t['Qwen',condition].astype(float);ac=t['Astra',condition].astype(float)
        item=dict(population=cohort,condition=condition,n=len(t),meetings=t.index.get_level_values('meeting_id').nunique(),
                  qwen_10_sae=100*q0.mean(),qwen_sae=100*qc.mean(),astra_10_sae=100*a0.mean(),astra_sae=100*ac.mean())
        for name,change in [('qwen',qc-q0),('astra',ac-a0),('qwen_minus_astra',(qc-q0)-(ac-a0))]:
            pp,lo,hi=cluster(t.index.to_frame(index=False),change,np.ones(len(t)))
            item.update({name+'_delta_pp':pp,name+'_low':lo,name+'_high':hi})
        rows.append(item)
csv(pd.DataFrame(rows),dst/'context_model_interaction.csv')
csv(pd.DataFrame(audit),dst/'context_shared_input_hashes.csv')
