"""Measure physical replay ASR quality and isolate target transcription on complete turns."""
import json
from study import csv,dump,np,out,pd
from language_results import predictions
from whisper_like import EnglishTextNormalizer
from meeteval.wer.wer.siso import siso_word_error_rate
dst=out(9)/'ten_speaker_probe'
if not (dst/'language_requests.json').exists():raise SystemExit(0)
rows=json.loads((dst/'language_requests.json').read_text());new=[];wer=[]
ref=pd.read_csv(out(8)/'earnings16/turn_reference_private.csv').set_index('id',verify_integrity=True)
labels=pd.read_csv(dst/'private_key.csv').query("kind=='whole'").set_index('id',verify_integrity=True)
norm=EnglishTextNormalizer()
for r in rows:
    u=r['utterance_id']
    raw=ref.loc[u,'text'];hyp=r['text'];new.append(dict(r,condition='ten_preprobe_oracle_target',text=raw))
    v=siso_word_error_rate(norm(raw),norm(hyp))
    wer.append(dict(id=u,strict=labels.loc[u,'strict'],clean=labels.loc[u,'clean'],
                    reference_words=v.length,asr_errors=v.errors,insertions=v.insertions,deletions=v.deletions,
                    substitutions=v.substitutions,enrollment_words=sum(len(norm(s).split()) for ss in r['profile'].values() for s in ss)))
assert len(rows)==len(new)==19
dump(new,dst/'language_oracle_requests.json')
dump([(q['condition'],q['meeting_id'],q['utterance_id']) for q in new],dst/'oracle_keys.json')
t=pd.DataFrame(wer);csv(t,dst/'whole_target_wer.csv')
reports=[]
for study,g in [('all',t),('strict different source turn',t[t.strict])]:
    reports.append(dict(panel=study,n=len(g),recordings=1,reference_words=g.reference_words.sum(),edits=g.asr_errors.sum(),
                        wer=100*g.asr_errors.sum()/g.reference_words.sum(),enrollment_words=int(g.enrollment_words.iloc[0])))
csv(pd.DataFrame(reports),dst/'target_wer_summary.csv')
outcomes=[]
for model in ['4b-control','30b']:
    p=predictions(9,model)
    if not len(p):continue
    v=p[p.condition.isin(['ten_preprobe_asr','ten_preprobe_oracle_target'])].copy()
    v['y']=v.prediction.eq(v.utterance_id.map(labels.speaker))&v.status.eq('ok')
    pivot=v.pivot(index='utterance_id',columns='condition',values='y')
    if not {'ten_preprobe_asr','ten_preprobe_oracle_target'}<=set(pivot):continue
    complete=pivot.dropna().astype(bool)
    for phase,g in [('all',complete),('strict different source turn',complete[complete.index.map(labels.strict)])]:
        if len(g):
            a,b=g.ten_preprobe_asr,g.ten_preprobe_oracle_target
            outcomes.append(dict(model=model,panel=phase,n=len(g),recordings=1,asr_errors=(~a).sum(),oracle_target_errors=(~b).sum(),
                                 recovered=(~a&b).sum(),introduced=(a&~b).sum(),fixed_context_and_enrollment='actual ASR'))
if outcomes:csv(pd.DataFrame(outcomes),dst/'oracle_target_contrasts.csv')
if any(v['model']=='4b-control' and v['panel']=='all' and v['n']==19 for v in outcomes):
    dump(dict(n=19,eval_recordings=1),dst/'oracle4b_ready.json')
