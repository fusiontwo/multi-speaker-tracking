"""Case-level evidence, auditable guessing nulls and one explicitly specified oracle transcript assignment."""
from itertools import combinations
from study import *
from oracle_metrics import score_meeting
from whisper_like import EnglishTextNormalizer
dst=out(7);d=aligned();e=pd.read_csv(ROOT/'manifests/enrollment.csv');nulls=[];oracle=[]
for mid,g in d.groupby('meeting_id'):
    reg=e[e.meeting_id==mid];prior=reg.groupby('speaker').duration.sum().idxmax()
    last=reg.sort_values('end_time').speaker.iloc[-1]
    for pred,policy in [(prior,'largest prior enrollment talk time'),(last,'speaker of last registered segment'),(min(reg.speaker),'most reference turns, lexical tie break')]:
        wrong=g.speaker.ne(pred)
        nulls.append(dict(meeting_id=mid,policy=policy,n=len(g),errors=wrong.sum(),prediction=pred))
csv(pd.DataFrame(nulls),dst/'causal_simple_baselines.csv')
normal=EnglishTextNormalizer();d['words']=d.text.map(normal)
for n in [2,3,4]:
    for ms in combinations(MODELS,n):
        # If all options are wrong, use a deterministic fixed fallback; cpWER then depends on this choice.
        fallback=next(m for m in ['Acoustic','Spatial','Astra','Qwen'] if m in ms)
        er=d[list(ms)].ne(d.speaker,axis=0).all(axis=1)
        g=d.assign(O_inference_status='ok',O_predicted_speaker=np.where(er,d[fallback],d.speaker))
        times=[score_meeting(t,'O') for _,t in g.groupby('meeting_id')]
        oracle.append(dict(models='+'.join(ms),fallback=fallback,n=len(g),fixed_id_sae=100*er.mean(),
                           fixed_id_time=100*g.loc[er,'duration'].sum()/g.duration.sum(),
                           der=100*sum(x['der_seconds'] for x in times)/g.duration.sum(),
                           reference_transcript_cpwer=100*sum(x['edits'] for x in times)/sum(x['reference_words'] for x in times)))
csv(pd.DataFrame(oracle),dst/'oracle_transcript_assignment.csv')
cases=json.loads((dst/'sv_cases.json').read_text())
notes={
('MTG_30917','u0122'):'표적 전사는 인식불가 태그 하나다. 앞 발화와 예시가 유일한 텍스트 단서다.',
('MTG_32003','u0267'):'머뭇거림 um만 포함한다. 이 회의에서 다음 공동 실패와 같은 S/V 오답 쌍이 반복된다.',
('MTG_32003','u0271'):'Astra만 맞혔다. 잘린 구문과 낮은 음성 점수 차가 관찰되며 텍스트만으로 화자가 특정되는지는 불명확하다.',
('MTG_32062','u0044'):'두 LLM이 짧은 동의 응답을 맞혔다. 앞 문장에 언급된 이름은 발화자의 신원과 다를 수 있다.',
('MTG_32073','u0217'):'표적과 바로 앞 전사 모두 인식불가 태그다. 텍스트의 직접 화자 단서가 관측되지 않는다.',
('MTG_32084','u0121'):'웃음 태그만 남은 발화에서 네 모델이 같은 오답을 냈다. 큰 공간 margin도 오분류를 막지 못했다.',
('MTG_32311','u0127'):'Yeah가 동의 문장 뒤에 온다. S/V가 서로 다른 오답을 내고 음성 1–2위 차가 작다.',
('MTG_32345','u0008'):'앞 화제인 부스 기획을 이어가는 긴 발화다. 두 LLM이 맞혔고 공간·음성의 1–2위 차가 모두 작다. 주제 연속성은 가능한 단서다.',
('MTG_32345','u0025'):'같은 회의·정답 화자의 긴 발화에서 S/V 오답과 작은 margin이 반복되지만 이번에는 두 LLM도 틀렸다.',
('MTG_30835','u0071'):'질문 뒤에 짧은 머뭇거림이 온다. 앞선 발화의 전사로 응답 화자를 특정하기 어렵다.',
('MTG_30835','u0074'):'같은 화자의 웃음 태그 발화에서 Spatial 오답이 반복되고 음성의 오답 후보는 직전 사례와 달라진다.',
('MTG_31045','u0114'):'짧은 동의 Yeah에서 두 LLM이 맞혔다. 의미 내용이 적어 우연 적중 가능성을 배제할 수 없다.',
('MTG_31059','u0082'):'Astra만 맞혔다. 표적은 잘린 So이며 공간 후보의 1–2위 방향 차이가 1° 미만이다.'}
assert set(notes)=={(r['meeting_id'],r['utterance_id']) for r in cases}
lines=['# 공간·음성 공동 실패 13개','', '정답·문맥은 사후 사례 분석용이다. 표적별 원 후보 방향·cosine 전체와 과거 전사 원문은 sv_cases.json에 저장했다. LLM의 화자별 확률은 기록되지 않았다. 음성·공간 margin의 단위는 각각 cosine과 도이다.']
hits=[];prob=[];counts=[]
for r in cases:
    key=r['meeting_id'],r['utterance_id'];p=r['predictions'];q=p['Qwen']==r['truth'];a=p['Astra']==r['truth']
    hits.append(q or a);k=len(r['cosines']);prob.append(1-(1-1/k)**2);counts.append(k)
    lines+=['',f"## {key[0]} · {key[1]}",'',f"정답 {r['truth']} · Qwen {p['Qwen']} · Astra {p['Astra']} · Spatial {p['Spatial']} · Acoustic {p['Acoustic']} · {r['duration']:.2f}초",'',
             '표적 원문 · `'+r['text']+'`','', '직전 원문 · `'+(r['history'][-1] if r['history'] else '∅')+'`','',
             f"표적 DOA {r['doa']:.1f}°, 정답 화자 등록 방향 {r['directions'][r['truth']]:.1f}°, 공간 margin {r['spatial_margin_deg']:.2f}°, 음성 margin {r['acoustic_margin']:.3f}. "+notes[key]]
(dst/'sv_casebook.md').write_text('\n'.join(lines)+'\n')
mass=np.array([1.])
for p in prob:mass=np.convolve(mass,[1-p,p])
group=pd.DataFrame({'meeting_id':[r['meeting_id'] for r in cases]});rate,lo,hi=cluster(group,hits,np.ones(len(hits)))
dump(dict(observed_at_least_one=sum(hits),n=len(hits),meetings=group.meeting_id.nunique(),rate=rate,meeting_ci=[lo,hi],two_independent_uniform_guesses_expected=sum(prob),
          tail_at_least_observed=mass[sum(hits):].sum(),roster=counts,scope='descriptive reference under independent uniform draws across models and targets; neither independence assumption is established'),dst/'two_llm_guessing_null.json')
