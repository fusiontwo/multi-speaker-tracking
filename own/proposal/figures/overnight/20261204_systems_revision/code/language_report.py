from shared import *
import pandas as pd,numpy as np
def md(df):
    cols=df.columns.tolist()
    def cell(v):
        if pd.isna(v):return '—'
        if isinstance(v,(float,np.floating)):return f'{v:.2f}'
        return str(v)
    return '\n'.join(['| '+' | '.join(cols)+' |','|'+'|'.join('---' for _ in cols)+'|',*['| '+' | '.join(map(cell,r))+' |' for r in df.itertuples(index=False,name=None)]])
def run():
    inputs=pd.read_csv(RES/'language_input_audit.csv');coverage=pd.read_csv(RES/'language_candidate_coverage.csv')
    q=pd.read_csv(RES/'language_contrasts.csv');am=pd.read_csv(RES/'ami_language_interventions.csv')
    primary=q[q.stratum.eq('all')].copy()
    sel=[
      ('Qwen 4B Q4 new','enroll','previous10'),('Qwen 4B Q4 new','previous1','previous10'),('Qwen 4B Q4 new','full','previous10'),('Qwen 4B Q4 new','shuffled10','previous10'),('Qwen 4B Q4 new','other_past10','previous10'),('Qwen 4B Q4 new','no_profile','previous10'),
      ('Qwen 4B Q4 new','voice2_scores','voice2_scores_alone'),('Qwen 4B Q4 new','candidates_confidence','candidates_scores_alone'),('Qwen 4B Q4 new','voice2_scores','voice2_text'),('Qwen 4B Q4 new','candidates_confidence','candidates_text'),
      ('Astra original panel','full','base10'),('Qwen original panel','full','base10'),('Astra new matched','shuffled10','matched archive without intervention'),('Astra new matched','with_scores','matched archive without intervention'),('Astra new matched','with_scores','uniform S+V')]
    core=pd.concat([primary[(primary.source==s)&(primary.condition==c)&(primary.baseline==b)] for s,c,b in sel]);assert len(core)==len(sel)
    core['p_holm_family']=np.nan
    for s,g in core.groupby('source'):
        gg=g.dropna(subset='exact_p').sort_values('exact_p');core.loc[gg.index,'p_holm_family']=np.minimum(1,np.maximum.accumulate(gg.exact_p.to_numpy()*np.arange(len(gg),0,-1)))
    core.to_csv(RES/'language_primary_contrasts.csv',index=False)
    keep=['source','condition','baseline','n','errors','recovered','harmed','net_pp','low','high','p_holm_family']
    ar=primary[(primary.source=='Astra new matched')&(primary.condition=='with_scores')&(primary.baseline=='uniform S+V')].iloc[0]
    text=core[(core.source=='Qwen 4B Q4 new')&(core.condition=='candidates_confidence')&(core.baseline=='candidates_scores_alone')].iloc[0]
    ordered=core[(core.source=='Astra new matched')&(core.condition=='shuffled10')].iloc[0]
    cn=core[(core.source=='Astra new matched')&(core.condition=='with_scores')&(core.baseline=='matched archive without intervention')].iloc[0]
    rerun=pd.read_csv(DATA/'astra_repeat_control.csv');repeat=rerun.same_ten_rerun.ne(rerun.original_ten).sum()
    audio=pd.read_csv(RES/'language_vs_matched_audio.csv')
    ami=am[(am.condition=='previous10')&(am.comparison.isin(['voice','shuffled10','enroll']))]
    lines=['# M3 · 언어가 같은 음향 정보를 넘어 무엇을 복구하는가','',
    f'언어 내부의 양성 대조에서 Astra는 직전 10턴 대신 전체 선행 대화를 받으면 같은 공식 34개 표적에서 오류 15→6개(10복구·1훼손)였다. 문맥은 이 언어 모델의 실패를 줄일 수 있다. 기존 S/V 불일치 102개에서 장문 문맥 Astra가 균등 S+V 오류 9개를 고치고 11개를 새로 틀렸다. 재감사에서도 순개선 −0.32%p [−2.18, 1.72]였다. 이번에 같은 후보·기존 장문 프롬프트에 실측 점수를 추가한 별도 {int(ar.n)}개 표적에서는 균등 S+V 대비 {int(ar.recovered)}복구·{int(ar.harmed)}훼손이었다. 같은 Astra의 점수 없는 원응답 대비 {int(cn.recovered)}복구·{int(cn.harmed)}훼손이었다. 이 표적은 공식 평가에서 불일치가 있는 회의당 한 개다. 전체 616개에 이 비율을 적용할 수 없다.','',
    f'로컬 Qwen의 후보·점수만 받은 조건에 같은 등록 예문·표적·10턴 과거를 더하면 S/V 2후보에서 {int(text.recovered)}개를 회복하고 {int(text.harmed)}개를 훼손했다({text.net_pp:+.2f}%p [{text.low:.2f}, {text.high:.2f}]). 이를 같은 후보·같은 점수에서 텍스트 묶음의 한계 기여로 해석했다. Qwen 패널은 실제 S/V 결정이 다른 표적을 우선했으며 34회에서 한 개씩 고정했다. 이 비교로 언어를 기본 호출 경로로 둘 근거는 부족하다.','',
    f'Astra의 동일한 직전 10발화를 회의 안에서 순서만 바꾸면 원 10턴 대비 {int(ordered.recovered)}복구·{int(ordered.harmed)}훼손({ordered.net_pp:+.2f}%p)이었다. 내용·후보는 같다. 동일 10턴 원문을 그대로 재호출해 둔 대조에서도 34개 중 예측 문자열이 {repeat}개 달랐다. 호스팅 모델은 원격 가중치나 결정적 토큰 확률을 노출하지 않는다. 순서를 섞어도 회의 주제와 어휘가 남는다. 별도 로컬 other_past10은 현재 표적보다 앞선 다른 열 문장을 뽑아 원래 직전 열 문장과 겹치지 않게 했다. 이 조건은 충분한 과거가 있는 표적만 채점했다.','',
    '## 사전 입력과 평가 단위','','모든 개입에서 현재 표적과 등록을 동일하게 유지한 대응 대조만 사용한다. 이전 문맥은 원래 끝난 텍스트이며 화자 정답을 붙이지 않았다. no_profile은 후보 명단과 현재 전사만, enroll은 등록 예문과 현재 전사만, previous1/previous10/full은 각각 직전 1개/10개/전체 과거를 더한다. candidates_alone·voice2_ids는 후보 문자만 보고 택하는 대조다. scores_alone은 후보 점수와 후보 문자만 제공한다. candidates_text·voice2_text는 후보·언어 전체를 제공하고, confidence·voice2_scores는 그 위에 수치 점수를 추가한다. 양자 후보는 음성 상위 2개 또는 L에 독립적으로 만든 S/V 순위 합 상위 2개다. Astra 불일치 실험의 후보는 S와 V의 서로 다른 실제 1위 두 명이다. 정답을 후보에 넣는 조작은 없었다. 모든 새 로컬 응답의 프롬프트 해시, 무효 출력, 토큰 수, 후보 포함률을 다시 확인했다.','',
    '로컬 패널의 양자 선택 외에, 따로 고정한 34회 Astra·30B 패널의 원 ctx0, base10, full을 원응답에서 재채점했다. 선택 과정이 다른 두 패널의 SAE를 직접 비교하지 않는다. 아래 표에서 양의 net은 비교 기저선보다 더 많이 고쳤음을 뜻한다. 95% 구간은 회의 재표집이다. 단일 표적/회의 비교의 p값은 양측 exact McNemar에 해당하는 부호검정 후, 아래 표시한 동일 모델·패널 내 대조들에 Holm 보정한 탐색값이다. 무효 결과를 오류에 넣었다. 기존 원 논문의 사전 지정 가족과는 별개다.','',md(core[keep]),'',
    '## 후보에 정답이 있는 비율','',md(coverage),'','후보를 완전히 같게 둔 결정론적 음향 기준선도 비교했다. Voice 후보에서는 제공한 두 후보의 cosine 최대, S/V 후보에서는 개발에서 동결한 두 온도로 후보 내 softmax를 합산했다. 전체 명단에 대한 균등 S/V와 이 표의 두 후보 조건부 합산은 분모가 다를 수 있다.','',md(audio),'',
    '## 실제 대화 역할과 짧은 응답','','AMI 공식 수작업 대화행위 및 adjacency-pair XML을 단어 시간에 연결했다. 표적 길이의 절반 이상을 차지하는 대화행위로 backchannel을 분류했다. 원 발화가 elicitation인 응답만 질문 응답 그룹에 넣었다. 역할별 전문 어휘는 회의 역할 주석과 사전 정의 어휘가 함께 있는 대리지표다. 이 메타데이터와 정답은 표본 구성과 채점에만 썼다. 그룹은 겹칠 수 있다. AMI 15개 회의에서 선택된 원 표적 445개와 모든 주석 조건을 충족한 합집합을 구분한다. ASR 오류와 실제 사용자의 언어적 근거 설명은 이 실험에 포함되지 않았다.','',md(ami[['condition','comparison','stratum','n','meetings','errors','recovered','harmed','net_pp','low','high']]),'',
    '상보적 신호의 원천을 주제 또는 화자 역할이라고 단정하려면 더 많은 독립 회의와 화자, 실제 ASR 전사, 같은 후보만 사용하는 대조에서 순이득을 확인해야 한다. NOTSOFAR의 짧은 맞장구 어휘, 이전 문장의 물음표, 등록에서 해당 후보에만 나오는 낱말을 이용한 별도 탐색 층과 무효 출력도 보존했다.','',
    '## 재현 자료','','[조건별 예측·무효·시간](results/language_input_audit.csv) · [모든 조건·층화 대비](results/language_contrasts.csv) · [AMI 전 조건 대비](results/ami_language_interventions.csv) · [원 AMI Qwen 30B가 실제로 답한 표본](results/ami_language_strata.csv) · [로컬 원응답 SQLite](results/language/responses.sqlite) · [AMI 원응답 SQLite](results/ami_language/responses.sqlite) · [Astra 원응답과 영수증](results/astra_controls) · [대응 프롬프트 검증](source_data/language_prompt_receipts.csv).']
    streams=pd.read_csv(RES/'detected_language_verified.csv')
    lines.extend(['','## 실제 ASR 구간과 실제 전사','',
    '위 문맥 ablation은 정답 경계·전사 조건이다. 별도로 기존 E12의 실제 검출·전사 스트림을 로컬 생성 SQLite 원응답에서 다시 채점했다. 완전히 응답한 실제 ASR 스트림은 MTG_32331 한 회의의 18개 ASR 구간뿐이다. 30B의 미완료 스트림을 성능 평균에서 제외한 수와 원래 요청 수를 기록했다. cpWER은 독립 구현의 최소 편집 거리 행렬 및 화자 순열로 대조했다. 한 회의 결과는 일반화 근거가 약하다.','',md(streams),'','[모든 스트림의 예상·실제 응답 수](results/detected_language_coverage.csv)'])
    (HERE/'LANGUAGE.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':run()
