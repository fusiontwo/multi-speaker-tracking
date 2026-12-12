# NOTSOFAR-1 단일 모달리티 화자 식별 실험 · 최초 Qwen3-4B 결과

짧은 발화에서 두 음성 기반 모델의 순위가 뒤집혔다. 전체 902개 발화에서 Acoustic-only(V)의 SAE는 4.99%, Spatial-only(S)는 11.86%였다. 0.75초 이하에서는 V가 21.34%, S가 13.41%였다. 반대로 등록 방향이 가까운 화자들의 발화에서 S의 SAE는 33.64%까지 올랐다. 이 공간 효과는 회의 내부 비교에서 크게 줄어들었다. Language-only(L)의 전체 SAE는 69.84%, 텍스트 등록 예시에 따라 화자 후보가 달라지는 대리 조건에서는 75.32%였다. 사람 판정에 따른 H1은 미측정이다.

![동일한 평가 발화에서 측정한 화자 귀속 오류율과 회의 bootstrap 95% CI](../llm-only/comparison-30b/results/original-4b/figures/motivation.png)

**제안서용 캡션** — *Speaker Attribution Error on 902 non-overlapping NOTSOFAR-1 utterances from 47 meetings. Bars show utterance-weighted error rates and whiskers show 95% meeting-bootstrap intervals. Spatial ambiguity is defined by an enrollment azimuth separation of at most 15°. Short utterances last at most 0.75 s. Linguistic Ambiguity is an exploratory text-only measure. The two sentence encoders must agree on at least two candidate speakers whose enrollment similarity can rank first across leave-one-example-out combinations.* [벡터 PDF](../llm-only/comparison-30b/results/original-4b/figures/motivation.pdf) · [SVG](../llm-only/comparison-30b/results/original-4b/figures/motivation.svg)

## 측정 결과

수치는 SAE %와 회의 단위 percentile 95% CI다. 괄호 안 구간은 같은 회의들을 세 모델에 함께 복원추출해 계산했다.

| 분석 조건 | 발화 | 회의 | Language-only | Spatial-only | Acoustic-only |
|---|---:|---:|---:|---:|---:|
| All | 902 | 47 | 69.84 [64.91, 74.71] | 11.86 [5.78, 19.50] | 4.99 [3.21, 7.22] |
| Linguistic Ambiguity | 547 | 46 | 75.32 [69.75, 79.80] | 10.97 [5.03, 18.67] | 6.58 [3.96, 9.90] |
| Spatial Ambiguity | 107 | 8 | 70.09 [58.33, 85.71] | 33.64 [14.66, 48.00] | 6.54 [1.83, 14.04] |
| Short Utterances | 164 | 39 | 65.85 [58.13, 73.79] | 13.41 [7.65, 20.47] | 21.34 [14.48, 28.30] |

세 모델 모두 902개 출력을 남겼고 전부 유효한 등록 ID였다. L/S/V 오류 수는 전체에서 630/107/45, 언어 대리 조건에서 412/60/36, 공간 모호 조건에서 75/36/7, 짧은 발화에서 108/22/35였다. 공간 조건에 해당하는 발화가 없는 복원표본이 10,000개 중 1개여서 이 조건의 유효 bootstrap 반복 수는 9,999회다. [수치·분모·CI 원본](../evaluation/results/metrics.csv)

## 가설과 교란 요인

**H1 · 언어적 모호성.** 원래 정의에 따른 독립 사람 판정은 0건이다. 사후 대리 지표에서는 Qwen에 전달한 것과 같은 등록 전사·이전 대화·현재 전사로 화자별 유사도를 계산했다. 각 화자의 등록 예시 3개 중 남기는 2개에 따라 1위가 될 수 있는 화자를 구했다. MiniLM과 MPNet에서 공통으로 1위가 가능한 사람이 두 명 이상이면 그림의 언어 대리 조건에 포함했다. L/S/V의 예측 및 평가 화자 ID는 플래그를 동결한 뒤에 결합했다. [판정법과 한계](../evaluation/linguistic_proxy/README.md) · [발화별 근거](../evaluation/linguistic_proxy/membership.csv)

547개 발화가 양성이었고 195개는 전사 태그를 제외하고도 영어 단어 10개 이상이었다. 0.75초 이하는 100개, 공간 모호 조건과의 교집합은 47개였다. 세 모델의 All 대비 변화는 L **+5.48%p** [2.59, 8.35], S −0.89%p [−3.71, 1.70], V +1.59%p [0.44, 3.09]였다. L의 증가량은 S보다 6.37%p [2.63, 10.34], V보다 3.88%p [0.81, 6.76] 컸다. 같은 회의·길이 구간·공간 모호성 여부에서 조건과 여집합을 비교할 수 있는 36개 회의, 726개 발화에서는 L의 차이가 +10.51%p [2.10, 18.37]였다. 이 비교는 배정의 불안정성과 L 오류의 연관성을 보여준다. [대응 비교](../evaluation/results/contrasts.csv) · [층화 비교](../evaluation/results/within_meeting.csv)

두 인코더가 각각 두 명 이상을 후보로 잡았는지의 단순 일치율은 77.1%였다. 양성 판정 빈도가 높아 우연 일치를 보정한 Cohen의 κ는 0.24(회의 bootstrap 95% CI 0.09–0.36)였다. 후보 ID 집합의 평균 Jaccard는 0.61이었다. 등록 예시 전체를 쓴 각 인코더의 1위 화자 정답률은 28.8%와 26.7%였고, 같은 회의 안에서 정답을 무작위로 섞을 때 기대 정답률은 25.5%와 22.9%였다. 텍스트 유사도에는 주제·등록 예시 편차도 반영되므로 이 판정을 사람의 모호성 판단이나 H1의 확증으로 해석하기 어렵다. 두 인코더 모두 41개 발화에서 가장 오래된 문맥 토큰 일부를 줄였다. [일치도·길이 진단](../evaluation/results/proxy_diagnostics.json)

**H2 · 공간적 모호성.** All 대비 SAE 변화는 L +0.25, S **+21.78** [5.03, 36.50], V +1.55%p였다. 변화량의 차이는 S−V +20.23%p [3.17, 34.44], S−L +21.53%p [−4.20, 42.22]였다. S에서 정답 화자와 가장 가까운 오답 후보를 구분하는 각도 여유분의 중앙값은 이 조건에서 0.33°, 나머지 발화에서 45.33°였다. 정답 등록 방향과 발화 DOA 사이의 거리 중앙값은 각각 2.00°, 2.67°였다. 즉, 이 표본에서는 DOA가 조금만 달라져도 가까운 두 후보의 순서가 바뀔 수 있었다. [모델 간 변화량 차이](../evaluation/results/contrasts.csv) · [후보 점수 진단](../evaluation/results/condition_diagnostics.csv)

공간 조건이 8개 회의에 집중되어 있어 회의 구성의 영향을 별도로 점검했다. 동일 회의·동일 길이 구간 안에서 조건과 여집합을 모두 관찰한 7개 회의, 15개 층, 153개 발화를 비교했다. 가중 평균 SAE 차이는 L −0.46, S **+2.75** [−25.79, +23.33], V +1.29%p였다. 이 구간은 제한된 공통 표본에서 고정된 층을 회의 단위로 재표집한 결과다. 원자료의 증가와 가까운 방향에서 후보가 뒤바뀌는 사례는 H2와 일치한다. 회의와 길이를 통제한 추정은 불확실해 실제 좌석 근접의 독립적 효과로 해석하기 어렵다. [층화 비교](../evaluation/results/within_meeting.csv)

**H3 · 짧은 발화.** All 대비 SAE 변화는 L −3.99, S +1.55, V **+16.35%p** [11.00, 21.54]였다. V의 증가량은 L보다 20.34%p [12.86, 27.33], S보다 14.80%p [7.32, 22.53] 컸다. 0.75초 이하 발화에서 정답 화자와의 cosine 중앙값은 0.252, 더 긴 발화에서는 0.517이었다. 정답 점수에서 가장 높은 오답 점수를 뺀 값의 중앙값도 각각 0.119, 0.369였다. 등록 음성과 화자를 대조할 특징이 적다는 해석과 부합한다. [변화량 그래프](../llm-only/comparison-30b/results/original-4b/figures/error_increase.pdf) · [발화별 점수 차이](../evaluation/results/attribution_margins.csv)

같은 회의·같은 공간 모호성 여부 안에서 짧은 발화와 긴 발화를 비교한 39개 회의, 41개 층, 830개 발화에서도 차이는 L −0.39, S −0.94, V **+14.60%p** [8.35, 22.08]였다. 두 취약 조건에 동시에 속한 발화는 16개다. 이 분석은 화자 수, 방, 장치 및 회의 수준의 음향 조건을 층 안에서 고정한다. 짧은 맞장구의 발성 방식, 화자별 발화 빈도, 발화 순간의 소음은 함께 달라질 수 있다. [조건 교집합과 길이·화자 수](../evaluation/results/subset_overlap.csv)

## 오류 중복과 실제 사례

전체 902개 중 모든 모델이 맞힌 발화는 242개, 모두 틀린 발화는 8개(0.89%)였다. 단독 오류는 L 521개, S 17개, V 8개였다. 쌍별 Jaccard는 오류 집합의 교집합 크기를 합집합 크기로 나눈 값이다. L/S 13.04%(85/652), L/V 4.98%(32/643), S/V 9.35%(13/139)였다. 오류 집합 크기가 크게 달라 중복률은 교집합·합집합의 실제 수와 함께 해석해야 한다. [중복 그림](../llm-only/comparison-30b/results/original-4b/figures/error_overlap.pdf) · [8가지 정오 조합](../evaluation/results/error_patterns.csv)

| 모델·발화 | 실제 발화 또는 길이 | 정답 → 예측 | 관찰한 실패 |
|---|---|---|---|
| L · MTG_30870/u0072 | “Um yeah so that's my opinions on food.”로 시작, 3.57초 | D → E | 고정된 문맥과 등록 전사를 본 모델의 원응답은 유효한 ID인 E였다. S와 V는 D였다. 이 사례의 언어적 모호성은 미판정이다. |
| S · MTG_32089/u0029 | “Um”, 0.62초 | D → C | C와 D의 등록 평균은 각각 84.67°, 83.00°였다. 발화 추정값 84°에서 거리는 C 0.67°, D 1.00°여서 C가 선택됐다. L과 V는 D였다. |
| V · MTG_32005/u0159 | “OK.”, 0.53초 | D → A | ECAPA cosine은 A 0.423, D 0.388이었다. 짧은 발화의 임베딩이 A의 등록 중심에 더 가까웠다. L과 S는 D였다. |

첫 사례에서 실제 출력과 정답의 불일치는 직접 확인할 수 있다. 독립 판정이나 모델 내부 설명이 없어 L이 E를 선택한 구체적 이유는 확인할 수 없다. 공간·음성 사례는 후보별 측정값으로 분류 결정을 재현할 수 있다. 사례는 동결된 조건 안에서 해당 모델만 틀린 첫 발화를 선택했다. [원문·원응답·후보별 점수](../evaluation/results/cases.json)

## 표본, 적용 범위와 재현

237개 고유 회의(공개 train 72, dev 36, eval-full 129)를 조사했다. 188개는 전 화자가 세 번씩 비중첩 등록을 완료할 수 없었고, 2개는 마지막 등록 이후 평가 가능한 발화가 없었다. 나머지 47개 회의의 902개 발화를 모두 평가했다. 최소 목표보다 98개 적다. 분석에 들어간 dev 4개 회의/147발화, eval-full 34개/616발화, train 9개/139발화에서 재학습·튜닝은 수행하지 않았다. eval-full만의 SAE는 L 67.53%, S 13.64%, V 5.03%였다. 조건을 충족하기 쉬운 회의와 등록 완료 후 대화 구간이 더 많이 반영된 결과다. [전체 회의 선별 기록](../manifests/cohort_flow.csv) · [분할별 수치](../evaluation/results/by_split.csv)

회의별 후보는 3–7명이고 등록된 회의·화자 조합은 201개다. 이 중 138개 조합에 cutoff 이후 평가 발화가 있다. 나머지 후보도 분류 시 유지했다. 관측된 138개 조합에서 화자별 평가 DOA와 등록 대표 방향 간 거리의 중앙값을 먼저 구한 뒤 화자·회의 조합에 걸쳐 중앙값을 구하면 2.42°다. 각 조합의 평가 DOA 원형평균, 원형 집중도, 등록 대비 편차 90백분위수를 별도 제공한다. [등록 방향과 화자별 분포](../evaluation/results/doa_variation.csv)

모든 회의에서 동일한 7채널 장치 유형 mc_plaza_0를 사용했다. 배열 좌표와 채널 번호를 공식 정의와 대조했으며 47개 회의 중 36개는 실제 등록 음성의 지연 적합도 점검에서도 명목 순서가 대조 순열보다 우수했다. 실측 좌석 좌표는 없으며 나머지 11개 회의도 포함했다. 위치 변화, 반사음, 유사 방위각을 완전히 구분할 수 없다. 회의 bootstrap은 회의 내 의존성을 반영하지만 반복 참여 화자·방 간 상관까지 모형화하지 않는다. Oracle 분절과 전사를 사용했으므로 실제 ASR·분절 오류나 동시 발화 상황으로 직접 일반화하기 어렵다. [배열 검증](array_validation.md)

세 모델의 평가 키·경계·정답 매핑, 원시 출력 수, 독립 채점 결과를 대조했다. L은 902개 프롬프트 전부를 허용된 텍스트 입력에서 다시 구성해 실제 프롬프트 해시와 응답 토큰을 확인했다. [재현 가이드](../README.md) · [검증 결과](verification.json) · [단위 테스트와 실행 기록](verification.md)
