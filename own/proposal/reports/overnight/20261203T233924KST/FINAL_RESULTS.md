# 밤샘 연구 결과

마감 결과 · 2026-12-04 09:01 KST · 20261203T233924KST

## 1. 전체 진행 상황

등록 15개, 실행 15개, 완료 8개, 이 중 검증 완료 8개, 부분 완료 7개, 차단 0개, 실패 0개. 진행 중인 실험은 별도 행에 표시했다.

| experiment_id | status | expected_samples | processed_samples | failed_samples |
| --- | --- | --- | --- | --- |
| E00 | VERIFIED | 902 | 902 | 0 |
| E01 | VERIFIED | 58428 | 58428 | 0 |
| E02 | PARTIAL | 902 | 902 | 0 |
| E03 | PARTIAL | 9922 | 570 | 0 |
| E04 | PARTIAL | 902 | 902 | 0 |
| E05 | PARTIAL | 3528 | 3528 | 0 |
| E06 | VERIFIED | 902 | 902 | 0 |
| E07 | VERIFIED | 902 | 902 | 0 |
| E08 | PARTIAL | 788 | 788 | 1 |
| E09 | PARTIAL | 902 | 902 | 0 |
| E10 | VERIFIED | 616 | 616 | 0 |
| E11 | VERIFIED | 616 | 616 | 0 |
| E12 | PARTIAL | 188 | 188 | 0 |
| E13 | VERIFIED | 3689 | 3689 | 0 |
| E14 | VERIFIED | 616 | 616 | 0 |

분모는 발화·조건·녹음 등 실험별 단위다. [단위별 검증 내용과 장애](/home/yereum/proj/multi-speaker/own/proposal/runs/20261203T233924KST/experiment_status.csv)

## 2. 가장 중요한 신규 인사이트

1. 세 코퍼스에서 0.75초 이하 발화의 ECAPA 오류율이 나머지보다 높았다. 회의 단위 95% CI를 포함한 차이는 NOTSOFAR 19.99%p [13.24, 26.81], AMI 26.65%p [15.46, 37.57], ICSI 42.97%p [23.94, 61.12]다. 37개 회의의 동일한 긴 발화 175개에서도 0.25초로 자르면 음성 오류가 42.29% [35.68, 49.17]였다. 4초 crop의 오류는 0%였다. 같은 원 파형에서 WeSpeaker ResNet34의 짧은 발화 대 나머지 차이도 22.09%p [13.26, 30.93]였다.

2. S/V 공동 실패는 13개였고 두 LLM 중 하나 이상이 5개를 맞혔다. Qwen만 0개, Astra만 2개, 양쪽 모두 3개였다. S/V의 오류 독립 기대치는 5.34개, 회의 내 오류 수를 고정한 기대치는 7.46개였다. 관찰된 13개에 대한 Holm 보정 p는 0.019다. 언어 예측 쌍을 회의 내 섞었을 때 L 적중 기대치는 6.68개여서, 실제 5개가 우연 수준을 넘었다는 근거는 없다. 같은 단일 채널의 WeSpeaker가 13개 중 6개를 복구했고, 세 모델이 모두 틀린 7개에서 L이 맞힌 것은 1개였다. 별도의 전체 과거 요청에서는 Astra가 13개 중 7개, WeSpeaker까지 틀린 7개 중 3개를 맞혔다. 10턴과 짝지은 정확검정 p=0.50다. 실제 불일치 102개에서 두 후보 Astra는 9개 복구·11개 신규 오류였다. 균등 S/V 대비 -0.32%p [-2.18, 1.72]. 문맥 탐색 34개를 제외한 582개에서도 9개 복구·10개 신규였다.

3. 공식 평가 616개에서 ECAPA 실패 예측 AUROC는 0.938 [0.916, 0.966], Spatial은 0.764 [0.628, 0.894]였다. 신뢰도 가중 S/V는 ECAPA의 오류 31개 중 13개를 복구하고 1개를 새로 틀려 19개가 됐다. 순개선은 1.95%p [0.71, 3.62]다. 균등 S/V는 18개를 틀렸다. 음성 인코더 두 개의 23오류에 Spatial을 더하면 15개였다(10개 복구·2개 신규, +1.30%p [0.28, 2.72], 7개 비교 Holm p=0.383). 실제 DiariZen 34회의 3,324구간에서 같은 음성 margin 게이트는 공간을 807회 요청해 음성 단독 대비 DER을 0.82%p [0.44, 1.21] 줄였다. 균등 S/V 대비 +0.21%p [-0.31, 0.88]였다.

4. 평가 지표에 따라 언어 모호성 효과의 부호가 바뀌었다. Qwen의 모호 그룹 대 전체 DER 차이는 회의 전체의 화자 순열을 고정하면 +0.81%p [−2.76, 4.09], 그룹 안에서 순열을 다시 맞추면 −4.41%p [−8.39, −1.21]였다. 같은 발화에서 모호 그룹 대 나머지의 고정 ID SAE 차이는 +8.44%p [1.16, 14.69]였다. 별도의 공식 평가 34발화에서 Astra는 직전 10턴을 주면 15개, 전체 과거를 주면 6개를 틀렸다. 순개선 26.47%p [8.82, 44.12], 다섯 비교 Holm p=0.059다.

5. 자연 평가 616개에서 분산 4채널에서 7채널로 바꾸면 141개를 복구하고 36개를 새로 틀려 순개선 17.05%p [7.17, 28.14]였다. 0.25초 게이트가 같은 결정을 내린 상태에서 기존 4채널의 과거를 유지하고, 추가 3채널의 과거만 더하면 17개를 복구하고 2개 오류를 만들어 2.44%p [0.28, 5.06] 개선했다. 버퍼가 있어도 106개를 틀려 고정 6채널의 78개보다 많았다. 실물 UMA A2의 고정 좌석 402개 구간은 분산 2·16채널 모두 오류 0개였다.

28개 추가 회의의 329개에서 동결한 균등 S/V는 음성 단독 대비 39개를 복구하고 6개를 새로 틀렸다(10.03%p, 95% CI 3.56~15.40). 동일 화자 명단과 방이 기존 평가에도 등장했다. 방 단위 재표집 CI는 2.76~15.79%p였다. 두 평가 집합 모두 개발 13회와는 방·화자 별칭이 겹치지 않았다.

## 3. 기존 연구 가설 평가

| 가설 | 판정 | 반대 증거·범위 |
| --- | --- | --- |
| 원 제안서 902개 baseline·오류 교집합 재현 | VERIFIED | 통제 평가에서만 검증 |
| 짧은 발화에서 음성 귀속 취약 | VERIFIED | 0.25초 자연 발화는 1개뿐 |
| 이진 언어 모호성이 높은 곳에서 L의 DER 증가 | NOT_SUPPORTED | 부분집합 DER은 Qwen 48.01→43.59%, Astra 27.36→24.27% |
| 자세·좌석 변화가 공간 신원 귀속에 영향을 준다 | PARTIALLY_SUPPORTED | AMI 1회, 실측 RIR 합성은 1개 실험실 |
| 실제 가까운 화자가 공간 실패 유발 | PARTIALLY_SUPPORTED | 실제 인물 위치·이동 측정이 없고 동일 추정기에서 조건을 정의 |
| S/V와 언어가 서로 복구할 수 있다 | VERIFIED | 공동 오류가 회의 보정 기대보다 많고 언어 우연 적중 가능 |
| 언어를 추가하면 실제 S/V가 일관되게 개선 | INCONCLUSIVE | 95% CI −1.41~1.81%p, Qwen은 6개 순손실, 개발 가중치 0 |
| S/V 실패를 입력에서 예측 가능 | PARTIALLY_SUPPORTED | 언어 텍스트 특징 0.430/0.471, 외부 데이터에서는 세 특징 모델만 평가 |
| 가변 가중치가 균등 S/V보다 우수 | NOT_SUPPORTED | 균등 18오류, 가변 19오류, 직접 차이 CI가 0 포함 |
| 추가 채널은 자연 회의에서 일부 오류 회복 | VERIFIED | 분산 6채널은 7채널보다 6개 덜 틀림 |
| 적응적 마이크 정책이 정확도–비용 frontier를 개선 | NOT_SUPPORTED | 고정 분산 6채널이 더 정확하고 빠름, UMA 고정 좌석 ceiling |
| 데이터셋 간 L/S/V 전체 상호보완성이 일반화 | INCONCLUSIVE | ICSI 단일 채널, WOLF의 호환 전사 부재 |
| 독립 인간도 같은 발화를 모호하다고 평가 | INCONCLUSIVE | 평가 응답 미수집 |
| 조건별 화자 재매핑이 모호 그룹 DER에 영향 | VERIFIED | 다른 화자·자료로의 원인 일반화와 별개인 동일 예측의 채점 방식 비교 |
| 음성·공간 결합이 기존에 제외된 녹음에서도 음성 단독을 개선 | PARTIALLY_SUPPORTED | 개발 회의와는 방·별칭이 다르지만 이전 공식 평가 34회와 같은 방·명단 조합이다 |
| Astra가 충분한 과거 문맥을 활용한다 | PARTIALLY_SUPPORTED | 회의당 한 발화·9개 방, 5개 조건 Holm p=0.059. 같은 34개에서 S/V 오류는 이미 0개 |
| 실제 S/V 불일치에서 전체 과거 Astra가 균등 결합보다 정확하다 | NOT_SUPPORTED | 호출별 중앙값 26.6초, 102호출 중 정답 후보 포함 99개. 비용까지 포함한 일반적인 이득도 확인되지 않았다. |
| 같은 추가 호출 예산에서 음성 점수로 유용한 공간 처리를 고를 수 있다 | PARTIALLY_SUPPORTED | SAE 차이의 회의 95% CI 0.00~2.80%p. 균등 결합은 18오류, 선택 정책은 23오류였다. 구간 종료 후 CPU 처리다. |
| ECAPA 점수로 실제 검출 구간에서도 공간 처리가 유익한 시점을 가릴 수 있다 | PARTIALLY_SUPPORTED | 방 9개 단위 세 비교 Holm p=0.094. 균등 S/V와의 차이 및 실제 하드웨어 비용의 우위는 미확정. |

## 4. 교수님 전달용 Figure

**M3** 기존 언어 모델이 공동 실패 13개 중 5개를 맞혔다. 실제 불일치 102개에 Astra를 호출하자 균등 S/V 오류 9개를 고치고 11개를 새로 도입했다(순개선 −0.32%p, 회의 95% CI −2.18~1.72). (a,b)는 정답으로 식별한 오류에서의 잠재 회복이다. (c)는 정답 없이 호출한 별도 정책이다. 문맥 탐색의 34개를 제외한 582개에서도 9복구·10신규였다. 두 LLM의 관련 오류 수가 작아 독립 기여의 일반화는 제한된다. [PDF](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M3_conditional_recovery.pdf) · [SVG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M3_conditional_recovery.svg) · [PNG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M3_conditional_recovery.png)

**M4** 세 코퍼스에서 짧은 발화의 음성 오류가 증가했다. 같은 원본의 0.25초 crop에서는 Spatial이, 0.75초에서는 Acoustic이 더 낮은 오류를 보였다. AMI·ICSI의 녹음 및 경계 정책이 다르다. crop은 4초 이상인 NOTSOFAR 발화에 한정하며 원본 전사는 사용하지 않았다. [PDF](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M4_short_speech_across_corpora.pdf) · [SVG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M4_short_speech_across_corpora.svg) · [PNG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M4_short_speech_across_corpora.png)

**M5** 음성 실패 신호는 AMI·ICSI에서도 남았다. S/V 결합은 새 28회의 329개 발화에서 33개를 순회복했으며, 두 가중 방식의 총 오류 수는 같았다. 실제 검출 구간에서 게이트는 공간을 807회 요청해 음성 단독 대비 DER을 0.82%p [0.44, 1.21] 줄였다. B는 화자당 3개, C는 1개 등록이다. C-new 28회의 명단과 9개 방은 B에도 등장했다. 코퍼스별 분모와 오류 기저율이 다르다. 식별 불가 ASR/오디오 오류는 위험특징을 정의할 수 없어 별도 coverage에 포함했다. 게이트 대 균등 결합 차이는 +0.21%p [-0.31, 0.88]였다. 게이트 대 음성 단독의 방 9개 기준 세 비교 Holm p=0.094. 처리 시간은 이 패널에서 측정하지 않았다. [PDF](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M5_predicting_and_recovering_failures.pdf) · [SVG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M5_predicting_and_recovering_failures.svg) · [PNG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M5_predicting_and_recovering_failures.png)

**M6** 같은 4채널 기록에 추가 3채널의 과거 신호를 제공하면 17개를 복구하고 2개를 새로 틀렸다. 4채널 기록만 보존한 정책은 고정 6채널보다 43개를 더 틀렸다. 고정 좌석 UMA 재생에서는 분산 2~16채널의 오류가 모두 0이었다. 채널 활성화·20 ms 전환은 저장된 녹음에서 소프트웨어로 모사했다. UMA 패널은 단일 원 콘텐츠의 재생이다. 물리적 전력과 USB 전송량은 측정하지 않았다. [PDF](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M6_accuracy_and_channel_cost.pdf) · [SVG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M6_accuracy_and_channel_cost.svg) · [PNG](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/main/M6_accuracy_and_channel_cost.png)

## 5. 연구 방향

음성·공간 점수로 실패를 감지하되, 실제 게이트를 같은 계산 비용의 균등 S/V 및 고정 마스크와 비교한다. 현재 가변 가중과 마이크 fallback이 강한 고정 기준보다 우수하다는 근거는 부족하다. [RESEARCH_DIRECTION.md](/home/yereum/proj/multi-speaker/own/proposal/reports/overnight/20261203T233924KST/RESEARCH_DIRECTION.md)

## 6. 남은 문제

| experiment_id | blocker | next_action |
| --- | --- | --- |
| E02 | 고정 902개에서 5·10개 및 20초 등록은 coverage 0. 전체 과거의 긴 입력은 별도 실제 처리 분모를 사용. | 독립 회의와 다량 등록 공통 표적 확장 |
| E03 | 처리 상한 내 완료한 정확한 조건별 쌍만 보고 | 고정 키의 문맥 및 후보 제한 비교 |
| E04 | PENDING_HUMAN_EVALUATION · 맹검 150개 응답 미수집 | 독립 응답 수집과 사전 채점 |
| E05 | 실제 NOTSOFAR 화자 위치·이동·RT60 정답 부재 | 광학 LOCATA·AMI 자세·실측 RIR 외에 자연 NOTSOFAR 이동 좌표 확보 |
| E08 | WOLF 호환 전사와 ICSI 배열 geometry 부재. 언어 완료분 별도 | 완전 배열·부분 입력 코호트별 비교 |
| E09 | A의 9명 이상 부재. WOLF 12인 동일 그룹은 헤드셋 추정 참조로만 평가 | 다수 화자 독립 회의 확충 |
| E12 | 언어 평가는 완결된 녹음·방법 스트림만 포함 | 공통 분할별 시간 오류와 실제 ASR cpWER 확인 |

인간 평가 응답은 0개다. WOLF 전체 L/S/V, 독립 실측 이동 좌표, 하드웨어 전력·USB 실측, 11명 이상에서 수동 정답을 갖춘 독립 그룹 전이는 미검증이다. 00:24 재부팅 뒤 체크포인트에서 재개했다. 이전 부팅 기록에서 패닉의 원인을 확정할 수 없었다.

실측 배열 AMI 두 회의의 같은 55개에 대한 언어 판정 완료분은 4b-control 55/55, 30b 55/55다. 원본 실행 옵션·순서로 재추론한 Qwen 30B 332/902개에서 보관 예측과 328개가 일치했다. 재시작 경계를 포함한 측정이며 발화 순서는 원자료를 따랐다. 원자료 순번(1부터) 265,293,306,316에서 ID가 달랐다. 신규 오류 1개, 복구 0개로 SAE 차이는 +0.30%p [0.00, 1.22]다. 모든 입력 해시와 토큰 길이는 같았다. 별도 12개 표적에서 직전 prompt 캐시 유무만 바꾸면 2개가 달라졌다. 재시작 뒤 캐시 이력이 차이를 일으켰을 가능성은 있으나 개별 원인은 확정할 수 없다. 별도 고용량 표본의 Qwen 4B는 65/72개가 저장됐다. 긴 전체 과거 요청에서 360초 시간 초과를 확인했다. 1~10개 등록 발화 조건을 별도로 완료하고 전체 과거 조건의 재실행 한도를 1,200초로 설정했다. Astra 등록 1→3개는 공식 공통 34개에서 순개선 +14.71%p [-1.51, 32.35]였다.

## 7. 전체 결과물

| 종류 | 경로 |
| --- | --- |
| 실험 코드와 독립 재현 명령 | [experiments](/home/yereum/proj/multi-speaker/own/proposal/experiments) · [reproduce.py](/home/yereum/proj/multi-speaker/own/proposal/common/utils/reproduce.py) |
| 평가 전용 / 추론 전용 manifest | [20261203T233924KST](/home/yereum/proj/multi-speaker/own/proposal/common/manifests/20261203T233924KST) |
| 902개 원 prediction | [Qwen](/home/yereum/proj/multi-speaker/own/proposal/llm-only/comparison-30b/results/30b/predictions.csv) · [Astra](/home/yereum/proj/multi-speaker/own/proposal/llm-only/frontier/results/predictions.csv) · [Spatial](/home/yereum/proj/multi-speaker/own/proposal/spatial-only/results/predictions.csv) · [Acoustic](/home/yereum/proj/multi-speaker/own/proposal/acoustic-only/results/predictions.csv) · [Qwen4B](/home/yereum/proj/multi-speaker/own/proposal/llm-only/results/predictions.csv) |
| 새 예측·정량 결과 | [experiments](/home/yereum/proj/multi-speaker/own/proposal/experiments) · [문맥 실측](/home/yereum/proj/multi-speaker/own/proposal/experiments/E03_llm_context/results/20261203T233924KST/predictions.csv) · [정책 예측](/home/yereum/proj/multi-speaker/own/proposal/experiments/E11_adaptive_fusion/results/20261203T233924KST/policy_predictions.csv) |
| Figure·그림별 소스 표·코드 | [20261203T233924KST](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST) · [source_data](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/source_data) · [code](/home/yereum/proj/multi-speaker/own/proposal/figures/overnight/20261203T233924KST/code) |
| 분석 보고서 | [20261203T233924KST](/home/yereum/proj/multi-speaker/own/proposal/reports/overnight/20261203T233924KST) |
| 실행 로그·환경·상태 | [logs](/home/yereum/proj/multi-speaker/own/proposal/runs/20261203T233924KST/logs) · [environment](/home/yereum/proj/multi-speaker/own/proposal/runs/20261203T233924KST/environment) · [master_summary.json](/home/yereum/proj/multi-speaker/own/proposal/runs/20261203T233924KST/master_summary.json) |
| 검증·재현 | [verification.json](/home/yereum/proj/multi-speaker/own/proposal/runs/20261203T233924KST/verification.json) · [reproduce.sh](/home/yereum/proj/multi-speaker/own/proposal/runs/20261203T233924KST/reproduce.sh) · [재부팅 복구](/home/yereum/proj/multi-speaker/own/proposal/runs/20261203T233924KST/resume.sh) |

마감 후 원본 파일 2,031개와 모델 캐시 목록 45개의 SHA-256이 모두 일치했다. [입력 무결성 검증 기록](/home/yereum/proj/multi-speaker/own/proposal/runs/20261203T233924KST/environment/final_input_verification.json)
