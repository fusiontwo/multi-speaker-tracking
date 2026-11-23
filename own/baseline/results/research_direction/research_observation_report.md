# 연구 관찰 보고서 | 회의에서 놓친 화자에게 유효한 ID를 붙일 수 있는가

**NOTSOFAR에서 가장 뚜렷한 미해결 사례는 다른 화자가 이미 말하는 동안 활동을 놓친 화자다.** 감사된 MC 분기의 추정 등록 NSD에서 해당 ID가 거의 잡히지 않은 발화는 무중첩 29/574개(5.1%), 75% 이상 중첩 1,060/2,173개(48.8%)였다. 그러나 화자를 한 명 추가하는 신호를 만들자 18회의에서 맞는 추가 38개와 틀린 추가 106개가 함께 나왔다. 음원이 있는지, 누구의 음원인지, 그 ID를 실제 출력에 넣을 수 있는지는 별도로 검증해야 한다. [발화 원자료](../baseline_reanalysis/paired_activity_turns.csv.gz) · [블록별 결정과 정답](scored_blocks.csv.gz)

## 표본과 비교 가능성

최종 독립 감사가 끝난 커밋 `900789627`에서 기준을 고정했다. 등록된 여섯 가중치와 설정의 SHA-256을 실파일에서 재확인했다. 새 음성 실험은 동일한 7마이크 plaza 0에서 수행했다. 공식 dev 4회의를 임계치에만 쓰고 기존 A~E에 노출된 공식 test 18회의·7개 방의 6,738개 완전한 1초 블록을 평가했다. 기존 발화 통계는 같은 회의의 4,029개 발화다. 기준 활동은 전체 회의를 이용해 등록한 NSD의 출력이다. 평가용 Hungarian 매핑만 참조 화자 ID를 읽는다. [동결 기록](provenance.json) · [감사 판정](../metrics/final_implementation_audit/qualification.csv) · [실험 프로토콜](protocol.md)

| 자료 | 사용할 수 있는 근거 | 추론 한계 |
|---|---|---|
| NOTSOFAR | 회의 ID·시간 정답, 실제 다채널 원음, 동일 장치 내 발화·활동·ID 변화, 네 회의의 추정 RTTM 전사 | 정렬된 무향 clean stem과 실제 화자 DOA·이동 궤적 없음. 회의가 달라도 방과 참가자가 반복됨 |
| LibriCSS | 공식 발화 경계와 전사, 54개 test 녹음/9개 parent의 WER, 같은 입력의 방법 간 비교 | 재생 회의이며 제공 경계가 실사용 탐지 문제를 제거함. 일부 원 발화가 dev와 겹침 |
| MCoRec | test 67개 세션의 참가 명단으로 roster 크기 검산 | 명단만으로 무발화 참가자와 놓친 발화를 시간별로 구분할 수 없음 |
| WOLF | 14게임의 중앙 배열 532창·14,896개 마이크 쌍에서 물리 신호 계산 | 해당 창에 동기화된 대상 ID·DOA 정답이 없어 발견률이나 이동 후 재식별률 분모에서 제외 |

기존 인벤토리는 네 코퍼스 459개 세션, 시간 주석이 있는 378개 녹음·90,922개 발화를 담는다. 이 모두가 여섯 방법의 공통 test인 것은 아니다. 새 실험의 표본 단위와 이전 연구의 평가 범위를 구분했다. [인벤토리](../baseline_reanalysis/dataset_inventory.json) · [이전 A~E와 실험별 분모](../baseline_reanalysis/research_observation_report.md)

## 여섯 방법이 실제로 보여준 것

| 방법 | 사용할 관측 | 관측이 성립하는 조건 |
|---|---|---|
| PATSE | 알려준 방향만 바꿨을 때 합성 2인 +5.75 dB, 3인 +6.88 dB SI-SDRi. 단일 화자 −1.34 dB. 15° 간격 평균 −0.11 dB, 120° +4.88 dB | 로컬 TIGER 초기화 모델과 제공 목표 방향. 같은 각도라도 방·반사 조건이 변함. 미발견 화자의 방향을 추정하는 능력은 미평가 |
| MCA-DCF-DS | 비적응 4-stream MC로 추정한 동일 RTTM 네 회의에서 tcpWER 37.79→29.21%, 5,194단어. 단일 speaker 구간 484개 중 15개에서 다른 stream 에너지가 타깃 이상 | 추정 SC 등록과 full-meeting NSD. 저자의 독립 RTM·teacher/student 적응·최종 fusion은 이 가중치에 없음 |
| Beyond DER | 저자 사전학습 없이 로컬 TA가 129/129 회의에서 count 6을 냄. 제7 existence 확률과 실제 count 불일치가 감사에서 확인됨 | 성능 BLOCKED. 원 방법이나 현대 diarizer의 일반적인 취약성을 입증하는 분모로 쓰지 않음 |
| PhaseCoder | 공개 encoder/heads의 parity, 새 단일음원 방위 ±10° 32/32. 실측 LOCATA task 1에서 195/208. 기존 oracle-enrollment ID probe 정확도는 무중첩 80.71%, >50% 중첩 39.59% | LOCATA signed 좌표·gain 선택 전 평가 노출. 256차원 임베딩의 closed-set ID와 물리 위치·미등록자 발견은 서로 다른 결과 |
| ArrayDPS | clean source image가 있는 3장면 6타깃 평균 SI-SDR −0.13→7.42 dB. 실제 LibriCSS 공통 crop cpWER raw 61.12%, ArrayDPS 135.21% | 공식 EMA·400-step, 알려진 source count. 실제 clean source가 없어 분리 artifact와 ASR 민감도의 독립 기여는 식별 불가 |
| SpatialNet | local Small 10k, 에너지 출력 선택에서 LibriCSS 25,550→21,613 edits/96,585단어, WER 26.45→22.38%. 중첩 ≥75%에서 77.9→71.3% | 공식 발화 경계, 비오라클 stream 선택. GT 전사 선택 20.50%는 진단 상한. 전체 회의 화자 발견을 수행하지 않음 |

[원자료와 출력·실험 단위별 독립 감사](../../docs/final_audit/report.md) · [동일 crop 채점](../baseline_reanalysis/matched_summary.csv) · [목표 방향 원자료](../baseline_reanalysis/bearing_sweep.csv) · [feature probe](../baseline_reanalysis/feature_overlap.csv)

## 관찰 1. 놓친 발화 상당수에서 다른 출력이 이미 같은 시간을 덮는다

NSD의 회의 전체 매핑 ID가 발화의 5% 미만을 덮는 경우가 1,289/4,029개였다. **1,268개**에서 다른 단일 슬롯이 같은 발화 시간의 절반 이상을 덮었다. 13개는 기존 ID의 시간 자체가 부족했고 8개는 회의 매핑과 충분한 시간 지원이 모두 없었다. 다른 슬롯이 시간만 겹쳐도 타깃 음성이 실제 남아 있다고 할 수 없다. 전체 화자를 전혀 잡지 못한 경우는 11/84명, 추정 등록 인원 부족은 5/18회의였다. 30초 이상 쉰 뒤의 발화 54/126개(42.9%), 짧게 쉰 뒤의 발화 1,200/3,819개(31.4%), 첫 발화 35/84개가 severe miss였다. 시간이 짧은 첫 발화와 중첩은 서로 연관될 수 있다. [회의별 시간 원자료](../baseline_reanalysis/mca_activity_recordings.csv) · [발화 단위 분해](../baseline_reanalysis/paired_activity_turns.csv.gz) · [그림 1](figures/01_discovery.pdf)

## 관찰 2. 화자 수가 모자라는 시각을 찾아도 누락 ID를 출력하지 못한다

| 실패 유형 | 발생 빈도와 판별 기준 | 가능한 원인·적용 가능한 기존 방법·실측 개선 여지 |
|---|---|---|
| A. Speech discovery | NSD 출력을 고정하면 880/6,738개 중점에서 실제 동시 화자 수가 더 많음. 출력 공백 150개, 1명 활성 569개, 2명 이상 활성 161개 | 단독 VAD는 이미 활동이 있는 시각의 두 번째 발화를 설명하기 어렵다. 겹침에 강한 segmentation·TS-VAD·분리 후 VAD가 대조군. VAD+SCM 후보 170개 중 69개만 실제 부족, recall 7.84%, precision 40.59% |
| B. Speaker identity | 연속시간 miss/false alarm/confusion 987.6/814.2/923.8 speaker-s, 참조 8,484.1 speaker-s. 같은 실제 화자의 연속하지 않은 단독 관측 쌍 1,350개 중 116개에서 추정 슬롯 변경 | 등록 누락, 음성 혼합 또는 슬롯 병합 가능. 116은 중점 단독 관측 규칙의 switch 지표다. 장기 메모리·speaker verification으로 재배정할 수 있지만 아래 단독 복귀에서 KEEP가 우세 |
| C. Spatial/acoustic separation | 제공 target에서 PATSE 각도별 SI-SDRi 변화, 실제 SpatialNet 고중첩 WER 71.3%, ArrayDPS 실제 crop WER 악화 | 입사각·잔향·출력 수·ASR이 모두 후보. 선행 MVDR/분리로 추정 경계 내 lexical 성공을 개선한 사례 있음. real SNR·clean stem·이동 정답 부재로 원인별 기여율 미확정 |
| D. Recovery/action | A의 후보에서 보류 26, 실제 방출 144. 정답 ID 추가 38, 거짓 ID 추가 106, 이 중 원래 완전히 맞은 블록에 76개. 순 −68 ID-blocks | 오검출과 잘못된 target 연결을 각각 줄여야 한다. 참조가 알려준 실제 부족 후보 69개로만 제한해도 올바른 추가 35, 거짓 추가 26, 보류 8. 완벽한 부족 판정만으로 ID 문제는 남는다 |

과거 활성 화자의 공간 성분 밖에 남은 전력으로 gate를 바꾼 대조에서는 실제 부족 검출 171개·올바른 ID 추가 99개·거짓 추가 244개였다. 최초 검출률과 최종 순이득은 반대 방향으로 움직였다. 두 점수를 모두 계산할 수 있는 단독출력 후보에서 상위 138개로 검사량을 맞추면 실제 부족 적중은 양쪽 48개였다. [동일 검사량](matched_alerts.csv) [그림 4](figures/04_residual.pdf)

69개는 참조 화자 수를 이용한 **사후 분석**이다. 후보 중 부족하지 않은 나머지 101개에도 누락된 ID를 맞게 더한 경우가 3개 있었다. 이미 다른 ID가 잘못 들어가 있으면 수량과 신원 오류가 다르게 움직인다. 따라서 유형별 숫자는 합산하지 않는다. 코퍼스 전체의 연속 DER 구성요소와 신규 1초 grid 지표도 분리했다. [후보 × 결과 표](detection_actions.csv) · [ID 전환 정의와 출처](provenance.json) · [새 ID별 결과](birth_events.csv)

## 관찰 3. 장소 단서는 일부 화자에 유효해도 ID 교체를 정당화하지 않는다

같은 과거 등록 갤러리, 동일 2,244개 단독 블록에서 정답 ID는 음성 x-vector 1,892, 공간 IPD 1,998, 동일 가중 fusion 1,957, 기존 NSD ID 유지 2,057개였다. 장기 복귀 35개 블록에서도 각각 26, 27, 28, 32개였다. Fusion이 acoustic 단독을 이기는 것과 실제 baseline을 개선하는 것은 다른 문턱이다. 회의 내 자리가 고정돼 있었다면 같은 어레이의 공간 특징이 사람 대신 위치를 구분했을 수 있다. 30초 이상의 침묵은 좌석 이동의 대리 정답이 아니다. [그림 2](figures/02_identity.pdf) · [turn당 한 번만 센 감도 분석](return_events.csv)

## 관찰 4. 가능한 처리의 이득은 처리 단위와 예산에 따라 바뀐다

네 회의 추정 RTTM의 동일 시간·ID에서 MC 분리는 정확한 전사로 79개를 복구하고 13개를 훼손했다. 별도 NOTSOFAR crop에서 55개 초기 오인식 중 최선 고정 MC가 10개, 발화별 oracle union이 12개를 복구했고 43개는 전부 실패했다. LibriCSS는 33개 중 15 대 16이었다. 전사 이득은 실제 화자의 새 track 생성과 무관할 수 있다. 같은 18개 NOTSOFAR crop, 같은 150초 cap에서 처리 종류까지 바꾸는 oracle의 순복구 8은 단일 종류+oracle admission의 4보다 크지만, 실행 입력만 보는 규칙은 순 4였다. 1,000초 cap에서는 oracle 차이가 1개였다. [실제 RTTM 전이](../baseline_reanalysis/mca_rttm_transitions.csv) · [발화별 상한](../baseline_reanalysis/complementarity.csv) · [그림 3](figures/03_budget.pdf)

기존 Observation A~E의 연결은 A의 시간·ID 분해, B의 각도·채널·중첩, C의 방법별 상보성과 실제 수정 가능성, D의 예산과 고정 정책, E의 기존 정답 훼손이다. 이번 결과는 이 기록을 재사용하며, SCOPE는 자체 6회의의 과거 대조로만 인용한다. 미노출 test, source별 물리 calibration, 기기 전력 및 실제 단말 마감시간은 여전히 연구 방향을 결정할 때의 불확실성이다. [원 Observation 및 대안 설명](../baseline_reanalysis/research_observation_report.md) · [별도 SCOPE 범위](../observations/scope_feasibility.md)
