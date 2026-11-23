# 다중화자 시스템은 어느 화자를 놓치며, 그중 무엇을 복구할 수 있는가?

2026-11-23 · Research Observation Report · 탐색적 실회의 분석과 사전 고정 합성 대조

**하나의 ‘누락’에는 서로 다른 일이 일어난다.** 화자의 소리가 이미 정확히 전사됐어도 그 화자에게 연결된 활동이 없을 수 있다. 반대로 같은 회의 ID와 시간 구간을 유지한 채 파형만 바꾸어 전사를 복구할 수도 있다. 이 보고서는 해당 두 경우를 같은 발화 ID로 대조하고, 복구에 필요한 정보와 기존 정답 훼손을 함께 센다.

## 1. Baseline Reproduction Status

원문 수식, 실제 forward, checkpoint 계보, 수치·미분 시험을 검토했다. SpatialNet은 공식 블록과 로컬 10k 가중치, MCA는 전이 학습한 MC 분기, PATSE는 공식 TIGER와 로컬 조건부 추출기다. PhaseCoder와 ArrayDPS는 공식 배포 가중치를 사용했다. Beyond DER의 로컬 TA는 심각한 counting/ID 오류가 있다. 모델별 평가 축과 원 태스크를 복원할 수 없는 이유는 독립 평가서에 있다. [6개 축의 판정](evaluation_report.md) · [90행 수식–코드 표](equation_code.csv)

## 2. Dataset Characteristics

네 코퍼스의 실제 디렉터리에서 459개 세션을 복원했다. 시간 정답이 있는 378개 녹음의 90,922개 발화, 2,101개 회의 내 화자와 시간별 동시성을 채점했다. MCoRec test 67개는 타깃 참가자 명단으로만 counting을 확인했고, WOLF 14게임에서는 좌표가 없는 중앙 배열의 532개 시간창·14,896개 마이크 쌍 관측을 계산했다. LibriCSS test의 54녹음은 독립 parent 9개다. NOTSOFAR는 서로 다른 기기가 같은 대화를 녹음하므로 기기 수를 표본 수로 세지 않았다. 실회의 test는 기존 연구가 분석한 자료다. [분할·장치](dataset_inventory.json) · [UEM 시간·중첩](dataset_overlap.csv) · [스코어 연결](reproduction.md)

## 3. Failure Characterization — Experiment A

| 관찰 항목 | 내용 |
|---|---|
| Research Question | Q1·Q2. 잠깐 말하거나 오랜 뒤 돌아오는 화자의 활동과 단어는 얼마나 포착되는가? |
| Experimental Setup | 전체회의 ID 매핑 후 해당 참조 발화 시간의 <5%가 검출되면 severe miss. 0초 검출은 별도 speaker-level miss. NOTSOFAR 129회의는 dev에서 선택한 activity 0.25. 동일 입력을 받은 MC의 NSD도 별도 비교. |
| Quantitative Evidence | 로컬 TA의 29,777개 turn 중 11,563개 miss, 600개 화자 중 58개는 검출 시간이 0이었다. 총 발화시간 10–30초인 화자의 202개 발화 중 185개(91.58%, 회의 bootstrap 82.79–98.87%)가 누락됐다. 120초 초과는 1,907/14,188(13.44%, 10.77–16.06%). 1초 이하 발화 47.79%, 5–10초 29.90%. 첫 발화 55.00%, 30초 이상 뒤 복귀 67.88%, 짧은 간격 복귀 37.70%. |
| Supporting Figure / Table | [누적 발화시간과 누락](figures/01_duration.pdf) · [counting](figures/02_count.pdf) · [실제 타임라인](figures/12_timeline.pdf) · [조건·분모·CI](failure_strata.csv) · [두 front end의 동일 발화 비교](paired_activity_summary.csv) |
| Interpretation | 129회의 모두 6명으로 예측했지만 실제 6명은 14회의다. 같은 출력을 15초 창마다 정답에 재매핑하면 12회의·291창의 혼동률이 36.35→16.16%가 된다. count 결함과 장기 ID 결함은 동시에 존재한다. |
| Alternative Explanation | 낮은 활동량은 짧은 발화·늦은 등장·약한 신호와 상관될 수 있다. 참조 전체 세션의 일대일 최적 배정 자체가 오래 말한 화자를 우선할 수 있다. |
| Implication for System Design | 화자별 0회 검출, 일부 발화 미검출, ID 교체, 활동 시간 부족을 각각 직접 평가해야 한다. |
| Limitations | 로컬 TA는 원저자 사전학습 초기값이 없고 전체 DER가 67.83%다(Miss 16.79, FA 16.16, Confusion 34.88%p). 이 크기를 보편적인 최신 모델의 누락률로 사용할 수 없다. |

실제 두 diarization 경로를 동일 회의 전체에서 비교하면 해석이 달라진다. NOTSOFAR 18회의의 4,029개 발화에서 TA와 추정 SC→NSD가 함께 놓친 발화는 615개(15.26%, CI 9.71–21.43%), TA만 1,026개, NSD만 674개였다. 긴 간격 뒤 복귀한 126개 중 두 모델의 공통 miss는 33.33%, 짧은 간격의 3,819개에서는 14.43%였다. LibriCSS 18녹음의 1,599개에서는 공통 109개, TA만 1,238개, NSD만 4개였다. 이 경우 누락률 대부분을 두 모델 전체로 일반화하면 오류가 된다. [동일 발화별 기록](paired_activity_turns.csv.gz) · [모델별 조건부 분포](paired_activity_summary.csv)

겹침은 지표마다 다른 관계를 보였다. NOTSOFAR 로컬 TA에서는 무중첩 발화 miss 49.45%, 75% 초과 중첩은 36.37%였다. LibriCSS 원 ASR WER는 무중첩 11.69%에서 75% 초과 중첩 77.86%로, SpatialNet 에너지 선택 후에는 9.49%에서 71.29%로 증가했다. 전자는 전역 ID의 시간 누락, 후자는 단어 오류다. 회의 정답이 없는 SNR·RT60·화자 이동의 독립 효과는 식별할 수 없다. [겹침별 단어 오류](figures/03_overlap.pdf) · [화자별 recall](speakers.csv)

## 4. Spatial Feature Effectiveness — Experiment B

| 관찰 항목 | 내용 |
|---|---|
| Research Question | Q2·Q4. 공간 특징은 어떤 신호 조건에서 유효하며 작은 각도 차이에서 무엇이 달라지는가? |
| Experimental Setup | NOTSOFAR 같은 12,778개 query·같은 GT solo enrollment·같은 cosine classifier에 다섯 특징을 적용했다. 따로 실회의 1초 창 383개의 두 절반에서 같은 기기 21쌍의 위상·레벨·지연·coherence를 비교했다. PATSE는 새 방 6개에서 타깃 방향을 제공하고 간섭원만 회전했다. |
| Quantitative Evidence | 무중첩→50% 초과 중첩에서 ID 정확도는 IPD 80.40→41.15%, PhaseCoder 80.71→39.59%, ILD 76.00→38.44%, SCM 58.90→30.17%. 무중첩→75% 이상 구간의 평균 half-window IPD 변화 22.07→27.65°, GCC lag 변화 0.28→0.68 sample, ILD 변화 0.41→0.36 dB. coherence는 0.35→0.42. PATSE의 사전 지정 타깃 SI-SDRi는 15/45/90/120°에서 −0.11/+1.83/+4.35/+4.88 dB. 120°−15°의 동일 방 차이 +5.00 dB(95% CI +3.88~+6.15). 두 방향 모두 합하면 15°에서 요청 화자 9/12, 나머지 각도 각각 12/12. |
| Supporting Figure / Table | [특징·추론 시 개입](figures/04_features.pdf) · [타깃 각도](figures/05b_angle.pdf) · [채널 수](figures/05_channels.pdf) · [실측 안정성](spatial_stability.csv) · [방별 대조](bearing_sweep.csv) |
| Interpretation | 작은 각도에서 고정 PATSE의 목표 선택과 분리가 어려워졌다. 실회의에서 혼합음의 위상·지연이 더 흔들렸어도 시간적 안정성만으로 정답 화자 식별력을 설명할 수 없다. |
| Alternative Explanation | 간섭원을 이동하면 방위뿐 아니라 반사 경로가 바뀐다. 고정 enrollment, 음소 변화, 기기 gain, 특징별 축 단위가 실회의 결과에 영향을 줄 수 있다. |
| Implication for System Design | 방향이 주어지는 단계의 상한과 미지의 타깃을 찾는 단계를 분리해서 시험하고, 각 특징을 같은 음성·분모에서 검증할 수 있다. |
| Limitations | 실회의 타깃별 DOA는 미확인이다. 383개 창은 각 회의·stratum의 첫 적격 창이다. 서로 다른 특징의 불안정성이 시작되는 정확한 순서를 이 관찰만으로 정할 수 없다. |

같은 배열을 사용한 5개 simulator crop에서 400단계 ArrayDPS는 2화자 4타깃 중 3개에서 7채널이 4채널보다 좋았지만, 3화자 9타깃에서는 2개뿐이었다. 평균 SI-SDRi는 2화자에서 4/7채널 −0.09/+4.21 dB, 3화자에서 +3.07/−0.42 dB다. 3개 장면으로 모집단 우위를 주장할 수 없다. SpatialNet 2출력에 3화자를 넣으면 9개 중 3개에는 최적 순열에서도 출력이 배정되지 않는다. 2화자 4타깃에서 SpatialNet full −3.08 dB, IPD 제거 −3.91, ILD 제거 −2.76, cross-band 우회 −10.77, narrow-band 우회 −24.56 dB였다. 이 개입은 동결 모델의 추론 경로에만 적용했다. 재학습에 의한 해당 단서의 필요조건은 측정하지 않았다. [개별 source·빠진 슬롯](acoustics/paired.csv) · [subset별 화자](channel_speakers.csv)

## 5. Model Complementarity — Experiment C의 짝지은 행동

| 관찰 항목 | 내용 |
|---|---|
| Research Question | Q4. 서로 다른 공간 특징·모델이 정확히 같은 발화를 살리는가? |
| Experimental Setup | NOTSOFAR probe에서는 동일 발화에 대한 정답 speaker ID를 비교했다. 별도 36개 실제 2화자 crop에는 같은 Whisper·대역·채점으로 mic1, SpatialNet, MCA, ArrayDPS를 적용했다. 정확한 단어열로 바뀐 발화를 exclusive/union으로 계산했다. |
| Quantitative Evidence | probe에서 IPD와 PhaseCoder 모두 성공 5,918개, IPD만 881개, PhaseCoder만 793개, 둘 다 실패 5,186개. 88,886 snippets의 PhaseCoder model pass 누적 760.95 s, 공통 특징 처리 33.52 s, 측정 전체 936.57 s였다. 실제 NOTSOFAR 55개 초기 오인식 중 MC만 복구한 5개, Mic1만 1개, SpatialNet만 1개가 있었다. |
| Supporting Figure / Table | [발화×행동 행렬](figures/06_turn_matrix.pdf) · [고유·공통 복구](figures/07_complementarity.pdf) · [동일 발화 마이크·모델 원자료](matched_turns.csv.gz) · [고유 복구와 cluster CI](complementarity.csv) |
| Interpretation | 상보성은 실제로 존재하지만 그 크기는 endpoint와 코퍼스에 의존한다. 같은 발화의 정답을 알고 선택하는 union에는 실시간 선택 오차가 없다. |
| Alternative Explanation | mic subset, 출력 수, ASR 삽입과 순열 배정이 함께 달라진다. SC enrollment가 만나는 화자와 알려진 K를 받는 sampler의 입력 계약도 다르다. |
| Implication for System Design | 고정 기준을 넘어서는 추가 성공의 수와 실패 비용을 함께 보고해야 한다. feature-ID 성공과 단어 복구를 한 지표로 결합할 이유는 현재 없다. |
| Limitations | GT enrollment와 GT로 정한 crop은 미지 화자 발견을 평가하지 못한다. CPU encoder 시간은 개별 특징을 같은 속도로 구현했을 때의 인과적 비용 차이가 아니다. |

## 6. Missed-Speaker Actionability — Experiment C

| 관찰 항목 | 내용 |
|---|---|
| Research Question | Q3. 품질 개선, ID 재배정, 활동 추가, 새 트랙 생성 중 어떤 조치의 근거가 실제 관측에 있는가? |
| Experimental Setup | 11,563개 severe activity miss에서 기존 출력 슬롯이 참조 turn 절반을 덮는지 확인했다. LibriCSS 4,479개 발화의 ASR과 해당 ID 실패를 연결하고, 별도 등록 crop에서는 회의 전체 MCA 매핑과 구간 lexical 복구를 동시에 검산했다. |
| Quantitative Evidence | 다른 단일 슬롯이 절반 이상 덮은 10,995개, 여러 슬롯의 합으로만 절반에 도달한 14개, 전역 매핑이 있으나 시간이 모자란 493개, 매핑도 충분한 시간도 없는 61개. LibriCSS TA가 놓친 3,811개 중 원음으로 이미 574개를 정확하게 전사했다. 에너지 선택 SpatialNet은 이 집합에서 239개 전사를 새로 맞히고 100개를 잃었다. |
| Supporting Figure / Table | [시간 기준 actionability](figures/08_actionability.pdf) · [ID와 lexical 오류 교차](identity_vs_lexical.csv) · [MCA 고정 ID 대조](mca_fixed_identity.csv) |
| Interpretation | 기존 타깃·경계 안의 음질 개선은 가능한 행동이다. 기존 슬롯이 다른 실제 화자에게 속하면 ID를 옮길 때 그 화자를 잃을 수 있다. 61개에는 현재 출력만 사용하는 고정 ID의 재명명으로 충분한 활동을 만들 수 없다. |
| Alternative Explanation | 전 회의 Hungarian assignment는 시간 위주 평가 oracle이다. 다른 슬롯이 덮었다는 사실은 실제 타깃의 목소리가 들어 있다는 증명이 아니다. |
| Implication for System Design | 추출기로 개선 가능한 구간, 이미 맞은 전사에 잘못된 ID가 붙은 구간, 새 활동/트랙과 경계 검출이 필요한 구간을 서로 다른 대상으로 시험할 수 있다. |
| Limitations | 입력이 목표 화자·방향·경계를 알려주지 않는 경우는 참조 기반 분석으로만 식별했다. 분리 실패와 잘못된 타깃 지시를 실제 회의의 미측정 clean reference 없이 완전히 분해할 수 없다. |

행동 가능성 다섯 범주는 같은 분모의 서로 배타적인 원인으로 세지 않았다. (1) 고정된 추정 RTTM 안의 품질 개선은 실제 4회의에 paired word score가 있다. (2) 창별 GT 재매핑으로 ID 교정 상한을 재었다. (3) 단일 슬롯이 절반을 덮지 못한 568개에는 재명명 외에 시간·결합·출력 활동의 변경이 필요하다. (4) 실제 타깃 DOA 없는 PATSE, K가 주어지는 ArrayDPS와 GT 구간의 실험은 사전 추정만으로 가능한 선택을 입증하지 못한다. (5) 등록된 모든 행동을 시도해도 정확해지지 않은 단어열이 남는다. 이 마지막 분모는 아래 oracle 분석에서 명시한다.

## 7. Recovery Oracle Analysis

| 관찰 항목 | 내용 |
|---|---|
| Research Question | Q3·Q4. 고정 행동에서 놓친 사례를 이상적인 선택기로 몇 개 더 살릴 수 있는가? |
| Experimental Setup | 초기 raw 단어열에 오류가 있는 turn에서 각 고정 행동의 exact recovery와 per-turn union을 비교했다. 36개 crop 중 두 화자의 전사 순열은 평가 시에만 참조로 결정했다. activity miss와 lexical mistake의 교집합도 별도 집계했다. |
| Quantitative Evidence | NOTSOFAR 55개 초기 오인식에서 최고 고정 MC 10개, turn oracle 12개, 차이 2개(3.64%p). 43개는 어떤 행동도 정답 단어열로 만들지 못했다. 그중 TA activity도 놓친 16개로 한정하면 MC 2개, SpatialNet 1개, union 3개였다. |
| Supporting Figure / Table | [Per-turn 행렬](success_matrix.csv) · [전체 및 diarization-miss 조건](complementarity.csv) · [작업별 분모와 회의 CI](matched_summary.csv) |
| Interpretation | 일부 모델 오류에는 대체 처리가 있지만, 이미 좋은 고정 행동에 남는 선택 여지는 전체 초기 오류보다 훨씬 작다. |
| Alternative Explanation | exact match는 한 단어 개선도 무시하고, 재인식이 새 올바른 단어를 주더라도 다른 단어가 틀리면 복구로 세지 않는다. |
| Implication for System Design | 동적 처리의 이론적 이득을 먼저 공통 입력·허용 행동·실행 단위에서 측정해야 한다. |
| Limitations | 정답 화자·경계와 미래 성공을 아는 oracle이다. 활동 회복, 전사 회복, 영구 ID 회복은 각각 다른 상한이다. |

LibriCSS의 33개 초기 오인식에서 최고 고정 MC는 15개, turn oracle은 16개였다. 최고 고정 대비 union의 추가 회복률에 대한 cluster 95% CI는 LibriCSS 0~9.09%p, NOTSOFAR 0~9.26%p였다. 표본 안의 고유 복구가 모집단의 양의 우위를 확정하지는 못한다. TA도 놓친 27개로 한정하면 13 대 14였다. 회의 전체에서 소리의 활동과 참조를 매핑한 ID가 일치하고 turn의 절반 이상을 덮어야 한다는 기준을 붙이면, MC의 lexical gain 15/10개 중 LibriCSS 12개, NOTSOFAR 6개가 남는다. 남는 슬롯의 단어 삽입까지 금하면 각각 3/4개였다. LibriCSS에서 MCA는 raw 61.12%에 비해 cpWER 118.58%로 악화했으며, 458개 삽입 중 378개가 추가 슬롯에서 나왔다. 유용한 타깃 전사를 얻는 것과 회의 결과 전체를 개선하는 것은 실제로 다른 판정을 냈다. [전역 ID](mca_fixed_identity.csv) · [추가 출력 민감도](stricter_recovery.csv) · [모든 출력의 편집](word_diagnostics.csv)

## 8. Compute–Recovery Trade-off — Experiment D

| 관찰 항목 | 내용 |
|---|---|
| Research Question | Q5. 같은 추가 시간에서 고정 처리와 선택적 재처리의 실질 차이는 얼마인가? |
| Experimental Setup | 만남별 keep 또는 1개 행동. 공통 raw ASR 후 측정한 실제 시간을 청구하고 고정 mic/full-array, 50개 random seed, RMS contrast, raw ASR confidence, reference oracle을 비교했다. 별도 54개 LibriCSS 녹음에서는 동일한 통계적 공간처리의 2/4/7채널을 비교했다. 두 oracle 모두 처리할 녹음을 최적으로 선택하게 해 ‘언제 처리’와 ‘어느 행동’을 구분했다. |
| Quantitative Evidence | 통계적 공간처리에서 301개 initial activity miss 중, 절반 예산 1,521.76 s에서 dynamic 137개 대 best fixed 129개(+8, 2.66%p). 전체 예산 3,043.25 s에서 150 대 150(+0). 두 행동의 실제 lexical 비교는 절반 예산에서 LibriCSS 6 대 6, NOTSOFAR 5 대 4였다. |
| Supporting Figure / Table | [최적 고정과 동적 선택](figures/09_oracle.pdf) · [6개 정책의 예산별 recall](figures/10_compute.pdf) · [네 행동의 실제 지출 Pareto frontier](figures/10b_pareto.pdf) · [정책별 선택·지출](all_action_policies.csv.gz) |
| Interpretation | 같은 GT trigger 권한을 주면 행동 선택만으로 얻는 추가 이득은 이 조건에서 예산에 따라 작거나 0이 된다. |
| Alternative Explanation | 처리 단위를 turn으로 쪼개거나 새로운 행동을 허용하면 상한이 달라진다. 실제 실행 전 정확한 소요시간을 안다는 가정도 유리하다. |
| Implication for System Design | 같은 비용에서 최고 고정 모델, 최적 고정 admission, 동적 oracle 세 가지를 각각 비교할 필요가 있다. |
| Limitations | 실측을 이용한 offline replay이며 최적화기 자체는 배포 가능한 정책이 아니다. cold startup, 모니터링 전력, 전체 연산자 FLOPs는 공통 측정되지 않았다. 시드 구간은 모집단 CI가 아니다. |

MCA에 전체회의 처리를 청구하고 ArrayDPS까지 허용한 네 행동 비교에서, LibriCSS는 465.95 s 예산에서 최적 고정 13 대 동적 16, 1,863.42 s에서 15 대 16이었다. NOTSOFAR는 370.71 s에서 8 대 11, 1,482.48 s에서 10 대 11이었다. 같은 crop의 여러 turn에 한 번에 한 행동만 적용하기 때문에 후자의 전체 예산 11개는 turn oracle 12개보다 적다. 최고 고정도 GT로 처리할 crop을 선택한 상한이다. 실행 가능한 두 행동 정책의 절반 예산에서 LibriCSS의 고정 full-array 4개, confidence 5개, quality 3개, random 평균 2.30개였다. NOTSOFAR에서는 최고 고정 mic1 4개, confidence 0개, quality 1개, random 평균 2.04개였다. 관측한 휴리스틱의 이득은 코퍼스 간 일관되지 않았다. [실제 지출·선택](all_action_policies.csv.gz) · [비지배점](all_action_pareto.csv)

## 9. Damage and False Recovery — Experiment E

| 관찰 항목 | 내용 |
|---|---|
| Research Question | Q6. 새로 맞힌 전사나 활동의 대가로 기존 정답을 얼마나 훼손했는가? |
| Experimental Setup | 동일 발화의 전후 word alignment와 회의 ID를 연결했다. 4개 추정 RTTM 회의와 36개 사전 등록 crop을 따로 집계했다. 과거 NOTSOFAR 80회의의 2개 기기 SC/NSD 활동 결과는 원래 시간축·고정 ID로 별도 재산출했다. |
| Quantitative Evidence | 4회의 organizer tcpWER에서 어휘가 있는 610개 turn 가운데 MCA 분리 후 exact recovery 79, damage 13, net +66. NOTSOFAR 등록 crop에서 MC 10/1, SpatialNet 2/1, ArrayDPS 2/6(각각 gain/damage). 과거 Rockfall NSD는 10,268 severe miss 중 719개를 회복하고, 8,040 기존 covered 중 1,390개를 잃었다. severe gain−damage는 −671, 중간 등급에서 신규 covered 393개를 포함한 전체 covered 변화는 −278개였다. |
| Supporting Figure / Table | [분리 결과의 gain/damage](figures/11_damage.pdf) · [4회의 turn 전이](mca_rttm_transitions.csv) · [삽입·삭제·치환·중복 후보](word_diagnostics.csv) · [과거 기기 전환 원인 원자료](historical_arrays/mechanisms.csv.gz) |
| Interpretation | 같은 RTTM 안의 파형 변경은 여기서 순이득이 있었다. 물리 배열과 화자 mapping이 바뀌는 행동은 얻은 활동보다 더 많은 기존 활동을 훼손할 수 있었다. |
| Alternative Explanation | 과거 손상 1,390개 중 1,357개는 NSD 변경 없이 Rockfall SC로만 바꾸어도 손상됐다. 635개는 새 기기에 매핑된 해당 ID가 없었고, 1,249개에서는 어떤 기존 슬롯이 여전히 절반을 덮었다. 이 집합들은 중첩한다. 실제 화자가 사라졌다고 해석할 수 없다. |
| Implication for System Design | 순이득 외에 이미 맞은 집합의 손상률, 새로 추가된 잘못된 시간·ID, 중복 조건까지 같이 측정해야 한다. |
| Limitations | 과거의 719/1,390은 두 물리 기기의 전신 diarization 실험이다. 여섯 모델의 최종 separation이나 SCOPE 성능으로 합산할 수 없다. 실제 회의의 clean stem이 없어 음향 artifact의 인과 기여는 미확정이다. |

과거 결과에서는 새로 추가된 activity 중 정답 지지가 전혀 없는 연속 ID 구간이 3,296개였다. GT 침묵 위에 추가된 시간 1,344.61 speaker-s, GT 발화 중 잘못된 ID로 추가된 시간 4,026.39 speaker-s였다. gain 719개 중 588개는 Rockfall SC만으로도 얻었다. 3개 행동의 GT turn oracle은 780개, 최고 고정은 719개로 차이 61개(10,268개 분모의 0.59%p, 회의 95% CI 0.40–0.83%p)였다. 단위가 구간인 false event와 단위가 발화인 손상을 서로 빼지 않았다. [과거 원시 재검산](historical_arrays/summary.json)

NOTSOFAR 61개 crop-turn 중 43개에는 원래 발화의 일부 단어만 포함됐다. 완전히 들어온 18개만 보면 MC의 gain/damage는 3/0이다. LibriCSS 36개는 모두 온전한 발화다. 동일 4회의의 실제 단일 화자 484개 구간에서 가장 강한 다른 출력과 타깃 출력의 에너지 차이 중앙값은 −10.94 dB지만, 15개에서는 다른 출력이 같거나 더 컸다. 이는 슬롯 간 leakage의 관측치다. 원음에 해당 화자만 있었더라도 clean image가 없으므로 이 값만으로 분리 artifact의 종류를 확정할 수 없다. LibriCSS ArrayDPS 첫 구간에서는 참조 27단어에 삽입 173개가 발생했고 같은 문구가 반복됐다. 이 outlier를 제외하지 않았다. [구간별 leakage](mca_solo_leakage.csv.gz) · [실제 전사](../metrics/independent_audit/arraydps/meetings/case_00/score.json)

## 10. Key Observations

| 질문 | 이번 증거가 지지하는 답 |
|---|---|
| Q1 | 로컬 TA에서는 총 활동이 적거나 오랫동안 사라졌다 돌아온 화자가 특히 많이 누락됐다. 한 화자 전체의 누락과 발화 하나의 누락은 규모와 원인이 달랐다. |
| Q2 | 동일 posterior에서 ID 교환 효과가 크고, 같은 발화가 이미 올바르게 전사된 경우가 있다. 겹침은 어휘 오류와 특징 식별 악화에 연관된다. 물리적 masking, 화자 이동, 잡음의 독립적인 인과 효과는 실회의만으로 미확정이다. |
| Q3 | 이미 추정된 화자·경계의 실제 음질 개선은 4회의 matched RTTM에서 확인했다. 고정 출력의 재명명만으로 채울 수 없는 시간과 ID가 있다. oracle target 지정의 성공을 새 트랙 발견으로 볼 수 없다. |
| Q4 | 특징과 분리 모델에 고유 성공이 있었다. 같은 어레이에서 모든 채널이 항상 우세하지 않았고, 서로 다른 물리 배열로 옮기는 경우에는 ID 연결 손상이 컸다. |
| Q5 | 활동 상한의 동적 선택 이득은 동일한 전체 예산에서 0개, 절반 예산에서 8개였다. 실제 전사에서는 허용 모델·예산·회의 비용에 따라 바뀐다. |
| Q6 | 얻는 발화와 잃는 발화는 별개다. 고정된 추정 구간의 MCA는 79/13, 과거 다른 기기 경로는 719/1,390이었다. 두 비율의 모집단과 개입이 다르다. |
| Q7 | 음성이 포착됐는지, 화자가 지속적으로 추적됐는지, 출력 변경이 기존 정답을 보존하는지를 분리한 평가 문제는 근거가 있다. 특정 복구 구조나 선택기가 최상이라는 증거는 부족하다. |

## 11. Implications for Future System Research

| 관찰 항목 | 내용 |
|---|---|
| Research Question | Q7. 어떤 연구 문제를 다음 시스템의 배경·동기와 연결할 수 있는가? |
| Experimental Setup | 동일 시간·참조에서 구분한 전사, 활동 및 영속 ID, 알려진 타깃의 소스 분리, 실제 비용 상한과 손상을 함께 해석했다. |
| Quantitative Evidence | 시간/ID 누락인데 원음 전사가 정확한 574개, 새 시간 또는 조합이 필요한 568개, 동일 whole-meeting RTTM 아래 순 lexical gain 66개, 전체 예산 subset-choice gap 0개가 동시에 관찰된다. |
| Supporting Figure / Table | [ID와 단어의 교차](identity_vs_lexical.csv) · [행동 가능성](figures/08_actionability.pdf) · [예산별 oracle](figures/09_oracle.pdf) · [gain/damage](figures/11_damage.pdf) |
| Interpretation | 연구 배경으로는 다중화자 관측의 불완전성, 관찰로는 서로 다른 실패 단위, 동기로는 현재 출력에서 타깃과 경계를 정할 수 있는지의 문제가 성립한다. |
| Alternative Explanation | 더 좋은 사전학습 diarizer가 있으면 ID 실패의 규모와 행동의 선택 가치가 달라질 수 있다. |
| Implication for System Design | 차후 설계 가설은 기존 화자 추적, 새 활동의 검출, 음질 개선 중 어느 실패를 다루는지 및 같은 비용의 고정 기준을 넘는지를 사전에 정할 수 있다. 설계 선택은 이번 연구의 산출물이 아니다. |
| Limitations | LLM 교정, 동적 채널 선택, 새 검증기나 새 트랙 생성의 효과를 측정한 실험은 없다. 특정 방법의 novelty 또는 성능을 이 결과로 정당화할 수 없다. |

## 12. Limitations / Negative Results

실회의 최종값은 과거 분석에 노출된 같은 코퍼스에 대한 탐색적 결과다. PhaseCoder의 signed 좌표 판독과 공통 peak 정규화는 종전 LOCATA eval의 실패를 관찰한 뒤 dev에서 선택했다. 이 조건은 새 합성 각도 시험 전에 고정했다. LOCATA 실측치는 이전에 노출된 평가 자료의 탐색적 결과다. [선택 과정](../../configs/phasecoder_locata_transfer.json) 두·세 화자의 소규모 acoustic 비교, 네 회의의 원래 ASR, 긴 회의의 저성능 TA에는 각각 별도의 일반화 한계가 있다. 사전학습이 없는 Beyond DER, 저자 전체 적응이 없는 MCA 및 로컬 PATSE·SpatialNet의 수치를 저자 성능으로 사용할 수 없다. PhaseCoder의 위치 head 수치 일치와 endpoint의 물리 정확도도 별개다. 분리기의 합성 SI-SDR 이득이 실제 인식 이득을 보장하지 않았다. source ID·기하·언어·정렬이 없는 조합, feature 없이 재훈련, clean real source-image artifact, 모든 비용을 포함하는 배포 latency는 N/A이다. 이전 SCOPE의 No-Go는 [별도 역사 보고서](../observations/scope_feasibility.md)에 보존했다. [정의·재실행 절차](reproduction.md) · [전체 평가 보고서](evaluation_report.md)
