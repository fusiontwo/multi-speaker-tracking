# 결정 실험 보고서 | 탐지, 행동, 비용을 같은 입력에서 분리하기

**판정** A의 두 공간 검출기는 순훼손, B의 장기 복귀 ID 재배정도 순훼손이다. C에는 작은 예산에서 oracle 여지가 있지만 현재 관측으로 안정적으로 실현했다고 볼 수 없다. D는 기존 증거에 따라 중단했다. 아래 결과는 이번에 수행한 결정 실험, 기존 고정 결과의 재계산, 과거 SCOPE 대조를 구별한다.

## 실험 설계

| 후보와 RQ | 가설 및 조작 변인 | 고정 조건·비교군·자료 | 지표, 기대 증거, No-Go |
|---|---|---|---|
| A. 기존 활동이 설명하지 못하는 소리를 찾아 지속되는 트랙을 만들 수 있는가? | 출력 공백의 음성 VAD와 단독 출력 위의 공간 rank, 별도 민감도 분석의 과거 speaker SCM 투영 잔차 | 동일 PCM·어레이·추정 NSD·과거 갤러리·1초 grid·보류/등록 규칙. KEEP는 추가 0. Dev 4, test 18 NOTSOFAR 회의 | 실제 부족 검출 precision/recall, 올바른 추가−거짓 추가, 기존 정답 훼손, 지속 birth. 순이득 회의 bootstrap 하한 >0, 지속 트랙이 모두 필요 |
| B. 과거의 음성·공간 단서로 복귀 ID 선택을 개선하는가? | x-vector cosine, IPD cosine, 1:1 fusion, dev 임계치 미달 시 KEEP | 동일 갤러리·질의·과거만 갱신, 기존 NSD ID 유지. 같은 dev/test. 실제 단독·예측 단독·VAD 양성·갤러리 존재는 평가 cohort | 장기 복귀의 paired 정답 차이, 새/복귀 구분 및 훼손. fusion의 acoustic 및 KEEP 대비 95% 하한이 모두 양수일 때만 확대 |
| C. 같은 추가 시간 예산에서 입력별 처리 선택이 필요한가? | 1개 crop에 KEEP/mic1/SpatialNet/MC 중 하나. 신호 정책, 단일 종류·세션-ID 순, 단일 종류+oracle admission, dynamic oracle | 동일 NOTSOFAR 18개 기존 crop·Whisper·매핑·입력, 40/150/400/1000초 cap. dev의 같은 rank 규칙. 기존 LibriCSS 및 같은 어레이 2/4/7 채널 비교도 재사용 | exact lexical gain, damage, net, 처리 시간. 고정+최적 admission의 잔여 차이와 비오라클 실현량이 모두 있어야 scheduler가 타당 |
| D. 같은 행동을 줄 때 문맥이 추가로 유익한가? | 과거 고정 SCOPE의 acoustic+spatial 대비 같은 입력에 past-context LLM 추가, current-only 대조 | 그 실험 고유의 dev fit 4, calibration 3, 노출 test 6회의·60블록, 같은 false alarm 또는 비용. 새 LLM 호출 없음 | 동일 FPR recall, 실제 이로운 편집과 net speaker-time. 확인된 독립 이득이나 구분되는 문제 설정이 없으면 종료 |

추가 모델 훈련은 0회다. Dev와 test 회의 ID는 분리했고 dev 4회의·한 방에서 음성/공간 score의 분위수만 정했다. Test 18회의는 서로 다른 주제이지만 7개 방이며 참가자가 반복된다. 테스트를 이미 이전 관찰에 사용했다. 일반화·우선권 검증용 미노출 test로 제시하지 않는다. scorer와 정책 코드를 나누고 blind decision의 SHA를 저장한 뒤 참조를 결합했다. A/B에 제공하는 기준 NSD 자체는 전체 회의에서 얻은 활동이다. [프로토콜](protocol.md) · [dev 임계치와 표본 수](calibration.json) · [판정 원본 SHA](blind_decision_receipt.json)

## A. 신호 탐지와 실제로 방출한 추가 화자

6,738초 분량의 전체 grid를 평가했다. 참조를 보고 시작점이나 목표를 고르지 않았다. 중앙 mic의 WebRTC VAD(mode 2) 양성이면서 추정 ID가 없으면 공백 후보다. ID가 하나면 7채널 STFT에서 주파수별 λ₂/trace 중앙값이 dev의 단독 발화 90분위수(0.1612)를 넘을 때 겹침 후보다. 과거에 추정된 다른 ID와 유사하면 그 ID를 추가하고, 미등록 후보는 최소 2초 떨어진 두 관측이 dev 기준을 만족할 때 앞선 출력을 수정하지 않고 새 ID로 방출했다. 발화 음성인지 확인하는 VAD와 실제 speaker x-vector는 쓰지만, 타깃 stem이나 정답 enrollment는 쓰지 않았다. [블록 특징](../../experiments/research_direction/features.py) · [후보 및 등록 구현](../../experiments/research_direction/decisions.py)

| 시험 | 실제 부족 검출 / 실제 부족 | 검출 precision | 올바른 ID 추가 | 거짓 추가 (원래 정확한 블록) | 순추가 | 새 트랙 / ≥2 참조 turn 지지 |
|---|---:|---:|---:|---:|---:|---:|
| 보존 | 0/880 | 해당 없음 | 0 | 0 (0) | 0 | 0/0 |
| 공백+단독 rank | 69/880 | 69/170 = 40.6% | 38 | 106 (76) | −68 | 6 / 3 |
| 공백+단독 과거 speaker SCM 잔차 | 171/880 | 171/374 = 45.7% | 99 | 244 (80) | −145 | 9 / 5 |

잔차 대조는 primary 결과를 본 뒤 추가한 **탐색적 민감도 시험**이다. 동일 활성 slot의 과거 VAD 양성 단독 블록으로 주파수별 SCM을 누적한다. 현재 SCM의 trace로 나눈 뒤 과거 주 고유벡터 방향에 남는 전력을 전체에서 빼고 주파수 중앙값을 취한다. 현재 블록은 채점 후 메모리에 들어간다. dev에서 같은 90분위수 규칙을 한 번 적용하고 과거 template가 없으면 겹침 후보를 내지 않았다. 변경한 것은 검출 점수와 그 dev 단위 임계치이며, 음성 파형을 분리해 ASR을 다시 돌린 실험은 아니다. 잔차가 더 많은 실제 누락을 검출하면서도 개입 순효용은 악화했다. [그림 4](figures/04_residual.pdf) · [잔차별 회의 결과](residual_by_session.csv) · [정의와 실행](../../experiments/research_direction/residual.py)

Primary 순추가는 회의당 −3.78(95% 회의 bootstrap −6.11~−1.94)다. 잔차는 −8.06(−14.39~−3.67), 잔차−rank의 paired 차이는 −4.28(−11.33~+0.67)이다. 두 방법의 순위까지 확정할 증거는 부족하다. 올바른 ID 추가와 거짓 추가를 대칭으로 세는 지표이며, 공식 DER이나 단어 복구율은 아니다. 거짓 추가의 비용을 더 높이면 두 정책의 평가는 더 나빠진다. [검출과 행동의 교차표](detection_actions.csv) · [잔차 요약](residual_summary.json)

두 검출기가 모두 정의되는 VAD 양성·NSD 단독 2,678개 블록(실제 부족 468개)에 한해 검사량을 동등하게 한 대조도 했다. 전 회의의 점수를 사후 정렬해 동일한 상위 138개를 검사하면 rank와 잔차 **모두 실제 부족 48개**였다. 전체 precision–recall의 average precision은 0.303과 0.362였다. 따라서 고정 dev 임계치에서 69→171개가 된 것을 **동일 검사 비용에서의 검출력 향상**으로 읽을 수 없다. 이 top-k 진단은 미래 순위를 쓰며 배포 정책에 포함하지 않았다. [같은 검사량 비교](matched_alerts.csv)

**Birth를 처음 방출한 순간**에 primary의 6개 중 올바른 ID 추가는 0개였다. 이후 기존 회의 슬롯이 매핑하지 못한 참조 화자와 계속 겹친 트랙은 3개였다. 각 화자는 birth 전에 이미 11·18·2개 참조 turn을 끝냈다. 따라서 회의에 처음 등장한 화자 발견 성공은 입증되지 않았다. 이 세 트랙도 향후 구간을 보고 고정 매핑한 관대한 검사다. 새 트랙을 사용한 전체 블록은 16개 정답·41개 거짓이었다. 가장 중요한 다음 대조는 틀린 ID를 한 번 공개한 뒤 되돌리는 방식과 첫 방출의 정확도를 올리는 방식이다. [최초 방출 재검산](birth_events.csv)

## B. 알려진 단독 화자와 실제 첫 등장·재등장

| 동일 후보 집합 | 대상 블록 | KEEP | 음성 | 공간 | 음성+공간 | 임계치 적용 fusion, 미달 시 KEEP |
|---|---:|---:|---:|---:|---:|---:|
| 적격 단독 블록 | 2,244 | 2,057 | 1,892 | 1,998 | 1,957 | 1,975 |
| 실제 첫 발화 시작 후 2초 이내 | 15 | 14 | 4 | 5 | 5 | 10 |
| 30초 이상 침묵 후 복귀 시작 2초 이내 | 35 | 32 | 26 | 27 | 28 | 30 |

장기 복귀 fusion의 KEEP 대비 paired 차이는 −11.4%p(95% −25.0~−2.9), acoustic 대비 +5.7%p(0.0~+17.6)였다. 음성+공간의 4개 추가 오답에 대응하는 기존 오답 복구는 0개였다. 모든 단독 질의에서 공간 임계치 보호가 복구 9·훼손 12, 순 −3/2,244까지 손실을 줄였지만 양의 개선은 아니었다. 좌석·마이크가 바뀔 때의 공간 필요성은 검증하지 못했다. [정답 수·보호 규칙·신뢰구간](pilot_summary.json) · [그림 2](figures/02_identity.pdf)

블록 중복에 민감한지 확인하려고 각 reference turn의 **첫 적격 블록 하나만** 골랐다. 첫 등장 84건 중 13건만 적격, KEEP 12/13, fusion 3/13. 장기 복귀 126건 중 29건만 적격, KEEP 26/29, acoustic 20/29, spatial 21/29, fusion 22/29였다. 갤러리가 아예 없거나 실제·예측 중첩인 사건을 유리하게 맞힌 것으로 세지 않았다. 35개 적격 복귀 블록 중 실제 ID가 사후 매핑상 이전 갤러리에 있던 것은 28개뿐이었다. [전체 210개 event와 제외 표시](return_events.csv)

기존 신원과 새로운 신원을 구분할 때, 첫 등장 15개 적격 블록에서 acoustic/spatial/fusion이 unknown을 낸 횟수는 6/11/8개였다. 복귀 35개에서 잘못 unknown을 낸 횟수는 0/13/2개였다. 첫 등장 15개 중 5개는 2초 내 후속 블록이거나 과거 잘못된 baseline 등록으로 사후 매핑상 갤러리에 같은 ID가 이미 있었다. 자연 대화의 첫 등장과 추정 메모리에의 미등록은 별도 정답이다. unknown은 보류 표시이며 성공적인 새 화자 생성과 구분했다. [open-set 원자료](pilot_summary.json)

## C. 동일한 비용 상한에서 바뀌는 결론

18개 NOTSOFAR crop(61개 참조 turn)에서는 알려진 K가 필요한 ArrayDPS, 실제 target DOA가 필요한 PATSE를 추가 행동에서 제외했다. 각 crop의 선택은 KEEP, mic1+ASR, SpatialNet+ASR, MC+ASR이다. MC 비용에는 해당 회의의 전처리와 분리, 별도 재사용한 SC와 crop ASR까지 부과했다. 합성예산 단위나 파라미터 수가 아닌 같은 호스트에서 기록한 추가 wall seconds다. 공통 raw ASR 비용은 모든 정책이 동일하게 지므로 cap 밖에 있다. 알고리즘 운영 비용은 crop의 PCM에서 측정한 rank/VAD 시간을 더했다. 실제 처리비를 아는 admission replay이며 미지의 실행시간에 대한 온라인 보장은 없다. [비용 계보](../baseline_reanalysis/mca_charged_cost.csv) · [최적화·비오라클 규칙](../../experiments/research_direction/budget.py)

| 공통 cap (초) | 사후 최고 고정 arm, 세션순 admission | 음성+rank 규칙 | 단일 arm+oracle admission | dynamic oracle | 종류 선택만의 추가 상한 |
|---:|---:|---:|---:|---:|---:|
| 40 | 3 | 3 | 4 | 5 | 1 |
| 150 | 3 | 4 | 4 | 8 | 4 |
| 400 | 3 | 4 | 8 | 10 | 2 |
| 1,000 | 9 | 4 | 9 | 10 | 1 |

수치는 순 exact 복구 발화 수다. 150초에서 신호 규칙은 91.15초, gain 5·damage 1. 최고 고정 mic1은 49.90초, 4·1. 두 oracle은 각각 4·0, 8·0이다. 검출 gate가 켜진 crop은 1/18개여서 이 한 건으로 화자별 scheduler의 일반화를 주장할 수 없다. 복구 상한의 최적화는 사후 정답을 읽는 정수계획법이며 동점에서 시간을 최소화한다. 전체 turn에 맞는 동일 action을 요구하는 crop 단위와, 각 turn마다 가장 잘 맞는 출력을 택하는 12/55 oracle은 다른 실험이다. [전체 cap별 실제 행동·훼손·시간](budget.csv) · [그림 3](figures/03_budget.pdf)

같은 물리 어레이 2/4/7마이크를 바꾼 **기존 전신 spatial refinement**에서도 목적함수에 따라 결론이 달라졌다. 절반 예산에서 동적 gain 137·damage 8, 고정 7채널 129·0으로 **양쪽 순 129**였다. 전체 예산은 양쪽 150·1이다. 이 자료는 우선 gain 최대화 후 damage 최소화한 oracle이고 등록된 여섯 checkpoint의 새로운 성능 근거로 쓰지 않았다. 반대로 2·3인 합성에서는 같은 ArrayDPS에서도 어떤 subset이 유리한지가 달랐다. 물리 조건에 따른 차이와 이를 정답 없이 선택할 능력 사이의 간극이 남는다. [같은 배열 예산 원장](../baseline_reanalysis/channel_budget_replay.csv) · [합성 화자별 음향 비교](../baseline_reanalysis/acoustics/paired.csv)

같은 비용에서 **실제 화자별로 별도 routing하는 선택권**의 상한도 독립적으로 계산했다. 같은 crop에서 두 화자가 같은 backend를 택하면 실행비는 한 번만 부과하고, 서로 다른 backend를 택하면 둘 다 전액 부과한다. 올바른 사람과 미래의 ASR 결과까지 아는 speaker oracle의 최고 순복구는 cap 순서대로 **5, 8, 11, 11**이었다. 같은 crop 전체에 한 행동을 고르는 dynamic oracle **5, 8, 10, 10** 대비 추가 여지는 0, 0, 1, 1개였다. 150초에서 보이는 4개의 선택 여지는 이 자료에서는 화자별로 세분하지 않아도 달성 가능하다. 이 상한은 unassigned stream의 단어 삽입을 벌점으로 매기지 않는 exact-turn 목적함수에 한정된다. [화자별 비용·선택·정수 최적화 결과](speaker_budget.csv) · [재계산 코드](../../experiments/research_direction/speaker_budget.py)

## D. 같은 context 실험을 반복할 근거가 없었다

과거 SCOPE에서 60블록 중 severe 20개, 제안 메뉴에 실제 유익한 speaker edit가 있었던 블록은 3개였다. 10% FPR에서 acoustic+spatial recall 35%, 여기에 past-context LLM을 더해도 35%. full policy는 28회 공간 확인 및 139.96 추가초를 사용하고 순 −0.71 speaker-s(회의 95% −7.33~6.41)를 기록했다. 이는 Community-1을 사용한 별도 과거 실험이며 이번 NSD에 재사용한 성능이 아니다. 정답 텍스트에서만 보이는 단서나 새 사용자 feedback을 독립 입력으로 가정하지 않았다. [고정 정책과 paired 대조](../observations/scope_feasibility.md)

## 비용·재현·해석

Primary 18회의 6,738초에 대한 전체 파일 읽기·VAD·Kaldi x-vector·공간 특징은 40.58 wall seconds, 그중 STFT/IPD/SCM 합계 9.82초였다. 메모리 결정은 별도 0.145초였다. 호스트에서 배치 실행한 추가 probe 비용이며 첫 NSD 추정, 1초 관측 대기, GPU 메모리·단말 전력·장치 간 전송은 포함하지 않는다. 원래 NSD는 비인과적 회의 등록을 사용하므로 이 숫자를 streaming latency로 읽을 수 없다. 실데이터에 clean/DOA/SNR/이동 정답이 없어 공간 잔차의 원인을 물리적으로 분해할 수 없고 실험의 음성 embedding 하나로 모든 acoustic verifier의 한계를 판정할 수도 없다. [특징별 비용](feature_receipt.json) · [메모리 비용](blind_decision_receipt.json) · [재생성 절차](README.md)

별도 scratch에서 dev 4회의의 추정 NSD와 22회의 전체 원음 특징부터 다시 계산했다. test NSD와 기존 separation/ASR 원장은 두 실행에서 동일하게 재사용했다. 블라인드 정책·채점·화자별 예산 결과 등 14개 파일은 바이트 단위로 일치했고 32개 예산 정책의 행동과 점수가 모두 같았다. 독립적인 참조 화자별 구간 합산에서도 6,738개 중점, 880개 부족, 69개 탐지 적중, 144개 실제 방출을 재확인했다. [재실행 검산](validation.json)
