# Which speakers are left out, and which interventions can bring them back?

## The three strongest observations and figures

| Observation | 직접 측정한 근거 | 논문용 Figure |
|---|---|---|
| **An occupied output slot is a poor proxy for recoverable speaker activity.** | 같은 NOTSOFAR 93회의에서 Community-1이 놓친 9,000개 중 8,729개(97.0%)에 다른 슬롯이 있었다. 이미 포착한 동시 화자들의 활동을 보존하면, 이상적으로 재배정해도 충분한 슬롯 시간이 남는 발화는 4,629개(51.4%)다. 로컬 MCA에서도 96.1%에서 27.6%로 줄었다. 별도 4회의에서 분리 후 정확해진 전사 79개 중 78개는 원래부터 올바른 활동 트랙이 있었다. | [Fig. S4 · Where the pipeline fails](../figures_supplementary/S4_failure_landscape.pdf) |
| **Low-participation speakers lose coverage even within comparable turns.** | 같은 회의·발화 길이·중첩 구간에서 비교한 하위 대 상위 발화시간 사분위의 누락률 차이는 Community-1 **+19.0%p** [14.5, 23.3], 로컬 MCA **+11.5%p** [4.6, 19.1]였다. 439개 회의-화자, 공통 지지가 있는 9,734개 발화에서 추정했다. | [Fig. S5 · Coverage by speaker](../figures_supplementary/S5_speaker_coverage.pdf) |
| **Recovery depends on access to the intended speaker and on preserving correct outputs.** | 미검출 32개 발화에서 기존 정확 전사는 0개였다. 정답 경계와 원음·기존 MCA 슬롯 사이의 사후 선택으로 17개, 착용 마이크도 선택지에 넣으면 29개가 정확해졌다. 전체 균형 표본 64개에 정답 경계 원음만 일괄 적용하면 기존 정답 8개를 잃었다. | [Fig. S7 · Target access](../figures_supplementary/S7_target_access.pdf) |

**The most promising research problem.** 이미 다른 사람이 말하고 있는 시간에 과소대표 화자의 활동을 추가하면서, 기존에 올바르게 포착한 동시 화자의 활동과 단어를 보존할 수 있는가? 방향 A(화자별 누락 탐색)를 주 문제로, 방향 E(복구로 인한 훼손)를 성공 조건으로 선정한다. **문제 검증은 GO, 구현 방법의 채택은 보류**한다. 실제 시스템이 정답 경계·화자·참조 전사 없이 이 여지를 실현하는지는 열려 있다.

**What the evidence does not support.** 시간 중첩만으로 보조 출력의 소유자를 확정할 수 없다. 고정된 입력에서 더 좋은 공간 분리 결과가 나와도 새 화자가 발견됐다는 증거는 얻어지지 않는다. 현재 결과는 범용 동적 채널 스케줄러, 공간·음향 특징 결합만의 신규성, 별도 LLM의 필요성, 미노출 회의나 엣지 장비에서의 이득을 뒷받침하지 않는다. 90,922는 평가 가능한 발화 기록 수다. 인구집단 추론의 독립 표본 수로 사용하지 않았다.

**여섯 모델의 같은 입력 비교.** NOTSOFAR 18개 회의에서 각각 동일한 4초 클립을 사용했다. [Fig. 2](../figures_main/02_turn_evidence.pdf)는 61개 발화의 전사·화자 트랙·방위각 출력을 같은 열로 연결한다. [Fig. 4](../figures_main/04_recovery_damage.pdf)에서 기존 오답 55개 중 네 파형 모델 어느 하나가 정확하게 복구한 것은 11개다. MCA 10개, SpatialNet 2개, ArrayDPS 2개, 고정 방향 PATSE 0개이며 일부는 중복된다. [Fig. 5](../figures_main/05_two_speakers.pdf)에서 각 모델이 두 화자의 모든 단어를 정확히 낸 클립은 각각 0/18이다. MCA와 Beyond DER의 매핑된 트랙이 두 화자 각각의 모든 발화를 절반 이상 덮은 클립은 4/18과 2/18이다. PhaseCoder는 피크 정규화 후 중첩 19.04초 전체에서 단일 방위각을 출력했고, 참조 무음 2.101초 중 1.951초에도 방위각을 출력했다. 방향 출력만으로 동시 화자의 존재·신원을 검증하기 어렵다는 사례다. 실제 화자 방향을 알 수 없어 PATSE에는 사전에 고정한 0°·180°만 질의했다. 공통 구간을 채점하되 MCA와 Beyond DER는 회의 전체 문맥을 사용한다. 이 결과는 이미 분석한 18개 클립에 한정된다. [구간별 원자료](../05_model_complementarity/shared_turns.csv.gz) · [채점 조건](figure_guide.md)

## Data and identification

| 자료 | 실제 사용 범위 | 가능한 해석 |
|---|---|---|
| NOTSOFAR | 237회의 manifest, 시간 주석 58,428발화. 비교는 동일한 mc_plaza_0의 93회의·9개 방·22,117발화. Community-1 단독 기록은 129회의. 4회의에는 동일 시간축의 추정 RTTM, 원음·분리 ASR, 착용 마이크가 모두 있다. | 자연 대화의 화자별 활동 및 대응되는 단어. 4회의 ASR 코호트와 93회의 활동 코호트의 분모를 유지했다. |
| LibriCSS | 60녹음·5,023발화. 원래 dev 6녹음을 제외한 분석은 54녹음·9개 부모 세션·4,479발화·96,585단어. 같은 방과 어레이에서 비교했다. | 정의된 마이크 배치, 재생 음성, 제공된 발화 경계. 부모당 여섯 녹음이며 방 간 일반화 자료는 없다. |
| MCoRec | 전체 148세션. 평가 시계가 있는 train/dev 81세션·27,471발화를 census에 포함했다. 공식 test 67세션은 표적 참가자 명부와 로컬 예측 수를 비교했다. | 명부에 있는 사람 수와 이들이 실제로 말한 시각은 서로 다른 주석이다. Test 발화별 누락률을 산출할 수 없다. |
| WOLF | 14게임, 매 60초마다 1초씩 원본 48 kHz 8채널을 읽은 532구간·14,896쌍-구간. | 실제 위상·공분산의 변동을 측정했다. 여덟 채널의 동기성과 물리 위치·화자 시간 정답은 별개의 요건이다. 정답 부재로 화자 추적·거리·WER 평가를 유보했다. |

6개 모델의 최종 감사 판정과 현재 파일의 해시를 대조했다. SpatialNet은 공식 Small 구조와 로컬 10,000-update 가중치의 에너지 기반 스트림을 사용했다. MCA-DCF-DS는 SC 등록과 NSD 화자 활동, 로컬 MC 마스크·MVDR 경로를 사용했다. 논문의 전체 교사·학생 적응과 채널 융합 성능은 미검증이다. PATSE는 로컬 훈련 추출기에 실제 렌더링 타깃 방향을 제공했다. PhaseCoder는 공식 JAX 가중치의 공간 임베딩과 위치 출력에만 사용했다. ArrayDPS는 공개 EMA, 정답 K=2, 8 kHz, 세 마이크, 400단계, 단일 trial의 코드 설정이다. Beyond DER는 저자 사전학습이 없는 로컬 모델로서 음성 센서 결과를 해석하는 대조에만 썼다. Community-1은 추가 참조 시스템이며, 정규 diarization의 unknown-count 출력을 사용했다. [감사 판정](../00_inventory/qualified_scope.csv) · [체크포인트](../00_inventory/checkpoints.csv) · [데이터·실험 목록](../00_inventory/design.md)

실회의 결과는 모두 탐색적이다. 같은 회의의 여러 어레이를 서로 독립인 표본으로 합치지 않았다. 전 회의의 정답·추정 활동 교집합을 최대화하는 일대일 ID 매핑은 평가 전용이다. 검출은 UEM(채점 시간) 내에서 매핑된 활동이 참조 발화의 50% 이상일 때로 정했고, 5% 미만을 심각한 누락으로 별도 채점했다. 동시 발화 수는 해당 발화 구간에서의 최고값, overlap은 다른 참조 화자가 발화한 시간 비율이다. 비율의 분자와 분모를 함께 회의 또는 부모 세션 단위로 2,000회 재표집했다. PATSE는 방 단위로 짝지었다. 구간은 탐색적 95% 백분위 구간이며 다중비교 보정이나 미관측 환경의 성능 보장은 포함하지 않는다. 원자료·고정 규칙·각 그림의 정확한 분모는 함께 보관했다. [원본 파일 인덱스](../00_inventory/source_index.csv) · [재현 방법](../reproduction/README.md)

## Six baselines on the same meeting turns

[Fig. 1 · 6개 모델의 핵심 지표](../figures_main/01_six_baselines.pdf)는 네 패널에 공통 조건을 명시했다. LibriCSS 18개 클립에서 MCA는 틀렸던 전사 15개를 정확히 복구했지만 미배정 출력 등의 삽입까지 채점한 cpWER은 118.6%였다(원음 61.1%). 같은 평가 규칙의 NOTSOFAR 18개 클립에서는 61.8%에서 54.1%로 낮아졌다. 별도 NOTSOFAR 93회의·45,185.05 참조 화자-초에서 DER은 Community-1 27.2%, 로컬 MCA 42.3%, 로컬 Beyond DER 67.9%였다. PATSE 패널은 실제 제공된 목표 방위, PhaseCoder 패널은 RSL2019의 측정 방위와 기존 signed 좌표 규약을 사용한다. [전사 분모·삽입 포함](../tables/core_transcription.csv) · [회의별 DER](../01_failure_landscape/core_der_by_meeting.csv.gz) · [거리별 정위 결과](../tables/core_localization.csv)

18개 NOTSOFAR 클립의 61개 참조 발화를 녹음 ID·발화 ID·샘플 시각으로 연결했다. 같은 ASR 평가에서 기존 오답 55개 중 세 분리기 중 하나라도 정확한 전사를 낸 발화는 **11개**였다. SpatialNet은 2개를 복구하고 기존 정답 1개를 잃었다. 로컬 MCA는 10개를 복구하고 1개를 잃었고, ArrayDPS는 2개를 복구하고 기존 정답 6개 전부를 잃었다. 기존 분석의 12개 복구는 마이크 1 단독 행동까지 포함한 합집합이다. 해석 단위는 선택된 발화이며 61개 중 43개는 클립이 참조 발화 경계를 잘랐다. [Table 1 · 여섯 모델](../tables/six_baselines.pdf) · [Fig. S6 · 직접 비교](../figures_supplementary/S6_model_comparison.pdf)

MCA가 복구한 10개에 회의 전체에서 일관된 화자 ID와 절반 이상의 활동 커버리지를 함께 요구하면 6개가 남는다. 해당 클립에서 미배정 출력의 추가 단어까지 배제하면 4개다. 이 4개도 동시 화자의 모든 단어를 보존했다는 보장은 없다. 고정된 Beyond DER 로컬 활동 트랙은 61개 중 26개를 절반 이상 포착했다. PhaseCoder에는 발화 키가 같은 신원 시험 33개가 있지만 실제 특징 창 전체가 클립 안에 있는 12개에서만 비교할 수 있다. 이 중 8개에서 ID가 맞았다. PATSE에 필요한 실제 타깃 방위는 확보되지 않았다. 이 자료에서 판별해야 할 빈틈은 **누구의 발화가 추가됐으며 그때 기존 화자 출력이 보존됐는지 동시에 확인하는 것**이다. 여섯 모델 전체의 우열을 나타내는 단일 점수는 정의되지 않는다. [시간·출력·ID 연결 원자료](../05_model_complementarity/model_evidence_by_turn.csv.gz) · [모델 자격과 감사 범위](../00_inventory/qualified_scope.csv)

## Observation 1 — An occupied output slot is a poor proxy for recoverable speaker activity.

**Question and setup.** 발화가 누락된 시점에 시스템이 조용했는가, 아니면 다른 사람이 슬롯을 쓰고 있었는가? 네 회의·17개 회의-화자·610개 유단어 발화에 대해 MCA 활동 ID를 단어 채점까지 고정했다. 발화당 처음 실패한 단계 하나에 귀속했다. 전체 활동 시간이 부족한 1개, 수적으로 슬롯이 모자란 상태가 미포착 시간의 절반을 넘는 65개, 나머지 배정 불일치 57개, 충분히 포착했으나 단어 오류가 있는 294개, 활동·전사 모두 정확한 193개였다. 417개 종단 실패 중 70.5% [66.1, 77.8]는 활동 단계를 통과했다. 활동을 충분히 포착한 487개 안에서의 정확 전사율은 39.6%다. 음성 분리와 인식기 중 어느 쪽이 294개의 원인인지는 이 조인만으로 식별할 수 없다. [Fig. S4](../figures_supplementary/S4_failure_landscape.pdf) · [단계 전이](../tables/stage_changes.csv) · [조건부 분모](../tables/conditional_landscape.csv)

**Evidence and interpretation.** 추정 RTTM을 고정하고 분리 음성만 바꾸면 정확 전사 79개를 얻고 13개를 잃는다. 그중 원래부터 커버되던 트랙에서 78개를 얻고 11개를 잃었다. 이는 새로운 트랙을 생성하지 않는 경로에서 생긴 전사 개선이다. 더 넓은 93회의에서 Community-1의 9,000개 미포착 중 순수 시간 부족이 225개, 이미 올바르게 포착한 다른 화자를 유지할 때 슬롯 시간이 부족한 경우가 4,146개, 이론적으로 재배정할 시간이 충분한 경우가 4,629개였다. MCA는 각 170, 8,354, 3,244개였다. 5% 미만의 심각한 누락으로 제한해도 보호 후 사용 가능한 시간 비율은 각각 49.0%, 26.0%다. 한편 회의 전체에서 매핑할 ID 자체가 없었던 발화는 각 1,126개와 3,101개였다. 추가 동시 **활동량**과 신규 **영구 ID**의 수는 서로 다른 측정치다. [시간 수용량 원자료](../06_recoverability/temporal_capacity.csv.gz) · [보호 조건별 상한](../tables/protected_capacity.csv)

**Alternative and design implication.** 전 회의 매핑은 ID 교환·단편화에도 불이익을 준다. 시간상 여유가 계산된 경우에도 실제 음성이 어느 슬롯에 들어있는지는 미정이다. 반대로 수용량이 모자라는 경우에는 기존에 맞은 화자를 유지하면서 단순히 활동 라벨만 교체해 회복할 수 없다. 누락 탐색기는 발화 중인 시간도 검사해야 하며, 회복률의 분모에 기존 화자 피해와 소유권 검증을 포함해야 한다.

## Observation 2 — Low-participation speakers lose coverage even within comparable turns.

**Question and setup.** 적게 말하는 화자가 짧거나 겹친 말을 많이 해서만 손실이 커지는가? 전체 회의 내 합집합 발화시간으로 각 화자의 순위를 정했다. 동일한 회의 × 4개 길이 구간 × 4개 중첩 구간 안에서 하위·상위 사분위가 모두 있는 772개 셀에 각 셀의 두 집단 발화 수로 가중했다. 동일 입력·시간·정답의 두 시스템을 비교했다. [Fig. S5](../figures_supplementary/S5_speaker_coverage.pdf) · [귀환 시점·매크로 평균](../02_speaker_coverage/strata.csv)

**Evidence.** Community-1에서 Q1 누락률 55.8% 대 Q4 26.7%였다. 회의·길이·중첩 보정 후 차이는 +19.0%p였다. MCA에서 보정 후 +11.5%p였다. 방을 재표집해도 각각 [14.1, 24.4] 및 [4.4, 18.9]%p였고, 어느 한 방을 제외해도 두 차이의 점추정치는 양수였다. Community-1의 시간 가중 화자 recall 76.2%가 화자별 균등 평균에서는 73.7%였다. MCA는 64.4%와 62.6%였다. 별도 LibriCSS에서 같은 7마이크 고정 행동은 최하 참여 사분위의 심각한 누락 135건 중 39건만 회복했다. 최상 사분위는 25건 중 17건이었다. 누락이 많은 집단과 같은 행동의 성공률이 높은 집단을 구분해야 한다. [통제 대조](../02_speaker_coverage/controlled.csv) · [방 민감도](../tables/room_sensitivity.csv) · [고정 행동의 사분위별 결과](../tables/coverage_and_compute.csv)

**Alternative, limitation and requirement.** 전 회의의 발화시간 순위는 평가용이다. 온라인 입력으로 제공하면 미래가 유입된다. 측정된 크기에는 마이크 거리, 발성 크기, 순위 산정에 현재 발화가 기여하는 효과, 등록 품질과 구간 내부 차이도 남는다. 자연회의 한 코퍼스의 격차로 인과를 주장하지 않는다. 향후 실험은 평균뿐 아니라 화자별 커버리지, 하위 화자의 위험 대비 실제 복구율, 추가 처리당 기존 화자 손실을 함께 보고해야 한다.

## Observation 3 — Target access changes the recovery ceiling, while mandatory reprocessing can destroy correct words.

**Question and setup.** 같은 발화에서 정답 시간만 주거나 의도한 음원을 직접 들려주면 얼마나 바뀌는가? 회의당 충분히 포착된 8개와 미포착 8개를 전사 결과를 보지 않고 해시 순위로 뽑았다. 64개 발화 모두에서 마이크 0, 전체 네 MCA 스트림, 해당 화자의 착용 마이크를 GT 경계로 잘랐다. 원래 피크 정규화 PCM writer와 고정 organizer Whisper Large-v3로 384개 입력을 평가했다. 기존 경로는 추정 RTTM에서 나온 회의 단어 정렬이다. 정답 크롭은 경계와 인식기 문맥까지 바꾸므로 순수한 경계 인과 효과로 해석할 수 없다. [Fig. S7](../figures_supplementary/S7_target_access.pdf) · [원 음원·샘플 범위·전사](../06_recoverability/target_probe.csv.gz)

**Evidence.** 추정 경로, 정답 경계 마이크 0, 정답 경계의 매핑된 MCA 스트림, GT 전사로 최선의 MCA 스트림을 고른 경우, 착용 마이크에서 각각 **16, 23, 30, 36, 51/64**가 정확했다. 기존 결과를 유지할 수도 있는 사후 선택 상한은 16→31→40→53이다. 미포착 32개에서는 0→11→17→29였다. 이 중 2단어 이상이고 동시 타 화자와 동일한 전사가 없는 14개에서도 0→4→6→12다. 모든 발화를 정답 경계 마이크 0으로 교체하면 15개를 얻고 8개를 잃었다. 착용 마이크조차 기존 정답 1개를 잃었다. 네 회의뿐인 균형 표본에서 얻은 결과로 자연회의 발생률을 추정하지 않는다. [짝지은 진단](../tables/timing_target.csv) · [짧고 구분이 어려운 문구 제외](../tables/probe_phrase_sensitivity.csv)

**Complementarity and alternative.** 동일 36개 크롭의 Word-ASR 비교에서 LibriCSS의 원래 오답 33개 중 하나 이상의 행동이 16개를 복구했다. MCA 단독이 15개였다. NOTSOFAR는 55개 중 12개, MCA 단독 10개였다. ArrayDPS는 두 데이터셋에서 각각 1개·2개를 복구하면서 기존 정답 3개·6개를 훼손했다. LibriCSS/NOTSOFAR의 MCA 복구 수 15/10은 원 녹음의 ID와 활동 커버리지를 요구하면 12/6, 해당 크롭의 추가 미배정 단어까지 없어야 하면 3/4로 줄었다. 범위가 참조 발화를 자른 NOTSOFAR 43개를 제외하면 MCA는 원래 오답 15개 중 3개를 복구했다. 다른 코퍼스에서 발생률이 다르므로 결과를 합산해 하나의 WER로 만들지 않았다. 두 그룹에서 원래 맞은 발화는 각각 3개와 6개뿐이다. 착용 마이크에도 누화가 있고, 흔한 짧은 단어의 일치만으로 화자 신원은 확정되지 않는다. [Fig. S6](../figures_supplementary/S6_model_comparison.pdf) · [독자적 기여와 피해](../tables/complementarity.csv) · [범위 민감도](../tables/crop_boundary_sensitivity.csv) · [실제 시간축 사례](../figures_supplementary/S4_failure_landscape.pdf)

**전사가 맞은 발화의 귀속.** 로컬 MCA가 마이크 0에서 틀렸던 전사를 복구한 뒤, 같은 화자 트랙을 유지했는지와 미배정 스트림에서 추가 단어가 나왔는지를 차례로 확인했다. 해당 발화 수는 LibriCSS 15→12→3, NOTSOFAR 10→6→4였다. 별도 4회의의 추정 경계를 고정하면 분리 후 전사가 정확해진 비율은 충분히 검출된 화자에서 78/361(21.6%), 놓친 화자에서 1/120(0.8%)였다. [Fig. S9](../figures_supplementary/S9_attributed_recovery.pdf) · [분모와 신뢰구간](../tables/attributed_recovery.csv)

**같은 시간에 타 화자도 손상됐는가?** 별도 4회의 610개 발화에서 MCA 분리로 정확해진 79개를 모든 동시 발화와 대조했다. 70개에 다른 사람이 말했고, 그 상대의 전사가 원래 정확했던 경우는 9개였다. 그중 1개에서 상대의 정답이 사라졌다. MTG_32319의 159.64–160.22초에 Chris의 긴 발화가 정확해지는 동시에 Sally의 “yeah”가 “yep”으로 바뀌었다. 최소 중첩을 100 ms 또는 250 ms로 두어도 이 사례와 분모는 같았다. 적절한 비교 대상이 9개뿐이어서 동시 화자 훼손의 모집단 빈도나 트랙 경쟁의 인과 효과는 추정하기 어렵다. [동시 발화 쌍 원자료](../06_recoverability/overlapping_turn_outcomes.csv.gz) · [분모와 시간 민감도](../tables/overlapping_turn_outcomes.csv)

**Design implication.** 온라인 결과로 인정하려면 정답 없이 행동을 선택하고, 같은 화자에게 해당 단어를 돌려주며, 다른 화자 활동·전사도 동시에 보존해야 한다. 서로 다른 발화에서 서로 양립할 수 없는 출력을 고른 per-turn oracle은 실행 가능한 회의 출력의 상한이다.

## Observation 4 — Spatial gains depend on the target and geometry, while changing microphone subsets offers little additional coverage here.

**Question and setup.** 동일 타깃을 두고 간섭자만 움직였을 때의 효과와, 실제 한 어레이 내에서 채널 수 또는 배치를 바꿨을 때의 효과를 각각 측정했다. 전자는 공간 분리이고 후자는 등록된 화자의 활동 복구다. [Fig. S1](../figures_supplementary/S1_spatial_evidence.pdf) · [Fig. S2](../figures_supplementary/S2_microphone_budget.pdf)

**Evidence.** 여섯 모의 방에서 고정 타깃의 PATSE 개선은 15°에서 −0.11 dB, 120°에서 +4.88 dB였다. 방 내 짝차이는 **+5.00 dB [3.88, 6.15]**이고, 120°→180° 차이는 +0.20 dB [−0.28, 0.66]였다. LibriCSS의 참조 경계에서 SpatialNet은 WER를 26.45%에서 22.38%로 낮췄다. 공간 처리의 WER 감소는 비중첩 +2.20%p에서 75–100% 중첩 +6.56%p였다. 이는 원음 대 전체 분리기 효과이며 공간 특징만의 인과 기여는 아니다. 129개 실회의에서 등록이 허용된 PhaseCoder의 신원 probe는 전체 12,778발화에서 52.52%, IPD는 53.21%였다. 짝차이 −0.69%p [−1.53, +0.25]. 이 신원 probe로 실제 방위 정확도를 측정할 수 없다. 기존 외부 RSL의 방위 bin 원자료에서는 signed convention·공통 gain으로 ±10° 성공 9,461/12,220이었다. 좌표 부호는 이전 LOCATA 평가 노출 후 개발 자료에서 고정했다. [각도 짝차이](../tables/paired_angle_effects.csv) · [공간 probe](../tables/phase_probe.csv) · [외부 물리 평가 복원](../tables/phase_azimuth.csv)

**같은 혼합음에서 타깃만 바꿨을 때.** PATSE 출력이 두 방향 모두에서 해당 화자의 참조 음성과 더 유사한 방은 0°에서 0/6, 15°에서 3/6, 30°에서 5/6이었다. 측정한 45° 이상 각도에서는 여섯 방 모두 성공했다. 0°는 두 질의 입력이 같은 대조군이다. 별도의 LibriCSS에서 SpatialNet은 비중첩보다 75% 초과 중첩 구간에서 원음 대비 WER을 4.36%p 더 낮췄지만(부모 세션 짝지은 95% 구간 1.65–8.20), 높은 중첩 구간의 처리 후 WER은 71.29%였다. [Fig. S8](../figures_supplementary/S8_spatial_conditions.pdf) · [방별 결과](../tables/patse_paired_queries.csv) · [중첩 구간별 원점수](../tables/spatialnet_paired_wer.csv)

**Systems counterexample.** 같은 물리 어레이와 화자 매핑에서 2·4·7채널 활동이 적절했던 발화는 1,264·4,189·4,293/4,479개였다. 절반 커버리지에서 2 또는 4채널만 성공하고 7채널은 실패한 발화는 0개였다. 연속 커버리지에서는 4채널이 276개 발화에서 더 높았고 그중 7개에서 5%p 넘게 높았다. 기준을 90%로 올리면 4채널만 성공한 17개와 7채널만 성공한 393개가 생겼다. 9개 OV30 녹음의 새 4채널 실험에서는 기존 배치와 넓은 두 배치가 792·790·789/873개를 포착했다. 넓은 첫 배치만 성공한 4개와 기존 배치만 성공한 6개가 서로 달랐으나, 7채널의 818개를 넘지 못했다. 전통 공간 후처리의 추가 RTF는 2/4/7마이크에서 .044/.069/.093이었다. 수음 배열이 다른 일반 모델의 결과로 확대할 수 없다. 감소한 실행 시간은 측정했지만 단말 소비전력·FLOPs는 N/A다. [짝지은 배치 대조](../tables/paired_layouts.csv) · [실측 RTF](../tables/channel_rtf.csv)

**Objective and limitation.** 절반 예산에서 회복 **건수**를 우선하면 동적 oracle은 137개 회복·8개 훼손, 고정 7채널에 oracle 실행 여부를 결합하면 129·0이다. 순회복을 직접 최적화하면 각각 **134·0 대 129·0**이다. 전 예산에서 두 최적 정책은 150·1로 같았다. 무조건 7채널을 쓰면 150·7이다. 동적 선택에는 같은 순회복을 더 적은 비용으로 달성하는 이점도 있다. 전 예산에서 동적/고정 7채널의 사후 구매 비용은 2,188/2,495초였다. 절반 예산의 실제 low-margin 단일 채널 구성 정책은 순회복 100개로 입력 목록 순서의 7채널 정책의 27개를 넘었다. 이 차이는 어느 **회의**를 처리하느냐의 효과도 포함한다. 현 근거로 화자별 동적 스케줄러를 정당화하기 어렵다. [최적화 목적 검산](../07_compute_tradeoff/optimizer_recheck.csv) · [다른 정책과 비용](../07_compute_tradeoff/channel_policies.csv)

**같은 녹음 구성과 비용에서의 대조.** 고정 7마이크로 26개 녹음에 같은 예산을 썼을 때, 입력 순서는 순복구 27개, 군집 구분이 어려운 녹음 우선은 100개였다. 26개를 무작위로 뽑으면 중앙값 69개, 후자와 동일한 여섯 중첩 조건별 녹음 수를 고정하면 92개였다. 조건을 맞춘 비용 충족 무작위 계획 9,990개의 중앙 95% 범위는 77–104개로 관측값 100개를 포함한다. 이 차이를 화자별 스케줄러 자체의 효과라고 확정할 근거는 부족하다. [Fig. S3](../figures_supplementary/S3_which_recordings.pdf) · [추출 규칙과 비용](../07_compute_tradeoff/figure.md) · [재표집 결과](../tables/budget_order_controls.csv)

## Negative results and scope of the six-model evidence

- 로컬 Beyond DER는 NOTSOFAR 시험 129회의 모두 6명을 방출했다. MCoRec 명부 67개에서 5명 58회·4명 9회로, 명부 수와 일치한 경우는 12개였다. 저자 가중치·학습 조건 부재와 평가 명부의 의미가 이 진단을 제한한다. 핵심 화자 격차는 별도 Community-1과 MCA에서 직접 측정했다. WOLF의 공간량과 ArrayDPS의 분리 품질 역시 각자의 단위로만 표시했다. ArrayDPS는 분리 참조가 있는 3개 장면의 6개 음원 모두에서 +1.99~+15.87 dB의 SI-SDR 개선이 있었다. 결과는 matched 실회의의 음질·ASR 오류를 개별 원인으로 식별하지 못한다. [세 모델의 보조 대조](../tables/six_baselines.pdf)
- 이전 SCOPE의 확인 가능한 actionable 양성 20개에서 음향+공간 모드와 그 LLM 추가 모드는 각각 7개를 탐지했다. 29개 귀환 가능 사례에서 ID 유지 26개가 공간 재배정 21개, 음향·공간 결합 22개보다 많았다. 93회의 분석에서도 누락률은 5–30초 공백에서 30초 이상보다 높았다. 장기 침묵 시간만으로 ID 교체를 촉발할 근거는 약하다. [이벤트별 원자료 재집계](../tables/counterexamples.csv) · [귀환 시간 분포](../02_speaker_coverage/strata.csv)
- 이전 Auxiliary Verification의 고정 임계값을 적용한 452개 LibriCSS 시험 후보 중 확인 가능한 DISTINCT 159개에서 음향→결합 수용은 119→137로 늘었지만, LEAKAGE 49개의 오수용도 8→12였다. 나머지 244개가 미확정이다. 별도 NOTSOFAR 과거 95개 중 누출 3개, 미확정 92개이며 결합 수용 43개는 모두 미확정에 속한다. 검증기를 범용 신원 결정기로 채택할 근거가 없다. [원 후보의 재집계](../tables/counterexamples.csv)
- 36개 matched crop에서 모델별 면허 조건은 다르다. PATSE에는 타깃 DOA가 없어 이 비교에 넣을 수 없다. PhaseCoder는 파형을 출력하지 않으며 Beyond DER는 활동을 예측한다. 같은 원음과 ASR에 대한 비교라도 ArrayDPS는 3마이크·주어진 K, MCA와 SpatialNet은 7마이크를 이용한다. 신원 oracle, transcript oracle, 처리 단위, 데이터 경계의 차이는 수치 차이의 대안 설명으로 남는다.

## Research decision

| 방향 | 판정 | 해당 근거와 다음 판단 조건 |
|---|---|---|
| A · Coverage-aware discovery | **주 연구 문제로 GO** | 이미 활동 중인 시간에 가려진 동시 발화, 반복되는 화자 커버리지 격차, 기존 출력을 지키며 회복할 수 있는 시간의 상한이 함께 관측됐다. 미노출 방에서 GT 없는 탐색으로 귀속 확인된 발화를 늘리는지는 미검증이다. |
| B · Spatially adaptive processing | 조건부 | 타깃 방향이 정확한 통제 실험에서 큰 각도 효과가 있다. 회의 중 타깃 방향을 알아내거나, 마이크 부분집합 교체가 7채널의 누락을 복구한다는 증거는 부족하다. |
| C · Speaker-aware compute allocation | 보류 | 저참여 화자는 위험이 높지만 그 화자의 누락에 같은 고정 행동이 잘 듣지 않았다. 현재의 실제 예산 실험은 녹음 단위이며 화자별 연산 정책을 검증하지 않았다. |
| D · Identity continuity | 단독 방향 보류 | 관찰된 복귀 하위집합에서 기존 ID 유지가 재배정보다 정확했다. 움직임 정답과 더 긴 미노출 추적이 필요하다. |
| E · Recovery under damage risk | **주 문제의 필수 성공 조건** | 정보 특권에 따라 복구·훼손이 모두 바뀌며 독립 화자 활동·ID·단어의 증거를 순차 요구하면 공칭 복구 수가 크게 줄었다. 독립 알고리즘의 우수성은 미검증이다. |

문제의 신규성은 단순 feature fusion이나 모델 선택에 있지 않다. 현재 자료가 요구하는 것은 동시 활동의 증거, 화자 귀속, 보호할 기존 출력을 구분해서 평가할 수 있는 메커니즘이다. 미노출 환경에서의 실현 가능성과 선행 시스템 대비 차별성은 후속 검증 대상으로 남긴다. [Paper motivation](paper_motivation.md) · [Figure collection](figure_guide.md)
