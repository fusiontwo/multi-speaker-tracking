# 사전 정의한 screening 평가 규칙

실험들은 탐색용이다. 현재 구간을 조정·진단에 사용했으므로 final test로 재사용하지 않는다. 데이터·화자·시드가 중첩된 합성 장면을 독립적인 자연 회의 표본으로 세지 않는다.

## 발화와 정답

- ICSI MRT의 텍스트가 있는 `Segment` 하나를 reference utterance로 사용한다. 비언어음만 있는 구간과 speaker ID가 없는 구간은 어휘 평가에서 제외한다. `<Uncertain>`은 표시를 보존하며 본 screening에는 포함한다.
- 자연 회의는 순서를 유지한 120초 구간이다. 경계에 걸친 reference 발화는 어휘 평가에서 제외한다. 현재 VAD/DER에도 같은 정답 목록을 사용하므로 경계에서 false alarm이 과대 추정될 수 있다. 이 한계는 모든 비교에 공통이며 publication scoring에는 UEM/경계 정답 보완이 필요하다.
- 소문자, 문장부호 제거, 밑줄 공백 치환. 숫자 구어화·filled-pause 동치 처리를 하지 않는다. 따라서 공식 CHiME/ICSI benchmark 점수와 직접 비교할 수 없다.
- ASR hypothesis word는 중심 시각이 reference interval ±100 ms에 있고 Hungarian으로 대응한 speaker가 같을 때만 할당한다. 복수 후보는 중심이 가까운 발화에 할당한다. 단어를 여러 reference에 중복 사용하지 않는다.
- 이 방식의 발화별 speaker-attributed WER은 **진단 지표**다. 대응되지 않은 hypothesis words가 발화별 분모에서 빠지므로 정식 전체 SA-WER/cpWER로 주장하지 않는다. 전체 cpWER는 별도 후속 평가 대상으로 남긴다.

## 누락과 성공

1. VAD miss: reference duration 중 predicted VAD와 겹치는 비율 <50%. 10 ms frame precision/recall/F1도 별도 계산한다.
2. Speaker inventory miss: 시간 중첩을 최대화하는 일대일 Hungarian assignment에서 대응 speaker가 없음. fragmentation을 보상하지 않으므로 predicted speaker 수와 함께 보고한다.
3. Empty transcript: 시간·화자 matching 후 hypothesis가 비어 있음. 이것만으로 VAD miss나 물리적인 음성 부재를 단정하지 않는다.
4. Transcription success: WER ≤0.20. 짧은 한 단어 발화는 정확히 맞아야 성공이다. WER는 1을 넘을 수 있다.
5. Recovery: baseline에서 위 성공 기준을 만족하지 못한 발화가 추가 action 후 만족함. Empty-transcript recovery와 전체 실패 recovery를 별도로 집계한다. 단어 일부 deletion rate도 별도 계산한다.

GSS 실행 단계는 0.2초 미만 candidate를 제외한다. 이 설계도 short-turn failure의 대안 원인이며, 신경망 고유의 한계로 주장하지 않는다. `speaker_inventory_recall`의 기본 버전은 시간 중첩이 있는 일대일 대응의 존재 여부이고, 추가 `inventory_recall_coverage50`은 해당 reference speaker의 활동 절반 이상을 커버해야 recall로 센다. 두 정의를 혼용하지 않는다.

DER/JER는 10 ms grid, collar 0, overlap 포함이다. overlap-aware diarizer를 구현한 것으로 주장하지 않는다. 현재 single-label clustering의 overlap 한계는 명시한다. 오류 taxonomy에서 근거가 부족한 attribution/separation/ASR 원인은 `ambiguous`로 유지한다. 관찰만으로 causal 분해를 완성했다고 하지 않는다.

## Oracle과 예산

- O1: 실패한 reference utterance의 정확한 시작·끝을 제공하고 ch0를 재인식. GT speaker conditioning 없음. ±150 ms padding.
- O2: O1에 모든 화자의 정답 활동을 제공한 GSS. transcript를 mask estimation에 제공하지 않는다.
- O3: 기존 결과를 포함해 ch0..3 local decoding과 oracle-speaker GSS 중 reference WER가 가장 낮은 결과를 선택. 유한 action 집합의 empirical upper bound이지 acoustic information의 이론적 상한이 아니다.
- O4: 주어진 총 추가 wall time에서 recovered utterance 개수를 최대화. 발화별 가장 저렴한 성공 action을 구한 뒤 비용순 선택하면 binary gain에 대해 정확한 해다. 총 WER 최적해는 아니다. O3 무제한 결과보다 O4의 성능이 낮을 수 있다.
- 실제 inference를 먼저 수행해 action table을 구축한 뒤 budget allocation을 재생한다. 모든 후보를 측정한 탐색 비용은 별도 기록하고 정책 예산에 감추지 않는다. O4는 미래 비용도 아는 offline Oracle이다.
- Oracle timing/action table로 비교한 confidence/random 정책은 **oracle candidate set에 조건화된 정책**이다. 이를 missed-speaker discovery를 포함한 deployable controller로 주장하지 않는다.
- time에는 lazy ASR iterator consumption, GSS context/masks/beamforming/transfer를 포함한다. 모델 다운로드·로드·별도 warm-up은 steady-state action 비용에서 제외하고 로그에 남긴다. 표본별 runtime은 단회 측정이며 hardware jitter 신뢰구간을 제공하지 않는다.

## 신호와 통계

SI-SDR는 Level A에서 동일 microphone-zero 시간축에 생성한 target source image를 기준으로만 계산한다. 실제 replay 및 실제 ICSI에는 clean microphone-domain reference가 없으므로 SI-SDR/STOI/PESQ를 보고하지 않는다. digital gain의 SI-SDR 불변성은 negative control이다.

paired comparison은 같은 scene·발화에 수행한다. 2,000회 scene bootstrap CI를 보고하되, 동일 회의의 두 구간은 독립 방·독립 화자가 아니다. meeting-cluster bootstrap을 추가 제공하고 둘 다 small-N임을 표시한다. micro/macro/worst speaker를 분리하며, 발화 수와 단어 수를 병기한다. 유효한 10명 자연 회의 구간 표본이나 다른 방 자료가 없으면 일반화 주장을 하지 않는다.
