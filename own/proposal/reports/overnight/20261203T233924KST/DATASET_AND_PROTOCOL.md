# 데이터와 평가 규약

마감 결과 · 2026-12-04 09:01 KST · 20261203T233924KST

## 모집단과 실제 표본

| split | version | annotated_meetings | present_arrays | evaluated_meetings | targets |
| --- | --- | --- | --- | --- | --- |
| dev_set | 240825.1_dev1 | 36 | 4 | 4 | 147 |
| eval_set | 240825.1_eval_full_with_GT | 129 | 129 | 34 | 616 |
| train_set | 240825.1_train | 72 | 9 | 9 | 139 |

| phase | meetings | available_recordings | recording_hours | annotated_span_hours | raw_aliases | roster_instances | selected_aliases | selected_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all transcribed | 237 | 142 | 14.67 | 23.82 | 26 | 1191 | 25 | 2252.52 |
| resident array | 142 | 142 | 14.67 | 14.27 | 25 | 659 | 25 | 2252.52 |
| controlled A | 47 | 47 | 4.80 | 4.68 | 25 | 201 | 25 | 2252.52 |

공식 메타데이터 237개의 녹음 길이 합은 24.477시간이다. 로컬 원거리 WAV 헤더가 있는 142개의 합은 14.666시간이며 해당 142개 모두에서 공식 길이와 헤더가 일치했다. 나머지 95개의 길이는 공식 메타데이터 값이다. 전사 경계의 시작–끝 범위는 별도 열이다. 공식 메타데이터 출처 474개(회의·장치)를 대조했고 누락된 작은 JSON 총 328,338바이트는 고정 revision의 Git blob OID를 확인해 추가했다. 전체에서 65/237회, A에서는 19/47회가 #NaturalMeeting 태그를 갖는다. 나머지에는 걷기·백채널 등 지정 상황이 포함된다. 26개 익명 이름, 1,191개의 회의별 참가자 인스턴스, 902개 평가에서 발언한 138개 회의별 화자를 구분한다. 평가 회의 전체 roster는 201개 인스턴스다. 데이터 카드와 배열 구현을 확인했다. [NOTSOFAR 기록](https://huggingface.co/datasets/microsoft/NOTSOFAR/blob/ba8fd0f034ce185fe4d24f47e53b4b8194795f07/README.md) · [마이크 좌표](https://github.com/microsoft/NOTSOFAR1-Challenge/blob/6f58e08b008f7530ba4141f0aeb02447c70b6fd7/utils/mic_array_model.py)

## 원본에서 902개까지

| stage | meetings | meeting_speakers | utterances | speech_seconds |
| --- | --- | --- | --- | --- |
| raw | 237 | 1191 | 58428 | 115970.04 |
| valid_text_time | 237 | 1191 | 56961 | 114981.02 |
| no_intersection | 235 | 940 | 6569 | 16569.34 |
| meeting_has_three_each | 49 | 209 | 2623 | 6925.92 |
| post_enrollment | 47 | 138 | 902 | 2252.52 |
| audio_present | 47 | 138 | 902 | 2252.52 |

| exclusion_reason | utterances | seconds |
| --- | --- | --- |
| before_last_enrollment_end | 1094 | 2907.04 |
| empty_or_backchannel_only | 1467 | 989.02 |
| enrollment | 627 | 1766.37 |
| intersecting_segment | 50392 | 98411.68 |
| meeting_roster_or_reference_shortage | 3946 | 9643.42 |
| selected | 902 | 2252.52 |

분자·분모의 시간은 주석 발화 길이의 합이다. 중첩에서 화자-초는 벽시간보다 커질 수 있다. 원본 JSON 순번으로 발화 ID를 복원했다. 빈 문자열 및 백채널 태그 단독 전사를 제거하고, 유효 발화 중 하나라도 교차하는 구간은 같은 화자의 교차까지 포함해서 제외했다. 별도 최소 길이 필터는 없다. 모든 참가자에게 선행 예시 3개가 있어야 하며 마지막 등록이 끝난 뒤 시작한 발화만 남겼다. 등록 가능한 49개 회의에서 627개를 등록했고, 표적이 남은 47개 회의의 등록은 총 603개다.

평가 회의 내부의 낮은 발언빈도 사분위에서는 53명 중 36명(67.9%), 높은 사분위에서는 49명 중 40명(81.6%)에게 표적이 남았다. 전체 237회의 사분위 순위는 다르다. 화자 소외의 인과 효과를 이 단면 자료에서 추정할 수 없다. 에너지는 음성이 주석되지 않은 프레임을 배경으로 사용한 오프라인 SNR 추정치다. 선택 밖 발화의 등록 모호성은 등록 프로필이 정의된 경우에만 의미가 있다. v2 master에는 분리한 이진 proxy, 연속 엔트로피, 점수 정의 가능 여부와 공식 상황 태그를 저장한다. [화자별 선택률](/home/yereum/proj/multi-speaker/own/proposal/experiments/E01_dataset_audit/results/20261203T233924KST/speaker_selection_quartiles.csv) · [전체–선정 분포](/home/yereum/proj/multi-speaker/own/proposal/experiments/E01_dataset_audit/results/20261203T233924KST/distribution.csv)

| 규약 | 모집단과 입력 | 평가 해석 |
|---|---|---|
| A | 세 split의 기존 902개·47회의 정답 구간/전사, 화자당 선행 세 예시 | 제안서의 controlled 비교 |
| B | 공식 eval 전체 129개 회의에 같은 규칙을 재적용해 34개·616개 | A에 포함된 공식 평가 표본 |
| C | 같은 공식 split, 화자마다 앞선 깨끗한 예시 한 개, 62개·1,272개 | B와 같은 616개, 추가 656개를 별도 비교 |
| D | 47개 녹음에서 등록 끝부터 녹음 끝까지, 실제 겹침과 비음성 포함 | 검출·ASR·귀속의 end-to-end 시간 평가 |

## 입력 분리와 평가

[연속 점수·공식 메타데이터를 추가한 58,428행 master](/home/yereum/proj/multi-speaker/own/proposal/common/manifests/20261203T233924KST/master_evaluation_only_v2.csv)와 [원 추출 재구성 master](/home/yereum/proj/multi-speaker/own/proposal/common/manifests/20261203T233924KST/master_evaluation_only.csv)에는 GT·제외 사유가 있다. L 추론 파일에는 불투명 키, 전사와 선행 무라벨 문맥, S/V 추론 파일에는 불투명 녹음·발화 키와 시각을 담았다. 등록 단계에서만 후보 문자를 준다. 음파는 장치 공통 경로 resolver에서 읽는다. 실제 개인 이름·GT·취약 조건을 추론 입력으로 쓰지 않았다. E03의 truth-injected 후보와 E12의 oracle 전사·구간은 명시적인 진단 조건이다. [추론 manifest와 평가 키](/home/yereum/proj/multi-speaker/own/proposal/common/manifests/20261203T233924KST)

Qwen 30B와 Astra, Spatial, Acoustic 순서로 표시한다. Spatial은 mc_plaza_0의 중심 1개와 4.25 cm 반경 링 6개 및 등록 DOA를 사용한다. Acoustic은 채널 0과 정규화한 192차원 ECAPA 중심벡터를 사용한다. 텍스트 민감도는 sentence-transformers/all-MiniLM-L6-v2와 sentence-transformers/all-mpnet-base-v2로 계산했다. 256토큰 내 인과 문맥에서 표적 토큰을 mean-pool 후 정규화한다. 등록 예시의 개별 cosine 두 개를 평균한다. [원 모델별 경로와 옵션](/home/yereum/proj/multi-speaker/own/proposal/experiments/E00_baseline_audit/results/20261203T233924KST/baseline_audit_report.md)

고정 ID SAE는 오류 발화 수/평가 발화 수다. 잘못된 출력도 오류다. DER은 collar 0으로 시간 가중하며 A에서는 주어진 비중첩 구간, D에서는 전체 UEM과 중첩을 채점한다. 회의와 subset별 최적 매핑, 전체 회의 매핑을 유지하는 조건별 DER, 등록 ID 시간 오류를 각각 저장했다. cpWER은 화자별 연결 단어열의 최소 편집 비용 순열이다. A는 정답 전사 재배정, D는 실제 ASR 또는 표기된 oracle 조건이다. 95% CI는 회의를 함께 재표집한다(시드 20261203, 일반적으로 10,000회). AUROC/AP는 1,200회, UMA는 원발화 단위 표집이다. 재생 횟수는 독립 회의 수에 더하지 않는다.

AMI는 수동 주석 1.6.2와 Edinburgh 8채널 Array1의 순서·10 cm 반경을 사용한다. 완전 배열은 ES2004a와 ES2008a에서 확보했다. 다른 AMI 및 ICSI 원거리 단일 채널의 음성·언어 분모는 별도다. WOLF 6의 공식 수동 활동 주석은 8인·1분이며 단어 전사가 없다. 배포 문서의 시간 범위와 MLF 숫자가 80초 달라 독립 헤드셋 두 그룹에서 두 시계를 대조했다. 33개 수동 구간 중 무교차 10개를 확인했다. 수동 주석만으로 선행 3-shot 평가 표적은 0개다. 별도로 과거 헤드셋 추정 등록을 만든 WOLF 실험은 이 10개에 한정한다. [AMI 녹음실](https://groups.inf.ed.ac.uk/ami/corpus/meetingrooms.shtml) · [AMI 배포](https://groups.inf.ed.ac.uk/ami/download/) · [WOLF 배포](https://www.idiap.ch/en/dataset/wolf) · [WOLF 주석 원 논문](https://publications.idiap.ch/index.php/publications/show/1914)

## 재현

저장소 루트에서 `python common/utils/reproduce.py E07`로 원 예측에서 오류표를 재계산한다. 각 실험 README는 사용 환경, 선행 산출물과 실행 명령을 제공한다. 자료·체크포인트는 로컬 캐시를 참조한다. 밤샘 실행의 환경·해시, 자원 제약과 재부팅 후 검증 기록을 보존했다. [환경과 SHA-256](/home/yereum/proj/multi-speaker/own/proposal/runs/20261203T233924KST/environment) · [실험 규약](/home/yereum/proj/multi-speaker/own/proposal/runs/20261203T233924KST/configs/plan.json)
