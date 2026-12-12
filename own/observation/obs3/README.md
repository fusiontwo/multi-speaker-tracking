# 회의 화자 귀속에서 세 모달리티가 잃는 정보

동일한 NOTSOFAR-1 회의 구간에서 텍스트, 마이크 배열의 공간 정보, 단일 마이크의 음성을 각각 평가했다. 원인을 분리할 때는 한 입력을 고정하고 문맥 순서, 음원 배치, 상대 음량 또는 관측 길이를 바꿨다. 세 Figure의 근거와 수치 해석은 [실험 결과](RESULTS.md)에 정리했다.

| 실험 | 입력과 개입 | Figure |
| --- | --- | --- |
| Language-only | 익명 프로필과 현재 전사를 고정하고 직전 0·10·20개 발화를 제공. 같은 10개를 섞은 대조 포함 | [Contextual Ambiguity in Speaker Attribution](figures/fig1-language.pdf) |
| Spatial-only | 7채널 공간 추정과 등록 위치를 이용. 같은 음성 쌍에서 각도와 기준 마이크 SIR을 직교 조작 | [Spatial Discriminability under Speaker Interference](figures/fig2-spatial.pdf) |
| Acoustic-only | 채널 0을 고정하고 동일 원본의 길이와 간섭 세기를 변경. 연속 회의에는 DiariZen을 별도 적용 | [Degradation of Speaker Identity under Limited Acoustic Evidence](figures/fig3-acoustic.pdf) |

## 공통 평가 모집단

NOTSOFAR-1의 공개 주석 237개에서 회의 ID와 전사·시각 지문을 확인했다. 반복 기기 녹음은 회의당 `mc_plaza_0` 하나만 사용했다. 개발 모임과 언어 어댑터 학습 모임은 첫 실행 후 고정했다. 공식 eval 129개에서 A/B의 902·616 발화가 속한 회의, Protocol C의 음성 예측 회의, 기존 ASR·diarization 출력이 발견된 회의, 이번 첫 실행의 네 회의를 회의 ID로 제외했다. 이 과정에서 후보 회의 수는 129 → 67 → 26 → 25개로 줄었다. 남은 후보 25개 중 등록과 후속 평가가 가능한 15개 전부가 최종 평가 대상이다. 이력은 기기가 달라도 같은 회의로 취급한다. 최종 회의는 서로 다른 방 6곳에서 녹음됐고 참가자는 회의당 3–6명이다. 공식 시나리오에는 자연 대화 4개, 이동 4개, 중첩 토론 2개, 출입 2개, 순간 잡음 2개, 슬라이드 시청 1개가 포함된다. [공식 데이터](https://github.com/microsoft/NOTSOFAR1-Challenge) · [회의별 포함·제외 사유](manifests/meetings.jsonl) · [초기 코호트 이력](results/initial-cohort/README.md)

| 용도 | 회의 | 등록 종료 후 발화 | 단독 | 중첩 |
| --- | ---: | ---: | ---: | ---: |
| Qwen 어댑터 학습 | 10 | 322 | 27 | 295 |
| 모델·활성 임계값 선택 | 3 | 106 | 58 | 48 |
| 최종 평가 | 15 | 748 | 25 | 723 |

**등록 기준.** 세 모달리티 모두 같은 참가자별 과거 원본 발화 5개와 동일한 시간 구간을 받는다. 다른 화자의 주석 구간을 뺀 뒤 내부 단어가 남는 연속 구간만 허용했다. 2초 이상인 예시 5개를 모든 참가자에게 확보할 수 있는 회의를 우선했다. 남은 신규 후보에서는 이 조건으로 후속 발화가 있는 회의가 0개였다. 5개라는 조건을 유지하기 위해 최소 0.75초로 낮추고, 모든 화자의 5번째 예시가 확보된 시점까지 관측한 후보 중 2초 이상을 우선했다. 원본 발화 하나는 등록 예시 하나에만 쓰였다. 최종 등록 335개 중 251개가 2초 이상이며, 화자별 등록 길이 합의 중앙값은 15.67초였다. 67명 중 55명은 등록 음성이 총 10초 이상이었다. 이 기준을 만족하는 활성 화자만 포함된 구간의 결과도 공개했다. [등록 길이 민감도](results/enrollment-sensitivity.csv) 개발·학습에 사용한 회의에서는 기존 2초 조건을 충족했다. 길이 기준은 화자 수나 과거 인식 성능과 독립적으로 등록·후속 발화 수를 조사해 정했다. [고정 학습·개발 및 과거 평가 명단](development-cohort.json) · [등록 구간](manifests/enrollment.jsonl)

시간은 16 kHz 표본의 반열린 구간이다. 끝까지 관측된 과거 발화만 이력에 들어간다. 모든 등록이 끝난 뒤의 비어 있지 않은 발화 전체가 공통 평가 대상이다. 화자를 회의별 익명 문자로 치환하고 원문의 등록 참가자 이름을 가렸다. 배열 좌표는 공개 코드의 중앙 마이크와 반경 4.25 cm의 육각형 배치를 사용했다. 공개 코드에는 좌표 최종 확인이 남아 있다는 주석이 있다. 발화 시각별 실측 화자 방향은 제공되지 않으므로 회의에서의 공간 등록과 귀속은 예측 공간 분포만 사용한다. 합성 장면과 LOCATA에서는 방향 정답을 별도로 사용할 수 있다. [입력 manifest](manifests/targets.jsonl) · [정답과 사후 충돌 분류](manifests/scoring_key.jsonl) · [마이크 좌표의 원출처](https://github.com/microsoft/NOTSOFAR1-Challenge/blob/6f58e08b008f7530ba4141f0aeb02447c70b6fd7/utils/mic_array_model.py)

**판정 단위.** 단독 구간의 SAER는 잘못 귀속한 발화 수를 전체 단독 평가 발화 수로 나눈 백분율이다. 중첩 구간에서는 주어진 경계와 양의 시간만큼 겹치는 등록 화자 전체를 정답 집합으로 삼았다. 각 화자의 precision·recall과 집합 전체 일치율을 보존했다. 한 구간 안에서 짧게 발화한 사람도 정답에 포함된다. Figure 1의 전사별 원발화자 귀속은 중첩된 개별 원문이 제공되는 언어 진단이다. Figure 3 (c)는 같은 중첩 구간의 활성 집합 귀속이며, 언어 모델도 그 구간에 완전히 포함된 모든 단어를 시간순으로 합쳐 화자 태그 없이 받는다. 일반 diarization의 DER와는 평가 단위가 다르다. [발화별 집합 예측](results/active-set-predictions.jsonl) · [화자별 precision·recall 및 원시 건수](results/overlap-per-speaker.csv)

## EXP 1 · Language-only

Qwen3-30B-A3B-Instruct-2507와 Qwen3.6-35B-A3B를 텍스트 모드의 4비트 GGUF로 실행했다. 전용 비교군은 Qwen3-4B-Instruct-2507의 마지막 네 블록 Q/V에 rank 8 저랭크 어댑터를 학습했다. 익명 후보 ID에 대한 교차엔트로피로 322개 학습 발화를 한 번 순회했다. 직전 화자 및 과거 전이 빈도 비교군도 같은 문맥을 받았다. 모델별 모든 조건과 비교군의 원수를 공개한다. [Qwen3](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507) · [Qwen3.6](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) · [전체 언어 결과](results/language-metrics.csv)

표현 충돌은 회의 전체에서 대소문자·문장부호를 정규화한 같은 전사를 말한 사람 수로 분류했다. 이 값은 사후 분석에만 이용했다. 현재 입력·프로필을 고정한 상태에서 정답 태그가 붙은 과거 10개 발화를 같은 집합으로 섞거나 원래 순서로 제공했다. 20개까지 연장한 조건도 포함했다. Net recovery gain은 같은 발화에서 `현재만의 오류율 − 해당 문맥의 오류율`로 계산한 %p이다. 프롬프트 전체의 SHA-256이 같은 발화들을 모아 그룹별 전체 수에서 최빈 정답 수를 뺀 합으로 결정적 귀속기의 표본상 최소 오류 수를 구했다. 발화별 난수로 순서를 섞으면 다른 문자열이 생기므로 언어의 식별 하한은 실제 순서 조건에서 해석한다. [동일 입력 사례](results/language-collision-witnesses.csv) · [문맥별 하한](results/language-bounds.json)

전용 Qwen에서 정답·Whisper 전사와 정답·재귀 예측 이력의 2×2를 같은 발화에 비교했다. 추론 시 등록 전의 이력을 구성할 때도 그 시점까지 확보된 프로필만 사용했다. ASR은 채널 0의 정답 경계별로 로컬 faster-whisper-large-v3-turbo를 독립 디코딩했고, LLM은 생성된 문자열만 읽었다. [동일 발화 민감도 분석](results/language-asr-history.csv)

## EXP 2 · Spatial-only

LibriSpeech의 서로 다른 원본 2초 구간을 7×6×3 m 고정 방의 0–2차 영상 음원 RIR에 합성했다. 두 음원 거리는 1.5 m이고, 잡음 레벨은 기준 채널에서 고정 강한 화자 대비 35 dB SNR이다. 매 쌍에서 음성·잡음 실현·기준 방향과 거리·잔향을 고정했다. 두 화자의 상대 각도는 5°, 10°, 15°, 30°, 60°, 90°, 표적 SIR은 0, −6, −12, −18, −24 dB이다. 0 dB에서는 지정한 표적을 약한 화자로 표기한다. 4개 등록 후보 중 2명이 활성이다. 미리 선택한 방위 기준을 쌍마다 무작위화하고, 두 비활성 후보도 같은 각도차를 갖게 해 후보 간격만으로 활성 쌍을 고를 수 없게 했다. 기준 채널의 개별 잔향 신호 RMS로 혼합 후 SIR을 검증했다. [LibriSpeech](https://www.openslr.org/12/) · [쌍 명단](manifests/pairs.jsonl) · [각도·SIR·실제 이득](manifests/spatial_conditions.jsonl)

학습 120쌍, 개발 32쌍, 독립 테스트 200쌍으로 화자 집합을 분리했다. 원본 오디오 파일은 쌍 사이에서 재사용하지 않았다. 등록 파일은 별도이다. 테스트 6,000개 혼합음에 SRP-PHAT, 캘리브레이션된 RIR 공동 적합, 공개 Neural-SRP 다중 음원 추정기와 두 개의 학습된 방향 head를 적용했다. 두 head는 동결된 인코더 출력에 128차원 은닉층 및 5° 간격 방위 출력을 붙여 개발 BCE로 epoch를 골랐다. Neural-SRP는 GCC-PHAT 및 마이크 좌표를 받고, PhaseCoder는 공개된 크기·위상 및 좌표 입력으로 250 ms 임베딩을 산출한다. 모델은 방향에 대해서만 학습했고 화자 ID는 등록 위치에 대응시킨다. 공개 PhaseCoder의 단일 위치 출력은 단독 음원에서 별도 검사했다. 로컬 OCDBT 로더는 배포된 배열의 이름·형상·dtype을 확인한다. [Neural-SRP](https://github.com/egrinstein/neural_srp) · [PhaseCoder](https://github.com/google-deepmind/phasecoder) · [가중치와 해시](results/checkpoints.json)

각도 예측과 등록 후보를 일대일로 대응시키고 20°를 넘는 탐지를 보류했다. 통제 혼합음은 두 음원이 활성이라는 조건에서 최대 2개의 방향을 평가했다. 약한·강한 화자별 recall, 전체 활성 집합 일치, 오검출 수를 별도로 계산했다. 두 방향을 모두 20° 이내에서 일대일 대응할 수 없는 경우가 Figure 2 (c)의 위치 추정 실패다. 주파수별 정규화 복소 전달벡터 내적의 절댓값을 300–3,200 Hz에서 평균했다. 추가 검정에서는 각도×SIR의 30개 조건을 이미 알고 있는 모형에 300–1,000 Hz 및 2,000–3,200 Hz 유사도를 추가했다. 개발 쌍에서만 적합하고 테스트 쌍에서 log loss 차이를 계산했다. 별도의 대역 제한 개입은 30°·0 dB의 같은 200쌍에서 대역별로 각 음원과 잡음을 필터링한 뒤 기준 채널 SIR 및 혼합음 RMS를 원조건에 맞췄다. 광대역 학습 인코더에 대한 입력 변화 실험이다. 추가로 채널 0의 파형을 7개 입력에 똑같이 복제해 단일 채널 음성은 유지하고 채널 간 차이를 없앤 대조도 실행했다. UMA-16은 한 실측 재생의 좌석쌍별 결과, LOCATA는 추적과 VAD가 유효한 26개 benchmark2 녹음의 250 ms 창을 사용했다. 알려진 활성 수(1 또는 2)에 맞춰 가장 높은 방향 피크를 골라 추적 정답과 대조했다. [외부·원인 검정](results/mechanisms.csv) · [UMA-16 좌석쌍](results/uma-seat-pairs.csv) · [LOCATA](https://www.locata.lms.tf.fau.de/)

추가 공간 대조에서는 두 등록 후보를 정확히 같은 위치에 배치하고 30° 떨어진 간섭 화자를 고정했다. 각 원본 쌍에서 두 실제 후보가 번갈아 같은 RIR을 통해 0 dB로 발화한다. 등록·활성 방향의 정답이 완전히 같아도 두 정답 화자 집합은 다르다. 동일 조건에서 단일 채널 음성의 후보별 활성 점수와 동일 좌석의 두 후보 간 판별도 보존했다. [방향만 같은 쌍의 실제 파형 해시](results/spatial-coincident-oracle.jsonl) · [같은 파형의 음향 점수](results/spatial-coincident-acoustic.jsonl)

## EXP 3 · Acoustic-only

ECAPA-TDNN, WeSpeaker ResNet293-LM, 화자 검증에 미세조정된 WavLM-Large, ERes2NetV2를 고정 단일 채널의 등록·평가 음성에 적용했다. 각 등록 클립의 단위 임베딩을 평균한 뒤 다시 정규화했다. 중첩 없는 원본 4초 이상에서 0.25, 0.5, 0.75, 1, 2초짜리 시작·중간·끝 구간을 추출했다. 같은 원본의 세 위치를 먼저 평균한 뒤 집계했다. 0.25초보다 짧은 자연 발화에는 모델 공통 최소 길이까지 오른쪽 0을 채웠다. 파형을 반복하는 패딩은 사용하지 않았다. [WeSpeaker](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet293-LM) · [WavLM 화자 검증](https://github.com/microsoft/UniSpeech/tree/main/downstreams/speaker_verification) · [3D-Speaker](https://github.com/modelscope/3D-Speaker)

합성 간섭 실험은 EXP 2와 같은 200쌍의 30° 배치·채널 0을 사용했다. 2초 조건의 혼합 파형은 동일하다. 각 쌍에서 모든 길이의 25 ms 프레임 중 적어도 절반에 두 원본의 음성 에너지가 동시에 존재하는 공통 중심점을 선택하고, 짧은 구간에서도 지정한 SIR에 맞게 이득을 다시 계산했다. 쌍당 5개 길이×5개 SIR에 표적 단독과 간섭 단독 대조군을 추가했다. 각 모델에서 혼합 5,000개, 단독 2,000개이다. 마진은 혼합 임베딩과 표적 등록 임베딩의 cosine에서 간섭 화자와의 cosine을 뺀 값이다. 후보별 활성 임계값은 개발 혼합음에서 정했다. 2초 혼합에서는 간섭 화자 ID를 이미 안다고 가정해 후보에서 제외한 뒤 표적과 비활성 후보 2명 중 cosine이 가장 큰 후보도 채점했다. [시간·동시 활성 비율·실측 SIR](manifests/acoustic_conditions.csv) · [후보 검출 건수](results/acoustic-activity.csv.gz)

연속 회의에는 오프라인 DiariZen-Large-s80-v2도 적용했다. 녹음 전체에서 얻은 트랙과 등록 화자는 5개 등록 구간의 점유 시간만으로 Hungarian 대응했다. 모델은 평가 회의 전체의 음성에 접근한다. 공개 카드에 NOTSOFAR-1이 사전학습 자료의 하나로 명시돼 있다. 여기서 독립 회의는 이 프로젝트의 학습·개발·과거 평가 이력에 대한 구분이다. 모달리티별 중첩 모델과 활성 임계값은 개발 집합의 정확한 활성 집합 일치율로 선택했다. 조건부 복구율의 분모는 첫 모달리티의 오류 수, 분자는 그중 두 번째 모달리티가 전체 집합을 맞힌 수다. 관측 구간의 임베딩만 이용하는 음향 비교도 추가해 시간 문맥 차이를 확인했다. [DiariZen 체크포인트](https://huggingface.co/BUT-FIT/diarizen-wavlm-large-s80-md-v2) · [모델 선택](results/selection.json) · [구간 임베딩 대조](results/interval-only-recovery.csv)

## 통계와 재현

모든 Figure는 발화나 잘라낸 창을 독립 표본으로 재추출하지 않고 회의 또는 원본 음성 쌍 전체를 5,000회 복원추출한 백분위 95% 구간을 표시한다. 한 회의 안의 겹치는 발화도 같은 클러스터에 둔다. 단 하나의 독립 클러스터만 분모에 기여하거나 분모가 0이면 CI는 결측으로 기록한다. 비율형 지표에서는 각 반복의 분자와 분모를 다시 합산한다. 같은 쌍의 각도·SIR·길이 조건은 항상 함께 뽑는다. 합성 결과는 선택한 음성 풀·방·배열에 조건부이며, 200쌍에는 반복 등장하는 화자가 있다. UMA-16은 한 번의 재생이므로 회의 간 오차범위 추정에 쓰지 않았다. [수치·표본 수·유효 부트스트랩 반복 수](results/estimates.csv)

현재 프로젝트의 저장된 예측에서 집계·그림·검사를 다시 실행하는 명령은 아래와 같다. `full`은 인접 프로젝트의 원자료·기존 체크포인트·가상환경을 사용해 추론까지 실행한다. 새로 도입한 공개 자산의 버전과 URL은 별도로 고정했다. 사용한 GPU는 RTX 5080 16 GB이다. 패키지 버전은 [실행 환경](results/environment.json)에 기록했다. 소스와 로컬 텐서 식별자는 [자산 준비 코드](fetch_model_assets.py), [체크포인트 해시](results/checkpoints.json), [manifest SHA-256](manifests/SHA256SUMS)에 있다.

```bash
bash reproduce.sh score
bash reproduce.sh full
```

Figure는 2단 폭 7.16인치의 벡터 PDF 세 장이다. Times New Roman의 본문용 Regular와 제목용 Bold를 PDF에 내장하고 네 변이 연결된 검은색 0.8 pt 테두리를 사용했다. 세 패널 묶음의 레이아웃과 개별 축은 [그림 생성 코드](figures.py)에서 편집할 수 있다.
