# 공식 베이스라인 재현 결과

2026년 11월 27일 23:06 KST 집계에서 전체 분할 측정은 63/149개, 두 환경 측정은 57/149개, 엄격한 PASS는 23/149개다. 10:33 기준 커밋 `c4eab7192` 대비 각각 +4, +10, +3이다. 기존 PASS 20개는 유지됐다. 신규 3개는 DiCoW의 AMI SDM 정답·추정 화자 조건과 IHM 추정 화자 조건이다. 오전에 두 환경에서 측정한 미통과 27개에서 PASS로 바뀐 조건은 없다. Dixtral 단일 화자 원음 2,620개에서 A/B 모두 cpWER 2.159425%를 얻었고, 저자 지정 PyTorch 2.10.0 조건의 두 환경 전체 재실행이 남았다. [모델별 상세 현황](evidence/progress-20261127-2306.md) · [완료 파일과 상태별 집계](evidence/inputs/progress-20261127-230607.json)

[조건별 지표와 논문 대비 차이](master_evaluation.csv) · [원인 분석](root_cause_report.md) · [조건별 공식 소스와 환경](official_protocol_manifest.json) · [실행 및 재개](reproduction_commands.md) · [미확보 자산](missing_assets.md) · [실측 연산 비용](compute_profile.md)


[모델별 검증 단위 수](evidence/model-status.csv) · [조건별 관측값, 공개값, 차이와 독립 실행값](evidence/results.csv) · [입력·중간 지표와 채점 조건별 수치](evidence/diagnostic-results.csv) · [소스 커밋과 가중치 SHA-256](evidence/CATALOG.md) · [실행 기록 원본](evidence/execution.tar.gz) · [모든 스냅샷의 실행 기록 색인](evidence/execution-members.json) · [대용량 출력 해시](evidence/output-files.json)

<!-- reproduction-summary -->
**전체 149개 조건에서 51개(34.23%)가 엄격 기준을 충족했습니다.** 11월 26일 23시 07분의 20개 대비 +31개입니다. Community-1 7개, DiariZen 13개, DiCoW 14개, Nemotron 11개, LS-EEND 3개, Dixtral 3개. 전체 분할에서 지표를 하나 이상 측정한 조건은 80개, 두 환경에서 모든 지표를 측정한 조건은 65개입니다. ArrayDPS 제외 9종의 131개 조건에서는 각각 80개 측정, 65개 독립 측정, 51개 통과입니다. 모든 추적 조건을 통과한 모델은 10종 중 0종입니다. [전체 지표 394개](evidence/results.csv)

| Model | Total | Measured | Independent | PASS | Published | Reproduced | Delta | Status |
|---|---:|---:|---:|---:|---|---|---|---|
| pyannote Community-1 | 12 | 8 | 8 | 7 | AMI SDM DER (%) 19.9 | 19.90861 / 19.90861 | +0.00861 / +0.00861 | PARTIALLY_REPRODUCED |
| DiariZen | 16 | 14 | 14 | 13 | AMI SDM 2-overlap DER (%) 14 | 13.98722 / 13.98722 | -0.01278 / -0.01278 | PARTIALLY_REPRODUCED |
| DiCoW v3.3 Turbo | 20 | 15 | 14 | 14 | AMI IHM oracle tcpWER (%) 11 | 10.98303 / 10.98303 | -0.01697 / -0.01697 | PARTIALLY_REPRODUCED |
| NVIDIA Nemotron 3 Diarization | 32 | 24 | 17 | 11 | AMI MHM 30.4 s DER (%) 9.25 | 9.20002 / 9.24068 | -0.04998 / -0.00932 | PARTIALLY_REPRODUCED |
| LS-EEND | 17 | 4 | 4 | 3 | AMI 시험 DER (%) 20.76 | 20.73583 / 20.73583 | -0.02417 / -0.02417 | PARTIALLY_REPRODUCED |
| MOSS-Transcribe-Diarize | 5 | 3 | 2 | 0 | Movies CER · cpCER (%) 6.36 · 12.76 | 8.18927 · 15.85579 / 8.18927 · 15.85579 | +1.82927 · +3.09579 / +1.82927 · +3.09579 | NOT_REPRODUCED |
| SPATEX | 12 | 6 | 3 | 0 | 교정된 생성 규칙, 배치 8, matched SI-SNRi (dB) 14.23 | 14.23104 / 14.24194 | +0.00104 / +0.01194 | BLOCKED |
| Dixtral (QA) | 10 | 6 | 3 | 3 | NSF-QA 요약 ROUGE-L 41.4 | 38.27549 / — | -3.12451 / — | PARTIALLY_REPRODUCED |
| PhaseCoder | 7 | 0 | 0 | 0 | LOCATA 실측 마이크 좌표, 31건 진단 MAE (°) · Acc@10 (%) 7.44 · 86.96 | 7.92927 · 84.92725 / 7.92927 · 84.92725 | +0.48927 · -2.03275 / +0.48927 · -2.03275 | BLOCKED |
| ArrayDPS | 18 | 0 | 0 | 0 | Table 2, 4마이크 분리 SI-SDR (dB) 15.8 | — / — | — / — | NOT_REPRODUCED |

실측값과 차이의 슬래시 양쪽은 각각 첫 실행과 독립 실행입니다. Measured는 전체 분할에서 지표를 하나 이상 얻은 조건 수이며, SPATEX 재생성 장면과 Dixtral 개별 문항 등 프로토콜 미확인 측정도 포함합니다. Independent는 두 환경에서 모든 지표를 얻은 조건 수입니다. 모델 상태는 통과한 조건의 범위를 나타내며, 일부 조건의 필수 자산 부족은 전체 표에 별도로 표시합니다. [149개 조건의 Master Evaluation Table](evidence/master-evaluation.csv)
<!-- /reproduction-summary -->

LS-EEND 개발 회의 TS3004a에서 8 kHz 변환기의 자동 디더링이 화자 판정을 바꾸는 과정을 분리했습니다. 이 회의는 두 변환 사이의 최대 PCM 차이가 가장 작은 개발 녹음 중 길이가 가장 짧습니다. 최대 차이는 16비트 PCM 한 단위였습니다. SoX 기본 변환에서 바뀐 900개 화자 판정 중 디더링만 끄면 889개가 원래대로 돌아왔습니다. 해당 회의의 DER은 기준 변환 32.6363%, SoX 기본 29.8160%, 디더링을 끈 SoX 32.6562%였습니다. 저자의 AMI 변환 설정은 미확인이므로 공식 실행의 설정과 PASS 판정을 유지했습니다. [변환기 실행·입력·특징·출력](evidence/inputs/lseend-ami-dither-control.json) · [화자 판정 대조](evidence/inputs/lseend-ami-dither-decisions.json)

LS-EEND의 개발 18개 회의 전체에서 공식 oracle-SAD를 적용하면 기준 DER은 17.92120%, SoX 대조값은 17.62059%였습니다. 공개값 16.74%와 0.88059%p 차이가 남았고, 활동 프레임을 고정한 두 결과의 화자 할당은 348,011프레임 중 2,775개에서 달랐습니다. [개발 전체의 oracle-SAD 결과](evidence/inputs/lseend-upstream-oracle-dev.json)

Dixtral에서 두 환경의 GPU 메모리 부족이 발생했던 608번 네 문항 배치를 실제 음원으로 다시 실행했습니다. 오디오 인코더 32개 블록만 순차적으로 GPU에 올리고 언어 디코더를 상주시켜 20.2765초에 완료했습니다. 두 기존 독립 실행과 생성 토큰 4×6,126개 및 정답 텐서 4×6,121개의 해시와 네 답변이 일치했습니다. [메모리·생성 토큰 비교](evidence/inputs/dixtral-audio-blocks-608.json)

LS-EEND의 AMI 개발 회의 18개 전부를 원음부터 다시 처리했습니다. 전처리만 EEND가 공개한 SoX 명령으로 바꾸자 DER은 21.56797%에서 21.28662%가 됐습니다. 논문 20.97% 대비 차이는 +0.31662%p입니다. 1,392,044개 화자별 프레임 판정 중 3,456개가 달라졌습니다. 이 변환이 저자 AMI 파일과 같은지는 확인되지 않았습니다. [개발 전체 분할의 입력·판정·오류 성분](evidence/inputs/lseend-ami-upstream-sox-dev.json)

RAMC 배포자의 원본 변환기를 351개 전사에 실행해 시험 녹음 43개의 RTTM이 기존 정답과 각각 바이트 단위로 같음을 확인했습니다. 전체 시험 25,370개 구간 중 2,358개는 배포자 화자 명부에 없는 `G00000000`입니다. 그 밖의 시험 화자 ID 86개는 모두 명부에 있었습니다. 공개 변환기가 이 ID를 보존한다는 점은 확인했고, DiariZen과 Community-1 저자가 논문 채점에서 이 ID를 어떻게 처리했는지는 미확인입니다. [원본 변환기·공식 분할·녹음별 SHA-256](evidence/inputs/ramc-native-publisher-reference.json)

같은 LS-EEND 시험 16개에 공식 oracle-SAD를 적용하면 SoX 입력의 DER은 **17.51912%**로, 논문 16.66% 대비 **+0.85912%p**였습니다. 기준 변환의 동일 후처리 결과는 17.59771%입니다. 두 조건에서 발화로 표시한 프레임은 같았고 326,232프레임 중 2,257개에서 화자 할당이 달라졌습니다. [정답 발화 구간을 고정한 전체 시험](evidence/inputs/lseend-upstream-oracle-test.json)

ArrayDPS의 공식 SMS-WSJ 분리기로 시험실 0의 복원 혼합음 71,252샘플을 처리했습니다. 마이크 1·3·5, 400단계, 5회 추론에서 복원 SNR이 가장 큰 시행은 1번이었습니다. 이 시행의 네이티브 점수는 14.81293 dB입니다. 저장된 가상 음원을 공식 FCP로 투영해 얻은 **SDR 15.28092 dB, SI-SDR 14.81283 dB, PESQ 3.33087, eSTOI 0.83488**을 같은 참조로 채점한 저자 데모의 선택 시행과 비교하면 차이는 각각 **+0.87722 dB, +0.92247 dB, −0.05164, +0.00528**입니다. PCM16 재투영과 네이티브 점수의 차이는 5회에서 최대 0.00021 dB였습니다. 이 비교는 전체 시험 1,332개 중 한 예시에 해당합니다. 저자 데모의 추론 난수 상태는 공개되지 않았습니다. [다섯 시행의 원본 출력 해시·지표·선택 기준](evidence/inputs/arraydps-sms-native-scores-0.json)

LS-EEND의 AMI 시험 16개에서 8 kHz 변환을 상위 EEND의 SoX 명령으로 바꾸고 원음부터 추론했습니다. 1,304,928개 화자 판정 중 2,865개가 바뀌었습니다. 동일한 공식 scorer에서 DER은 21.21262%에서 **21.13012%**로 변해 논문 20.76%와 **+0.37012%p** 차이가 남았습니다. 채점 분모 3,071,388에서 오경보는 3,821, 화자 혼동은 1,982 감소했고 누락은 3,269 증가했습니다. 이 변환을 LS-EEND 저자가 AMI에 사용했는지는 확인되지 않았습니다. [16개 회의의 원음·특징·로짓 및 점수](evidence/inputs/lseend-ami-upstream-sox-test.json)

SPATEX의 교정한 장면 생성 규칙으로 GPU에서 fixed·matched 각 500장면의 음향 지표 7개를 측정했습니다. 첫 마이크의 SI-SNRi는 fixed **12.90616 dB**(논문 12.90, **+0.00616 dB**), matched **14.24216 dB**(논문 14.23, **+0.01216 dB**)였습니다. 저자 CSV에서 반올림 전 500개 값을 평균한 결과와 비교하면 각각 +0.00301 dB와 +0.00925 dB입니다. matched 장면별 절대 차이는 평균 0.03458 dB, 최대 1.43745 dB였습니다. 대표값 표는 교정한 장면의 GPU·CPU 실측값을 표시합니다. Independent 집계에는 종전 생성 규칙으로 두 환경 모두 전체 지표를 측정한 조건도 포함합니다. 그 matched SI-SNRi는 14.41370 / 14.41369 dB였습니다. [500개 장면과 7개 지표](evidence/inputs/spatex-recovered-table-comparison.json) · [생성 규칙별 실측표](evidence/diagnostic-results.csv)

ArrayDPS 저자가 공개한 SMS-WSJ 시험 예시 5개에서 두 화자의 무잔향 음원과 FGNT 방 응답으로 6채널 혼합음을 생성했습니다. 저자가 공개한 첫 마이크의 혼합음 298,789샘플에서 녹음별 상관계수의 최솟값은 0.99999990, 두 화자의 잔향 정답 10개에서는 0.99999954였습니다. 공식 3채널 IVA의 분리 파형 10개와 저자 파형의 최소 상관계수는 0.99999958이었습니다. 시험 전체는 1,332개이며 저자 예시의 나머지 마이크에 대한 원본 파형과 전체 분리 성능은 아직 검증하지 못했습니다. [입력·출력 및 해시](evidence/inputs/arraydps-sms-demo-chain.json) · [공개 음원과 코드](https://github.com/ArrayDPS/ArrayDPSDemo/tree/11473a599130de39069f90e99d326e3cce560686)

ArrayDPS 저자가 공개한 다섯 방의 25회 확산 출력에서 가상 음원 50개를 공식 필터로 마이크에 다시 투영했습니다. 저자의 대응 출력과 비교한 상관계수는 논문 부록의 hop 64에서 0.981240–0.997426, 배포 명령의 hop 128에서 0.99999932–0.99999982였습니다. 50개 모두 공개 데모는 hop 128 쪽에 더 가까웠습니다. 배포 코드의 혼합음 복원 SNR은 다섯 방 중 세 곳에서 저자의 ML 선택을 재현했습니다. 마이크 세 개의 잔차 제곱합을 사용해도 나머지 두 방의 선택은 달랐습니다. 논문 전체 표를 산출한 설정은 여전히 미확인입니다. [시도별 점수와 공식 구현](evidence/ARRAYDPS.md) · [논문 부록](https://arxiv.org/abs/2505.05657v3) · [저자 배포 코드](https://github.com/ArrayDPS/ArrayDPS/tree/750ac2b7c75458f4ca5bad203dafda528f575e55)

SPATEX는 두 데모에서 원음·장면 설정·난수를 고정하고 방 임펄스 응답 생성기의 스레드 수만 16개에서 1개로 바꾸었습니다. 건조 음원 배열은 같았지만 첫 응답에서 달라진 계수는 각각 17,116개와 36,155개였고, 최종 혼합음에서 달라진 PCM16 값은 135개와 268개였습니다. 어느 쪽에서도 배포 혼합음과 남은 최대 1 PCM16의 차이가 사라지지 않았습니다. [고정 배열 대조](evidence/inputs/spatex-demo-rir-threads-fixed.json) · [matched 배열 대조](evidence/inputs/spatex-demo-rir-threads-matched.json) · [방 시뮬레이터의 스레드 설정](https://github.com/LCAV/pyroomacoustics/blob/v0.9.0/pyroomacoustics/parameters.py)

PhaseCoder LOCATA에서 주최 측 최종 배포의 녹음 31개와 발화원 60개를 검증했습니다. 대회 당시 개발 Task 2에 있던 2번 녹음은 최종 배포에서 빠졌고, 3번 녹음은 원음과 발화 표식을 교정해 포함됐습니다. 모든 소리의 원음과 마이크 녹음에서 파형 지연을 측정했습니다. 원음·마이크 발화 마스크가 표본 단위로 같았던 것은 교정된 녹음의 세 발화원뿐이었습니다. 입력 마이크 8개의 실측 좌표와 중심시각을 고정한 두 독립 실행에서 마이크 마스크는 단일 발화 326개 창, MAE **7.92927°**, Acc@10 **84.92725%**였습니다. 원음 마스크에서는 327개 창, **7.53138°**, **86.17934%**였습니다. 논문 대비 차이는 각각 +0.48927°·−2.03275%p, +0.09138°·−0.78066%p입니다. 3번 녹음까지 제외한 30건에서도 두 지표가 함께 일치하지 않았습니다. 저자가 실제 사용한 녹음 목록과 마스크가 필요합니다. [공식 배포와 교정 이력](https://zenodo.org/records/3630471) · [60개 원음과 마이크 파형·마스크 비교](evidence/inputs/phase-locata-source-clock.json) · [두 환경·두 마스크·두 목록별 지표](evidence/inputs/phase-locata-official-clock-scores.json)

PhaseCoder의 RSL2019 시험은 20개 위치마다 무장애 녹음과 조건이 다른 녹음 3개가 있습니다. 같은 위치의 60쌍에서 첫 마이크로 재생 시간차를 추정하고, 여기에 사용하지 않은 시간 구간과 네 번째 마이크로 검증했습니다. 60쌍 모두 세 곳 이상의 시간 구간에서 같은 재생음을 찾았습니다. 검증된 3.5초 구간 565개에서 원시 파형의 정규화 상관계수 중앙값은 0.78970이었습니다. 여기 속하는 250 ms 창 7,910개에서 무장애 녹음의 발화 판정을 다른 녹음의 같은 시각으로 옮겼습니다. 잡음 조건에서 WebRTC 모드 0이 잡음 녹음만 발화라고 센 73개 창의 MAE는 69.31507°였고, 확인된 모든 발화 창의 MAE는 잡음 녹음 기준 11.13396°, 무장애 녹음 기준 11.22670°였습니다. 저자의 Table 1에 쓰인 발화 판정은 계속 미확인입니다. [80개 녹음의 시간 정렬](evidence/inputs/phase-rsl-cross-condition-playback.json) · [원음·마스크·독립 방향 예측 대조](evidence/inputs/phase-rsl-transferred-activity.json)

PhaseCoder RSL2019 시험 WAV 80개, 250 ms 창 35,064개에서 마이크 여섯 쌍의 음향 도달 시간차를 측정해 정답 방향과 모델 방향 각각의 기하학적 예측과 비교했습니다. WebRTC 모드 0에서 오차가 10°를 넘은 4,304개 창 중 실측 지연이 모델 방향에 더 가까운 창은 2,416개, 정답 방향에 더 가까운 창은 1,865개였습니다. 나머지 23개는 동률입니다. 음향 측정만으로 특정 화자가 발화했는지 결정할 수 없어 저자의 발화 마스크를 대신하지 않습니다. [4개 녹음 대조](evidence/inputs/phase-rsl-target-delay-pilot.json) · [80개 원음·모드별 결과와 해시](evidence/inputs/phase-rsl-target-delay-full.json)

SPATEX의 6초 unmatched 데모에서 발화·난수 시드·체크포인트를 고정하고 마이크 좌표만 바꾸었습니다. 논문 저자가 배포한 혼합음과 정답을 기준으로 계산한 SI-SNRi는 기본 좌표에서 2.21309 dB, 저자 좌표에서 14.41151 dB였습니다. 배포 혼합음을 직접 넣은 대조군은 14.41150 dB, 저자가 배포한 분리 출력은 14.40497 dB였습니다. 좌표를 바꾸자 재생성 혼합음과 저자 혼합음의 최대 PCM16 샘플 차이가 21,003에서 1로 줄었습니다. 이 원인을 확인한 범위는 해당 데모 한 장면입니다. 공식 2초 평가 장면의 좌표는 별도로 확인해야 합니다. [입력·출력 SHA-256과 네 번의 추론](evidence/inputs/spatex-recovered-demo-decodes.json)

MOSS 공식 SGLang-Omni 서버에서 Movies 원음 `val_000145.flac` 전사에 성공했습니다. CUTLASS 누락과 Ninja 누락에 따른 실패를 각각 보존했고, BF16 prefill 커널을 빌드한 환경에서 같은 96토큰 요청이 HTTP 200으로 완료됐습니다. 서버는 캐시 없이 입력 233토큰을 처리했습니다. 반환된 전사 112자는 같은 조건의 Transformers 결과와 모두 일치합니다. API는 생성 토큰 ID를 반환하지 않습니다. [세 시도와 반환 텍스트의 검증](evidence/inputs/moss-native-movies-response.json) · [컴파일러·생성 소스와 커널](evidence/inputs/moss-native-serving-prefill-build.json)

MOSS AliMeeting에서는 두 환경에서 각각 원음부터 처리한 회의가 5개로 늘었습니다. 158,384개 생성 토큰과 다섯 종료 위치가 일치했고, 공식 채점기는 양쪽 모두 CER 27.81598%, cpCER 21.10423%를 산출했습니다. 전체 20개 회의의 중간 측정입니다. [회의 목록과 두 환경의 채점 결과](evidence/inputs/moss-alimeeting-first-5-pair.json)

MOSS AliMeeting의 공식 원음 20개 중 처음 4개에서 독립 추론으로 생성한 토큰 125,598개와 종료 위치가 모두 일치했습니다. 두 환경의 공식 채점 결과는 정답 56,669자에서 CER 25.73541%, cpCER 19.19039%였습니다. 서로 다른 화자의 순열을 허용한 두 번째 지표에서 오류가 3,709자 줄었습니다. 나머지 회의까지 마친 뒤 논문의 전체 점수와 비교합니다. [원음에서 전사까지](evidence/inputs/moss-alimeeting-source-to-input.json) · [4개 회의의 두 채점기 결과](evidence/inputs/moss-alimeeting-first-4-pair.json)

Dixtral NSF-QA는 공식 순서의 네 문항 배치 65개를 두 환경에서 각각 원음부터 실행했습니다. 260문항의 답변이 전부 일치했습니다. GPU 메모리 부족으로 양쪽 모두 중단됐던 그룹에서 64문항을 복구했고 입력 프롬프트와 패딩을 포함한 생성 토큰 391,300개 및 레이블 391,520개가 환경 간 일치했습니다. 전체 19,512문항 중 진행분으로, 전체 ROUGE-L은 아직 미측정입니다. [260문항 답변과 해시](evidence/inputs/dixtral-native-qa-paired-260.json) · [실패 연산 및 복구 전후 텐서](evidence/inputs/dixtral-resident-capacity-604.json)

PhaseCoder RSL 개발 분할에서는 첫 환경이 처리한 22,749개 녹음 중 독립 실행도 끝난 16,472개를 대조했습니다. 원음 해시, 132,605프레임의 방향 확률 5,038,990개와 네 발화 검출 마스크에서 차이가 없었습니다. [독립 실행 비교](evidence/inputs/phase-rsl-dev-overlap-16472.json)

Nemotron NOTSOFAR-1 단일채널 0.64초 조건의 160개 녹음에서 두 실행의 프레임 확률 49,219,584개와 RTTM 160개가 일치했습니다. DER 13.31151%는 공개값 13.35%보다 0.03849%p 낮았지만, 화자 수 정답률 54.375%는 공개값 55%보다 0.625%p 낮아 조건 판정은 MISMATCH입니다. 화자 수 MAE는 0.46875로 공개값 0.4625보다 0.00625 높았습니다. [두 설치 환경의 프레임별 비교](evidence/inputs/nemo-nsf-sc-0.64-repeat-frames.json) · [공식 채점과 DER 구성 요소](evidence/inputs/nemo-independent-nsf-sc-0.64-native-score.json)

ArrayDPS용 SMS-WSJ의 공식 생성기로 시험실 1,332개의 배치를 복원했습니다. 먼저 검증실 459번의 여섯 마이크에 대한 네 임펄스 응답을 재생성했습니다. 저자의 Zenodo WAV와 대조한 float64 계수 196,608개 중 195,043개가 정확히 같고, 최대 절대차는 1.11×10⁻¹⁶이었습니다. 시험실 0번의 네 응답도 생성했습니다. 음성 분리 점수를 구하려면 WSJ0 `si_et_20` 원음 333개 또는 그 원음에서 생성한 공식 혼합음과 정답이 필요합니다. [검증실 비교](evidence/inputs/arraydps-sms-room-pilot.json) · [시험실 목록과 필터](evidence/inputs/arraydps-sms-room-test.json) · [공식 음원 목록](https://catalog.ldc.upenn.edu/docs/LDC93S6B/csrnov92.html)


LS-EEND에서 AMI 개발 세트 18개 회의의 첫 100초를 각각 잘라 원음부터 다시 추론한 DER은 **21.80018%**였습니다. 전체 회의를 추론한 뒤 첫 100초를 채점하면 **21.72785%**였습니다. 화자 판정 72,000개 중 바뀐 7개는 모두 99.2초 이후에 있었습니다. 논문 Figure 3의 100초 값은 평활된 **21.62%**입니다. 전체 추론의 200초 구간 DER은 18.77673%(그림 20.84%), 2,400초 구간은 21.31559%(그림 20.96%)였습니다. 저자는 평활 전 수치와 필터 설정을 공개하지 않아 그림으로 원인을 확정할 수 없습니다. 전체 회의에 대한 논문 Table VII와의 비교는 개발 +0.59797%p, 시험 +0.45262%p입니다. [18개 원음·구간별 오차 구성](evidence/inputs/lseend-ami-figure3-prefix-scores.json) · [두 판본의 Figure 3 원본과 좌표](evidence/inputs/lseend-ami-figure3-curve.json) · [원 논문](https://arxiv.org/abs/2410.06670)

Nemotron의 AMI 단일 원거리 마이크 0.64초 조건에서 두 독립 환경의 후행확률 38,044,800개와 RTTM 16개가 모두 일치했습니다. 두 환경의 화자 수 정확도 87.5%와 MAE 0.125는 공개값과 같았습니다. DER은 12.69799%로 공개 13.06%보다 0.36201%p 낮아 사전 허용 오차 0.10%p를 벗어났습니다. NOTSOFAR 헤드셋 0.32초 조건에서는 네 원음 구간으로 특징 추출 배치 분할을 바꿔 GPU bfloat16 연산을 비교했습니다. 유효 특징 492,032개와 화자 확률 39,264개가 모두 같았습니다. 이 네 구간에서 배치 분할의 영향은 관측되지 않았습니다. [AMI 독립 실행](evidence/inputs/nemo-sdm-0.64-repeat-frames.json) · [NOTSOFAR GPU 통제](evidence/inputs/nemo-nsf-feature-budget-cuda.json)

PhaseCoder Figure 4의 원래 LOCATA 녹음에서 마이크 좌표만 교체했습니다. 2,982개 시점에서 복원한 좌표는 공칭 좌표와 최대 0.4 mm 달랐습니다. 논문이 표시한 방향 67개 중 정확히 같은 예측은 28개에서 29개, 10° 이내는 57개에서 56개로 바뀌었습니다. 공개 모델이 발화 부재로 분류한 논문 표시점은 두 경우 모두 60개였습니다. 이 녹음에서는 좌표 반올림으로 발화 판정 차이를 설명할 수 없습니다. [원음·좌표·예측 대조](evidence/inputs/phase-figure4-tracked-coordinates.json)

SPATEX의 현재 생성기는 논문 당시와 다른 난수 규칙을 사용합니다. LibriSpeech 원음과 공개 6초 데모에서 확인한 `42 + 장면 번호`를 적용하자 세 장면에서 목표 발화 3개와 간섭 발화 6개, 방위각·잔향 시간·입력 SIR이 모두 저자 기록과 일치했습니다. 고정·matched 데모의 마이크 좌표도 일치했고, 두 데모의 목표 음원과 혼합음 960,000개 PCM16 샘플에서 최대 차이는 1이었습니다. unmatched 데모는 좌표 차이가 최대 0.13967 m였습니다. 다른 입력과 난수 소비를 유지한 채 저자가 공개한 좌표만 넣자 혼합음의 최대 차이가 21,003에서 1 PCM16으로 줄었습니다. 이 통제 실험은 해당 6초 데모의 차이를 마이크 배치 생성 단계로 좁힙니다. [세 장면의 원음·좌표 비교](evidence/inputs/spatex-published-scene-seeds.json) · [unmatched 좌표 통제](evidence/inputs/spatex-published-unmatched-geometry.json) · [저자의 생성기 변경 기록](https://github.com/Wenanzhi/SPATEX/blob/9f9f2b5fe55ddbe15522a45d574526f368a05c48/docs/REPRODUCIBILITY.md)

PhaseCoder Figure 4 원음에서 공식 Colab의 입력 길이 계산식도 검증했습니다. 논문의 250 ms(4,000샘플)는 공개 STFT에서 33프레임, Colab 식은 4,352샘플·35프레임입니다. 같은 시작점 154곳을 비교하자 저자 표시점 67곳의 방향이 10° 이내로 맞은 수는 57→51, 발화 부재 예측은 60→63이었습니다. 이 결과에 따라 벤치마크에는 논문의 250 ms를 유지했습니다. RSL2019 개발 분할에서는 원음부터 독립 추론한 10,684개 녹음, 방향 확률 3,270,242개와 발화 마스크가 첫 실행과 모두 일치했습니다. [노트북 식과 논문 창의 녹음별 대조](evidence/inputs/phase-figure4-notebook-window.json) · [RSL2019 독립 실행](evidence/inputs/phase-rsl-dev-overlap-10684.json) · [공식 모델과 노트북](https://github.com/google-deepmind/phasecoder/tree/7db2e47c4653041d5a526236f6f61e44debf3efa/colabs)

교정한 2초 평가 장면을 저자 CSV의 같은 번호와 짝지어 비교했습니다. 각 분할의 첫 16개에서 참조 채널 SI-SNRi의 장면별 절대 차이 평균은 고정 4마이크에서 **5.81074 → 0.08102 dB**, matched에서 **2.84428 → 0.03613 dB**로 줄었습니다. 같은 장면에서 측정한 7개 지표를 모두 보관했습니다. 500개 전체 지표와 두 번째 환경의 추론은 진행 중입니다. [장면별 수정 전후와 저자 CSV 해시](evidence/inputs/spatex-recovered-table-comparison.json) · [원음에서 얻은 분리 파형별 채점](evidence/inputs/spatex-recovered-signals-16.json)

MOSS Movies의 공식 FLAC 800개에 논문 지시문을 적용했습니다. Hugging Face 입력기와 서빙 코드의 논리적 입력 토큰 **229,367개**, 모든 오디오 청크 길이가 일치했습니다. 생성 상한에 도달한 클립 145에서 같은 특징과 공식 가중치를 입력했을 때, CPU bfloat16 기준으로 두 Whisper 구현의 24개 층 입력과 유효한 최종 출력 **380,928개**도 비트 단위로 일치했습니다. 디코더의 전사와 전체 서빙 경로는 이 비교에 포함되지 않습니다. [800개 원음별 토큰 해시](evidence/inputs/moss-movies-serving-tokens.json) · [인코더 층별 수치와 해시](evidence/inputs/moss-movies-packed-encoder-cpu.json)

SGLang-Omni의 실제 요청 처리기를 같은 커밋으로 설치해 Movies 원음 800개의 FLAC 바이트를 전달했습니다. 오디오 전용 캐시 ID를 논리적 토큰으로 되돌렸을 때 229,367개 토큰, 모든 오디오 청크 길이, 192,000,000개 float32 입력 특징이 이전 CPU 입력과 비트 단위로 일치했습니다. 디코더가 생성한 문자는 이 검증에서 측정하지 않았습니다. [800개 원음과 서빙 입력 해시](evidence/inputs/moss-native-request-input-movies.json) · [네이티브 실행 환경](locks/moss-native-serving-runtime.json)

MOSS 논문 v5의 Movies CER·cpCER는 7.50%·13.36%였습니다. 7월 8일 v6에서 6.36%·12.76%로 바뀌었고 최종 v7에도 그 값이 유지됐습니다. 같은 날 배포한 iteration 399 체크포인트의 SHA-256은 실험 가중치와 일치합니다. 7월 6일 서빙 프로젝트가 반복 생성을 보고한 클립은 280번입니다. 현재 가중치와 논문 지시문으로는 그 클립이 두 환경 모두 20토큰에서 끝났고, 5,120토큰에 도달한 클립은 145번이었습니다. 서로 다른 버전의 반복 사례를 같은 전사 오류로 집계하지 않았습니다. [논문 판본·모델 리비전·클립별 추론 기록 대조](evidence/inputs/moss-movies-publication-versions.json) · [최종 논문](https://arxiv.org/abs/2601.01554v7) · [저장소의 280번 클립 기록](https://github.com/sgl-project/sglang-omni/issues/975)

같은 규칙으로 **2초 고정 배열 500장면과 matched 배열 500장면**을 재생성했습니다. matched에서 저자와 마이크 수가 다른 장면이 427개에서 0개로 줄었습니다. 고정 배열도 500건 모두 마이크 수가 같았습니다. 공식 CPU 평가기로 첫 장면을 원음부터 추론한 SI-SNRi는 고정 18.61551 dB(저자 18.60466), matched 11.34060 dB(저자 11.32904), unmatched 16.67762 dB(저자 17.00807)입니다. 두 500장면 조건의 전체 평가를 시작했으며, 현재 확보한 저자의 2초 장면별 자료에는 원본 WAV 해시가 없습니다. [생성 규칙 전후의 7개 지표와 500건 대조](evidence/inputs/spatex-recovered-table-comparison.json)

10종의 실측 처리량을 조건별로 기록했습니다. 예를 들어 같은 Dixtral 128문항을 공식 4문항 배치로 처리하는 데 모델 전체를 GPU에 올린 실행에서 240.00초, 모델을 나누어 GPU로 전송한 실행에서 2,106.50초가 걸렸습니다. ArrayDPS의 네 표에서는 첫 환경의 400단계 확산 86회를 확인했습니다. 표에는 녹음·장면·문항·추론 1회 등 처리 단위와 측정 구간이 표시돼 있습니다. [모델별 처리량과 원본 기록 해시](evidence/model-throughput.csv) · [ArrayDPS 네 조건의 실측 내역](evidence/inputs/arraydps-measured-time-20261127.json)

11월 27일 장비 재시작으로 중단된 Community-1 실행에서 AliMeeting 첫 환경 17건, VoxConverse 독립 환경 15건의 원음·주석·출력 해시를 확인했습니다. 공식 JSON의 밀리초 표기를 체크포인트의 실제 프레임 중심으로 역변환했습니다. 별도로 보존한 녹음 평가 743건의 50,520개 발화에서 시작·종료 시각, 트랙, 자료형을 포함한 화자 ID와 RTTM 바이트가 원래 추론 기록과 모두 일치했습니다. 각 환경은 자신의 완료 녹음을 이어 쓰며 나머지 녹음을 직접 추론합니다. [프레임별 대조](evidence/inputs/community-frame-recovery.json) · [실행별 검증 코드](tools/diarization_score_files.py)

Community-1의 AliMeeting 20건을 첫 환경에서 원음부터 완료했습니다. 공식 CLI가 메모리 내 주석으로 채점한 DER은 **21.14665%**로 공개값 20.3%보다 **0.84665%p** 높습니다. 같은 출력을 RTTM으로 쓰고 읽으면 **20.28508%**가 됩니다. R8004_M8006_MS805 한 녹음에서 정수 `3`과 문자열 `"3"`이 같은 RTTM ID로 저장되어 화자가 5명에서 4명으로 줄었습니다. 원시 시각을 그대로 두고 레이블만 합치면 전체 DER은 20.28402%, 서로 다른 ID를 보존하고 시각만 RTTM 정밀도로 쓰면 21.14767%입니다. 과거 공개 점수에 사용한 레이블 직렬화 방식은 미확인입니다. [녹음별 공식 CLI 점수](evidence/inputs/community-alimeeting-full-native.json) · [네 조건의 화자·시각·DER 검산](evidence/inputs/community-alimeeting-rttm-labels.json)

PhaseCoder의 RSL2019 시험 WAV 80개(5,054,892,832바이트)를 복구해 Zenodo 원본과 파일별 SHA-256을 대조했습니다. 두 독립 추론 기록의 방향 확률을 검증하고, 같은 거리·방향 20곳에서 네 녹음 조건을 비교했습니다. 노트북 차폐 조건의 MAE는 WebRTC 발화 검출 모드 0–3에서 27.67–31.25°, Acc@10은 43.67–48.53%였습니다. 장애물이 없는 조건은 각각 5.44–14.72°, 81.50–94.35%였습니다. 녹음별 가중치와 프레임별 가중치를 비교한 전체 MAE 차이는 모든 모드에서 0.28° 미만이었습니다. 저자가 사용한 발화 검출 모드와 마스크를 확인해야 논문의 11.63°·82.31%와 직접 비교할 수 있습니다. [80개 WAV 해시](evidence/inputs/rsl-test-restored-wavs.json) · [같은 위치별 채점과 4개 모드 전체 결과](evidence/inputs/phase-rsl-test-recording-conditions.json)

같은 RSL2019 원음 80개에서 250 ms 창을 발화로 인정하는 규칙 하나만 바꿔 채점했습니다. 비교 논문 GI-DOAEnet은 512샘플 창에 발화 비율 0.6666을 적용합니다. 이 비율을 PhaseCoder의 250 ms 창에 적용하고, 기존 창 중앙 10 ms 판정과 비교했습니다. WebRTC 모드 2에서는 중앙 기준 12,395창의 MAE 15.29125°·Acc@10 76.19201%가 비율 기준 11,251창에서 12.97040°·79.85068%로 변했습니다. 네 모드 모두에서 바뀐 프레임과 두 지표를 보존했습니다. PhaseCoder 저자가 사용한 마스크를 확인할 증거는 여전히 필요합니다. [비교 논문의 구현](https://github.com/BaekMS/GI-DOAEnet/blob/af865978c783f309fc929f0f2499769a1c5499d5/model/main.py) · [원음 한 건 대조](evidence/inputs/phase-rsl-activity-windows-pilot.json) · [80건의 마스크·오차 검산](evidence/inputs/phase-rsl-activity-windows.json)

ArrayDPS는 같은 원음·가중치·난수 시드로 논문 수식과 저자 README의 SMS-WSJ 명령을 비교했습니다. 두 경로의 IVA 출력과 처음 두 난수 배열은 바이트 단위로 일치했지만, README의 IVA 표준편차 재조정으로 첫 확산 상태부터 최대 절대 차이 0.405043이 발생했습니다. 잡음 스케줄도 두 번째 값에서 갈라졌습니다. 이 입력의 400단계 GPU 실행 SI-SDR은 각각 6.64984 dB와 14.91833 dB였습니다. 저자의 Table 2에서 어떤 설정으로 출력했는지는 확인되지 않았습니다. [첫 신경망 호출 전후의 텐서·해시](evidence/inputs/arraydps-first-step-0001.json) · [저자 저장소 5개 커밋과 배포 경로](evidence/inputs/arraydps-release-history.json)

RSL2019의 녹음 장비 제조사는 6채널 펌웨어의 6번째 채널(인덱스 5)을 재생 신호로 설명합니다. 시험 WAV 80개에서 이 채널의 절댓값은 최대 10 PCM16이었고, 녹음별 RMS는 2.0330–2.0381 PCM16이었습니다. 250 ms 창에서 신호 레벨의 5–95백분위 차이는 0.3050–0.3939 dB였고 첫 원시 마이크는 12.7052–26.4034 dB였습니다. 두 채널 레벨 사이의 녹음별 순위상관 중앙값은 0.00338이었습니다. 이 채널에서 저자의 발화 마스크를 복원할 근거를 얻지 못했습니다. [장비 채널 설명](https://wiki.seeedstudio.com/ReSpeaker_Mic_Array_v2.0/) · [원음별 측정](evidence/inputs/phase-rsl-playback.json)

PhaseCoder 최종 논문은 RSL 음원을 TIMIT 30문구, 방위각 간격 10°로 설명합니다. 녹음 저자는 RSR2015의 6화자·180발화와 5° 간격을 명시합니다. RSR2015 Part I에서 화자가 읽은 30개 문구의 출처가 TIMIT이므로 두 논문의 문구 출처 설명은 양립합니다. RSL 저자의 설계는 25,920개 발화이고, PhaseCoder 논문의 학습 녹음 수는 26,199개입니다. 원음 14,876개의 파일명과 해시에서 화자 6명·문구 번호 30개를 확인했습니다. 별도의 스테레오 파일 한 개는 44.1 kHz이고 두 채널의 RMS가 482.29 및 2.05 PCM16이어서 4마이크 입력을 제공하지 않습니다. [발화 목록과 해당 WAV](evidence/inputs/phase-rsl-utterance-inventory.json) 실제 시험 WAV 80개 중 16개는 15°, 165°, 195°, 345°에 녹음돼 PhaseCoder의 10° 간격 출력으로 그 방향을 표시할 때 최소 오차가 5°입니다. 이 16개를 포함한 전체 시험의 프레임별 MAE 하한은 네 진단 발화 마스크에서 0.98193–0.99183°였습니다. 확인한 개발 원음 22,749개에는 72개 방위각이 있었고, 그중 11,371개가 두 출력 각도의 중간에 있었습니다. 논문값에 맞추려고 해당 녹음을 제외하지 않았습니다. [RSR2015 저자의 녹음 설명](https://www.isca-archive.org/interspeech_2014/larcher14_interspeech.pdf) · [원 데이터 저자](https://bidishasharma.github.io/RSL2019/) · [PhaseCoder 최종 논문](https://proceedings.mlr.press/v306/dementyev26a.html) · [80개 시험 원음과 두 환경의 예측 대조](evidence/inputs/phase-rsl-roster.json)

ArrayDPS의 두 가이던스 계산에 같은 첫 확산 상태·필터·난수·잡음량을 넣었을 때 denoiser 출력 131,072개가 모두 일치했습니다. 음원별 기울기를 공식 코드의 합산식으로 조합하면 자동 미분값과의 상대 차이는 3.26×10⁻⁷이었습니다. 정규화 후 가이던스 벡터의 크기는 논문 수식 1,343.2463, 배포 코드 595.3261이었고 최종 score의 RMS 차이는 2.06611이었습니다. 같은 상태에서 정규화의 효과를 분리한 첫 단계 실험이며, 400단계 전체 점수에 대한 기여도는 미확인입니다. [동일 상태의 계산 결과](evidence/inputs/arraydps-0001-same-state-guidance.json)

DiCoW는 AMI 원음의 공식 화자 배치 두 개를 생성한 후 첫 배치만 복구하고 다음 배치를 새로 디코딩했습니다. 세 실행의 전사 및 111단어 중 오류 32개가 모두 일치했습니다. LibriSpeechMix 1화자 2,620개 중 두 독립 설치가 모두 처리한 첫 128개는 전사 파일 128쌍이 동일했고, 3,060단어에서 대체 37·삽입 6·삭제 8로 tcpWER 1.66667%였습니다. [AMI 배치 복구 검증](evidence/inputs/dicow-batch-checkpoint-pilot.json) · [128개 원음·정답·추론 기록](evidence/inputs/dicow-lsmix1-paired-128.json)

DiCoW 원음 추론에서 같은 CTC 재귀 계산을 GPU 커널로 묶었습니다. AMI 30초 원음과 LibriSpeechMix 첫 두 원음에서 각 실행의 첫 다섯 CTC 상태가 공식 연산과 비트 단위로 일치했습니다. AMI 두 화자 배치와 LibriSpeechMix 한 배치의 입력·출력 토큰·정답·전사·채점 결과도 동일했습니다. AMI는 111단어 중 오류 32개에서 평가 시간이 14.5581초에서 6.5601초로, LibriSpeechMix는 71단어 중 오류 0개에서 14.2516초에서 4.9762초로 줄었습니다. 모두 파일럿에서 측정한 시간입니다. [원음·중간 상태·예측별 대조](evidence/inputs/dicow-cuda-ctc-raw-pilots.json) · [CUDA 연산 변경](patches/dicow-ctc-cuda-recurrence.patch)

DiCoW는 **AMI IHM-mix 정답 화자 조건에서 첫 엄격 통과**를 확보했습니다. 두 환경에서 16개 시험 회의의 원음을 공식 화자 순서로 전사해 16개 전사 파일이 모두 바이트 단위로 일치했습니다. 양쪽 모두 89,875단어 중 대체 4,644개·삽입 1,711개·삭제 3,516개로 tcpWER **10.98303%**였습니다. 공개값 11.0%와의 차이 −0.01697%p는 사전 허용 오차 ±0.1%p 안에 있습니다. 두 전사를 각각 저자 EMMA 참조·채점기로 확인한 오류 수도 9,871개였습니다. 독립 환경의 마지막 그룹은 채점 직후 외부 셸이 코드 127로 종료되어 실패 로그와 28배치 완료 증거를 보존했습니다. 공식 순서를 복원하기 전의 두 실행(10.98971%)은 진단표에 기록했습니다. [두 독립 원음 실행의 16개 전사·원음 해시](evidence/inputs/dicow-ami-ihm-oracle-native-paired.json) · [첫 환경 EMMA 채점](evidence/inputs/dicow-ami-ihm-oracle-ctc-native-all-emma-score.json) · [독립 환경 EMMA 채점](evidence/inputs/dicow-independent-ami-ihm-oracle-native-all-emma-score.json) · [독립 환경 종료 기록 검산](evidence/inputs/dicow-independent-ami-shell-recovery.json)

Dixtral의 공식 네 문항 배치에서 원음부터 첫 환경 196문항, 독립 환경 132문항을 확인했습니다. 두 환경이 완료한 132문항의 모든 프롬프트·정답·생성 답변이 일치했습니다. 같은 64문항을 처리하는 데 블록을 GPU로 순차 전송한 첫 환경에서 1,102.66초, 전체 모델을 GPU에 올린 독립 환경에서 123.36초가 걸렸습니다. 입력 특징과 화자 마스크가 동일할 때의 인코더 출력 재사용도 별도 16문항에서 검증했습니다. 네 배치 모두 생성 토큰·레이블·답변이 같았고, 재사용한 두 호출은 각각 0.055초와 0.044초였습니다. 배포 질문 19,512개를 포함하는 전체 배치 목록은 4,878개입니다. [전체 질문과 배치](evidence/inputs/dixtral-native-qa-full-protocol.json) · [두 환경의 완료 문항](evidence/inputs/dixtral-native-qa-progress-196-132.json) · [공통 68문항과 실측 시간](evidence/inputs/dixtral-native-qa-paired-132.json) · [16문항 재계산](evidence/inputs/dixtral-acoustic-cache-verify.json) · [재사용 결과](evidence/inputs/dixtral-acoustic-cache-reuse.json)

LS-EEND 저자가 공개한 4화자 원음과 예측 RTTM을 이용해 STFT 경계 처리를 검증했습니다. 두 독립 환경의 기본 `constant` 결과가 55개 구간 전체에서 저자 파일과 바이트 단위로 일치했습니다. `reflect`에서는 111.50초에 시작한 발화 하나의 길이가 1.70초에서 1.60초로 바뀌었습니다. 최초 공식 배포의 CPython 3.9 바이트코드와 고정 소스에서 특징 추출·Kaldi 입력·공식 시험 단계에 쓰는 함수 13개의 연산과 상수를 대조한 결과도 같았습니다. 이 합성 예제로 확인한 범위는 STFT 이후이며, AMI 원음을 8 kHz로 변환한 저자 명령은 미확인입니다. 장비 재시작 이후 개발 분할 원음 17개가 메모리 디스크에 없어 전체 해시 검산이 중단됐습니다. 무손실 음원에서 개발 18건 전체(1,113,664,738바이트)를 복원하고 에든버러 배포 WAV·PCM 해시와 파일별로 대조한 뒤 LS-EEND 결과표를 다시 검증했습니다. [개발 원음 복구 기록](evidence/inputs/ami-dev-ihm-wave-recovery.json) [저자 RTTM과 이전 라이브러리 기본값 대조](evidence/inputs/lseend-release-example-stft-padding.json) · [공식 배포 함수 13개](evidence/inputs/lseend-official-compiled-evaluation.json) · [저자 최초 배포](https://github.com/Audio-WestlakeU/FS-EEND/commit/abb1e530f43ab34749455dfc98c0a4694f508095)

ArrayDPS의 첫 10개 혼합음 중 두 환경의 SI-SDR 차이가 가장 컸던 다섯 번째 혼합음에서 시드 200400020을 고정해 독립 환경의 400단계 분리를 추가 실행했습니다. 두 환경의 입력 PCM과 샘플러 설정이 일치했지만 출력 89,796개 값이 모두 달랐습니다. RMS 차이는 0.03815였고, 혼합음 재구성 SNR은 25.47527 / 18.52887 dB였습니다. 시드만으로 해당 녹음의 차이를 설명할 수 없습니다. [같은 시드의 400단계 출력과 환경별 기록](evidence/inputs/arraydps-table2-0004-same-seed.json)

DiCoW의 두 배치 방식에서 동일한 원음·정답·체크포인트를 사용한 독립 환경의 전사를 회의별로 대조했습니다. 종전 방식은 32개 화자 쌍 중 5개만 공식 순서와 일치했습니다. 순서를 복원하자 14개 회의에서 배치 내 화자 조합이 달라졌고, 7개 회의의 전사가 바뀌었습니다. 4개 회의에서 tcpWER 오류 수가 달라져 전체 오류가 9,877개에서 9,871개로 줄었습니다. [화자 쌍과 회의별 오류 수](evidence/inputs/dicow-independent-ami-order-effect.json)

SPATEX 저자 데모 세 장면의 목표 화자를 LibriSpeech 시험 원음 2,620개에서 찾았습니다. 현재 생성기가 같은 장면 번호에 요청하는 발화는 모두 달랐습니다. 저자 WAV의 18개 마이크에서 검색에 쓰지 않은 2.2–3.6 kHz 대역으로 다시 확인했습니다. 앞 3초에서 정한 지연을 뒤 3초에 적용한 상관의 절댓값은 찾은 원음에서 0.415 이상, 현재 생성기가 요청한 원음에서 0.025 미만이었습니다. 각 하위 집합의 500개 장면을 전부 확인하자 fixed·unmatched 데모의 목표 발화는 목표·등록·간섭 목록 어디에도 없었습니다. matched 발화가 나온 장면 367을 실제 재생성하자 마이크 3개·방위각 221.40°였습니다. 저자 데모는 6개·333.49°입니다. 따라서 6초 데모의 차이는 발화 선택 단계부터 발생하며, 현재 생성 결과의 인덱스를 바꿔 세 데모를 복구할 수도 없습니다. 논문의 2초 시험 원본은 여전히 별도로 필요합니다. [전 발화 검색](evidence/inputs/spatex-demo-utterances.json) · [저자 WAV의 마이크별 독립 대역 검산](evidence/inputs/spatex-demo-source-high-band.json) · [공식 생성기의 500개 인덱스별 발화 대조](evidence/inputs/spatex-demo-source-roster.json)

SPATEX 혼합음에서 두 간섭 발화도 조사했습니다. 실제 생성 파일을 양성 대조로 사용해 두 파일을 모두 찾은 뒤, 저자의 세 혼합음을 LibriSpeech 시험 2,620개와 대조했습니다. 세 장면 각각에서 상위 두 후보를 찾았고, 모두 같은 장면 번호에서 공식 생성기가 선택한 파일과 달랐습니다. 검색에 사용하지 않은 주파수 대역에서 각 발화가 실제로 존재하는 시간의 후반부를 검사했습니다. 예를 들어 fixed 장면의 3.2초짜리 첫 후보는 네 마이크에서 상관 절댓값 0.565–0.594였고 차순위 음성 대조는 0.020–0.041이었습니다. 이는 공개 6초 데모에 대한 결과입니다. [양성 대조](evidence/inputs/spatex-generated-interferer-control.json) · [세 혼합음의 후보별 검색 결과](evidence/inputs/spatex-demo-interferers.json) · [분리된 대역·시간 구간에서의 확인](evidence/inputs/spatex-demo-interferers-source-support.json)

ArrayDPS의 다섯 번째 혼합음에서 두 환경에 같은 시드를 입력하고 첫 확산 연산을 추적했습니다. 혼합 파형, IVA 입력·분리 복소 스펙트럼, 초기 화자 추정, 두 난수 배열, 초기 필터와 첫 잡음 제거 출력이 바이트 단위로 일치했습니다. 첫 가이던스 출력에서 131,072개 값 중 130,907개가 달랐습니다. 최대 절댓값 차이는 0.006783, RMS 차이는 0.000302였습니다. 이 한 녹음에서 최초로 관측된 차이는 확산 1단계 내부입니다. [두 CUDA 실행의 단계별 텐서 해시](evidence/inputs/arraydps-table2-0004-first-step.json) 같은 연산을 미분 단계까지 추적하자 다채널 재합성 파형과 두 스칼라 손실은 일치했습니다. 첫 차이는 다채널 손실을 잡음 제거 출력으로 역전파한 기울기에서 관측됐습니다(57,288개 값, 최대 9.54×10⁻⁷). 기준 채널 손실에서는 이 기울기가 모두 같았지만, 신경망 입력까지 역전파한 기울기 131,016개가 달랐습니다. [두 손실의 순전파 및 역전파 실측](evidence/inputs/arraydps-table2-0004-first-gradient.json)

같은 혼합음·시드에서 cuBLAS 작업공간만 고정해도 두 환경의 첫 가이던스 역전파에서 58,064개 값이 달랐습니다. 같은 작업공간에서 PyTorch의 결정적 연산까지 지정하자 처음 추적한 21개 텐서의 4,157,132개 값이 모두 같았습니다. 두 독립 환경에서 원음부터 확산 400단계를 각각 완료한 결과 최종 분리 파형 89,796개 값도 전부 같았습니다. 혼합음 재구성 SNR은 두 환경 모두 25.37426 dB였고, 추론은 각각 46.45초와 45.24초 걸렸습니다. 저자가 이 실행 옵션을 사용했다는 근거가 없어 Table 2 전체 측정은 원래 설정으로 계속합니다. [작업공간 단독 대조](evidence/inputs/arraydps-table2-0004-first-workspace.json) · [결정적 연산의 첫 단계](evidence/inputs/arraydps-table2-0004-first-deterministic.json) · [두 환경의 전체 400단계 파형과 해시](evidence/inputs/arraydps-table2-0004-full-deterministic.json)

DiCoW의 잡음 포함 LibriMix에 필요한 WHAM! 시험 잡음 3,000개를 저자가 배포한 S3 ZIP에서 모두 복구했습니다. 후반 1,200개도 같은 객체의 ETag와 ZIP 디렉터리의 CRC, 저장한 원본 WAV의 SHA-256을 대조했습니다. Libri2Mix와 Libri3Mix 시험에 각각 필요한 잡음 3,000개가 모두 준비돼 Libri2Mix의 공식 순서 기반 원음 추론 작업이 GPU 대기열에 진입했습니다. [원본 ZIP 범위와 검증 결과](evidence/inputs/wham-regional-tail-1200.json)

Dixtral의 공식 시험 목록 19,512문항을 배치별로 대조했습니다. 기존 실행 목록에는 논문의 세 정확도 지표와 요약에 필요한 문항이 모두 있었지만, 어조만 묻는 344개 배치(1,376문항)가 빠져 있었습니다. 이 배치를 원래 네 문항 순서 그대로 목록 끝에 추가했습니다. 기존 285개 작업 묶음의 문항과 순서는 모두 일치하며, 보완한 목록은 원음 160개의 전체 4,878배치와 일대일로 대응합니다. [기존 추론 목록](evidence/inputs/dixtral-native-qa-protocol.json) · [수정 후 전체 문항·원음·코드 검산](evidence/inputs/dixtral-native-qa-full-protocol.json)

MOSS AISHELL-4의 공식 8채널 FLAC 20개를 공식 입력기로 직접 읽은 결과, 732,977,488개 샘플 모두 원본 PCM으로 계산한 8채널 산술평균과 정확히 일치했습니다. 이전 FFmpeg 경로는 평균을 PCM16 정밀도로 먼저 반올림해 640,210,135개 샘플에서 차이가 생겼습니다. 첫 10초를 같은 가중치와 프롬프트로 두 번 추론하자 특징 240,000개 중 239,985개가 달라졌고 생성 토큰은 모두 같았습니다. 이전 경로의 완성 전사 7건은 해시와 함께 보존했습니다. 수정 경로는 두 환경에서 각각 원본 FLAC를 읽어 실제 입력 파형의 해시를 확인합니다. 전체 CER·cpCER는 아직 측정 중입니다. [20개 녹음의 입력 대조](evidence/inputs/moss-aishell-eight-channel-reader.json) · [10초 원음의 특징과 생성 토큰](evidence/inputs/moss-aishell-eight-channel-decode-pilot.json) · [기존 전사 7건의 해시](evidence/inputs/moss-aishell-rendered-worker-handoff.json)

MOSS AliMeeting 20개에서 공식 원거리 마이크 8개를 다시 읽었습니다. 원본 4,965,820,456개 채널 샘플로 계산한 평균과 실제 MOSS 입력기의 float32 샘플 620,727,557개가 모두 일치했습니다. 첫 녹음의 독립 추론은 첫 환경과 입력 토큰 27,351개, 생성 토큰 26,389개, 전사 원문이 같았습니다. 이 녹음의 12,814자를 채점한 CER은 15.52989%(오류 1,990자), cpCER은 10.90214%(오류 1,397자)였습니다. 공식 전체 점수는 20건을 모두 전사한 뒤 집계합니다. [마이크 원음부터 채점까지](evidence/inputs/moss-alimeeting-source-to-input.json)

RSL2019 개발 분할에서 두 환경이 각각 원음부터 처리한 녹음 6,628개를 대조했습니다. 방향 확률 2,027,718개와 발화 마스크가 모두 같았습니다. 첫 환경이 처리한 녹음은 22,749개이며, 저자의 평가 대상과 발화 마스크가 확인되기 전까지 이 비교는 독립 실행의 일관성을 나타냅니다. [원음·독립 확률·마스크 대조](evidence/inputs/phase-rsl-dev-overlap-6628.json)

PhaseCoder 논문 Figure 4의 160 ms 격자에서 겹쳐 그려진 점까지 복원했습니다. 방향점 67개와 연결선으로 원본 그래프의 파란 픽셀 36,648개를 모두 2픽셀 이내로 설명할 수 있었습니다. 해당 LOCATA 원음의 154개 시점에서 두 환경의 확률 5,852개가 일치했습니다. 공개 모델의 최상위 방향과 논문의 점은 28/67개가 같고 57/67개가 10° 이내였습니다. 그림에 표시된 67개 창에는 모두 LOCATA 정답 발화가 일부 포함되지만, 같은 기준을 충족하는 창 58개는 그림에 없습니다. 67개 중 공개 모델이 최상위 클래스로 음원 존재를 판정한 창은 7개입니다. 이 관찰은 창 시작을 그림 시각에 둔 녹음 한 건에 해당합니다. [논문 그래프의 방향점](evidence/inputs/phase-figure4-raster-markers.json) · [원음 독립 검증과 프레임별 결과](evidence/inputs/phase-figure4-raster-paired.json)

같은 녹음과 체크포인트에서 마이크 위치 임베딩의 배치 순서만 바꾸어 비교했습니다. 논문의 프레임별 마이크 순서를 적용하면 입력 패치 264개 중 224개의 마이크 ID가 달라졌습니다. 수정 후 공개 방향점과 정확히 일치한 수는 28개에서 8개로 줄었고, 논문 예측과의 평균 각도 차이는 7.91045°에서 18.95522°로 증가했습니다. 공개 가중치의 본 평가는 배포 코드의 순서를 유지합니다. [수정 전후 코드와 확률 검증](evidence/inputs/phase-figure4-microphone-order.json)

PhaseCoder 저자가 ICML에서 공개한 포스터에서도 6M 모델의 LOCATA 7.44°·86.96%, RSL 시험 11.63°·82.31%, 개발 4.33°·95.54%를 확인했습니다. 포스터는 방향 추정에 250 ms 문맥, 공간 토큰에 160 ms 간격을 명시합니다. 정적 녹음 30개의 ID와 프레임별 발화 마스크는 포스터에 실려 있지 않습니다. [원본 포스터 확인 기록](evidence/inputs/phase-icml-poster.json) · [ICML 발표 페이지](https://icml.cc/virtual/2026/poster/61119)

PhaseCoder의 RSL2019 개발 분할에서 첫 환경은 22,749개 원음, 독립 환경은 2,906개의 방향 확률을 저장했습니다. 공통 2,906건(23,638프레임)에서 원음 해시, 방향 확률 898,244개, 네 가지 발화 검출 마스크가 모두 일치했습니다. 이 수치는 개발 분할의 중간 결과입니다. [서로 다른 두 원음 추론 데이터베이스의 검산](evidence/inputs/phase-rsl-dev-overlap-2906.json)

23시 07분에 통과했던 20개 조건의 원음 실행 기록을 다시 확인했습니다. Community-1 52건, DiariZen 1,444건, Nemotron 304건으로 환경마다 총 1,800건입니다. 같은 녹음을 다른 체크포인트나 지연 조건에서 처리한 경우 각각 한 건으로 셌습니다. 두 환경의 원음·실행 로그·채점 파일을 대조하고 각 RTTM이 별개 파일임을 확인했습니다. DiariZen의 초기 두 실행 명령은 당시 실행 기록에서 복구했고 VoxConverse 독립 실행의 앞부분은 별도 로그 두 개에서 확인했습니다. [20개 조건 감사 기록](evidence/inputs/reference-20-raw-executions.json) · [복구한 실제 명령](evidence/inputs/diarizen-original-commands.json)

## 모델별 대표 측정값

차이는 실측값에서 공개값을 뺀 값입니다. DER·CER·cpCER은 %p, ROUGE-L은 점, SI-SNRi·SDR은 dB, 각도 MAE는 도 단위입니다. 전체 CSV에는 독립 실행과 공개값의 차이(`independent_minus_published`), 첫 실행과의 차이(`independent_minus_first`), 두 실행이 지표별 허용 오차에 들었는지가 각각 기록됩니다. 허용 오차가 지정되지 않은 지표는 차이만 표시합니다. 빈 독립 실측 칸은 전체 독립 재실행값이 없는 경우입니다.

SPATEX의 14개 지표 행에는 최초 평가 시 기록된 지표별 수치 허용치가 없습니다. 위상차·도달시간차·레벨차, 협대역 PESQ, 5° 이내 보존율에 해당합니다. 전체 표에서 해당 값은 비워 두고 관측 차이만 기록했습니다. 이 행이 포함된 조건은 통과로 집계할 수 없습니다. [최초 기준](PROTOCOL.md) · [지표별 허용치와 관측값](evidence/results.csv)

| 모델 | 평가 범위와 지표 | 공개값 | 실측값 | 차이 | 독립 실측 | 판정 근거 |
|---|---|---:|---:|---:|---:|---|
| pyannote Community-1 | AMI SDM 16개, DER | 19.9 | 19.90861 | +0.00861 | 19.90861 | 전체 원음·공식 채점 통과 |
| DiariZen | AMI SDM 16개, 2화자 겹침 체크포인트, DER | 14.0 | 13.98722 | −0.01278 | 13.98722 | 전체 원음·공식 채점 통과 |
| DiCoW v3.3 Turbo | AMI IHM-mix 전체 16건, 공식 화자 순서, 정답 구간 tcpWER | 11.0 | 10.98303 | −0.01697 | 10.98303 | 두 원음 실행 및 EMMA 전체 채점 통과 |
| NVIDIA Nemotron 3 Diarization | AMI 혼합 헤드셋 16개, 30.4초, DER | 9.25 | 9.25659 | +0.00659 | 9.25659 | 전체 원음·화자 수 지표까지 통과 |
| LS-EEND | AMI 시험 16개, DER | 20.76 | 21.21262 | +0.45262 | 21.21262 | 공식 Lightning 두 설치에서 전체 로짓 일치. 논문과의 차이가 허용 오차 초과 |
| MOSS-Transcribe-Diarize | Movies 800개, 시간 표식 정답 CER / cpCER | 6.36 / 12.76 | 8.18927 / 15.85579 | +1.82927 / +3.09579 | 8.18927 / 15.85579 | 두 환경의 원음 전사 800개가 같고 논문값과의 차이가 남음 |
| SPATEX | 2–8채널 matched, 새로 생성한 500개 장면, SI-SNRi | 14.23 | 14.41370 | +0.18370 | 14.41369 | 같은 500개 원음에서 독립 측정. 저자 원본과는 장면별 마이크 수가 다름 |
| Dixtral (QA) | NSF-QA 요약 758건, ROUGE-L | 41.4 | 38.27549 | −3.12451 | | 원음 160개 전체, 한 문항씩 생성한 진단값. 공식 네 문항 배치의 전체 평가는 진행 중 |
| PhaseCoder | LOCATA Task 1·2 원음 31개, 단일 화자 구간 MAE / Acc@10 | 7.44 / 86.96 | 7.92927 / 84.92725 | +0.48927° / −2.03275%p | 7.92927 / 84.92725 | 녹음별 실측 마이크 좌표 적용. 공식 목록에는 Task 2가 논문보다 한 녹음 더 있음 |
| ArrayDPS | Spatialized WSJ0-2Mix 3,000개, 분리 전 혼합음 SDR | 0.2 | 0.15864 | −0.04136 | | 입력 기준값 검증. Table 2의 원음 복원과 5회 분리 추론을 재개 |

## 화자 분할

VoxConverse 공개 WAV 232개를 Community-1 공식 benchmark에서 처리한 첫 DER은 11.14285%입니다. 모델 카드 11.2%와의 차이는 −0.05715%p이며 독립 환경의 전체 결과는 대기 중입니다. [232개 WAV·PCM 해시](evidence/inputs/voxconverse-original-pcm.json) · [공식 평가 결과·설정·출력 해시](evidence/master-evaluation.csv)

**pyannote Community-1.** AMI 시험 회의 16개를 공식 benchmark에서 독립 실행했습니다. SDM은 두 번 모두 DER 19.90861%(공개 19.9%, +0.00861%p), 혼합 헤드셋은 17.04854%(공개 17.0%, +0.04854%p)였습니다. RAMC 43건의 배포 RTTM에서는 20.63320%(공개 20.8%, −0.16680%p)였습니다. 점수에 영향을 주는 세 번째 화자 ID의 원 논문 처리 방식이 미확인입니다. [AMI 및 RAMC 조건별 실측](evidence/results.csv) · [RAMC 채점 검산](evidence/inputs/community-ramc-reference-control.json)

AVA-AVD 시험 영상 18개에서 추출한 54개 클립을 두 독립 환경에서 원음부터 처리했습니다. 두 환경의 공식 DER은 모두 **45.26254%**였으며 공개 44.6%보다 **0.66254%p** 높았습니다. 화자 구간과 오류 성분, RTTM 파일은 54건 모두 일치했습니다. 같은 출력을 RTTM에서 읽으면 DER이 45.26309%로 0.00056%p 높아집니다. 저장 시각의 반올림으로는 공개값과의 차이를 설명할 수 없습니다. 별도로 CPU에서 처리한 49건 중 48건도 GPU와 RTTM이 같았습니다. [두 전체 원음 실행의 클립별 대조](evidence/inputs/community-ava-independent-trace.json) · [49개 CPU·GPU 출력 대조](evidence/inputs/community-ava-interrupted-control.json) · [공식 배포값](https://huggingface.co/pyannote/speaker-diarization-community-1/blob/3533c8cf8e369892e6b79ff1bf80f7b0286a54ee/README.md)

MSDWild few.val 원음 490개를 두 설치 환경에서 각각 추론하고 공식 benchmark로 채점했습니다. 두 환경에서 DER은 **23.41619%**로 배포값 22.8%보다 **0.61619%p** 높았습니다. 각 파일의 크기와 CRC32를 원 배포 ZIP에 대조했고, 같은 원음을 직접 추론한 두 경로의 화자별 구간은 490건 모두 일치했습니다. 11건에서는 공식 RTTM에 정수 화자 ID와 같은 숫자의 문자열 ID가 하나로 기록됐습니다. 이 RTTM을 읽으면 DER은 23.30500%이고, 서로 다른 화자 ID를 보존해 내보내면 23.41686%입니다. 공식 benchmark는 파일 저장 전 화자 정보를 메모리에 보존해 채점하므로, 이 저장 결함으로는 배포값과의 차이를 설명할 수 없습니다. [첫 환경의 녹음별 채점 성분](evidence/inputs/community-msdwild-native-trace.json) · [독립 환경의 녹음별 채점 성분](evidence/inputs/community-msdwild-independent-trace.json) · [화자 ID와 시간 정밀도의 영향](evidence/inputs/community-msdwild-rttm-labels.json) · [공식 배포값](https://huggingface.co/pyannote/speaker-diarization-community-1/blob/3533c8cf8e369892e6b79ff1bf80f7b0286a54ee/README.md)

AISHELL-4 시험 회의 20개의 첫 번째 마이크를 사용했습니다. 두 독립 환경에서 **DER 11.69114%**를 기록해 공개값 11.7%와 **−0.00886%p** 차이로 재현했습니다. 각 회의의 반올림 전 화자 구간, 채점 성분 및 RTTM 바이트가 20건 모두 일치했습니다. 정답 화자 시간 43,565.36초에서 누락 1,931.08초, 오경보 1,646.91초, 화자 혼동 1,515.30초를 기록했습니다. 저장된 RTTM의 시간 반올림을 반영하면 DER은 11.69161%입니다. [두 원음 실행의 녹음별 대조](evidence/inputs/community-aishell4-pair.json) · [공식 채점 성분](evidence/inputs/community-aishell-independent-trace.json) · [채널 선택과 PCM 검증](evidence/inputs/community-aishell-primary-transport.json)

VoxConverse에서는 배포 ZIP의 WAV 232개를 컨테이너 헤더까지 복원했습니다. 5,015,381,680바이트 전체의 파일별 SHA-256이 원본과 일치했습니다. Community-1의 공식 디코더로 녹음의 시작·중간·끝을 읽었을 때 원본 WAV와 무손실 FLAC 각각에서 비교한 11,136,000개 샘플이 모두 원래 PCM 값과 일치했습니다. 가장 짧은 녹음 `fuzfh`의 원음 파일럿 DER은 11.43253%였습니다. 이 파일럿에 이어 232개 원음의 첫 전체 평가를 완료했습니다(DER 11.14285%). [232개 배포 WAV 해시](evidence/inputs/voxconverse-publisher-wavs.json) · [구간별 디코딩과 파일럿 채점](evidence/inputs/community-vox-publisher-decoding.json)

**DiariZen.** AMI SDM에서 2화자·4화자 중첩 체크포인트의 두 독립 실행은 각각 DER 13.98722%(공개 14.0%), 13.92123%(공개 13.9%)였습니다. 2화자 중첩 모델은 AliMeeting 전체 20개에서 12.48545%(공개 12.5%), NOTSOFAR-1 SC 160개에서 17.88824%(공개 17.9%)를 두 환경에서 재현했습니다. VoxConverse 232건은 두 환경에서 DER 9.18708%(공개 9.2%, −0.01292%p)였습니다. 배포자의 전체 ZIP 체크섬을 확인하고, 232개 원본 WAV와 추론용 FLAC의 PCM 값 2,507,681,792개를 비교했습니다. 다른 값은 0개였습니다. 두 독립 실행이 생성한 232개 RTTM도 모두 바이트 단위로 같았습니다. [원본 WAV 대조](evidence/inputs/voxconverse-original-pcm.json) · [두 실행의 녹음별 증거](evidence/inputs/diarizen-voxconverse-pair.json) [AliMeeting 원음·출력 대조](evidence/inputs/diarizen-alimeeting-pair.json) · [전체 결과](evidence/results.csv)

MSDWild few.val의 490개 원음에서 두 체크포인트의 첫 실행 DER은 2화자 중첩 모델 15.58000%(논문 15.6%, −0.02000%p), 4화자 중첩 모델 15.74921%(논문 15.8%, −0.05079%p)였습니다. 4화자 중첩 모델은 독립 환경에서도 DER 15.74921%였고, 녹음별 RTTM 490개가 전부 바이트 단위로 일치했습니다. 2화자 중첩 모델도 독립 환경에서 DER 15.58000%였습니다. 이 환경은 CPU에서 318개와 GPU에서 172개 원음을 처리했고, 첫 실행과 다른 RTTM은 490개 중 0개였습니다. [2화자 중첩의 전체 원음·출력·독립 채점](evidence/inputs/diarizen-msdwild-pair.json) NOTSOFAR-1 단일 마이크의 2화자 중첩 모델에서는 두 환경이 낸 RTTM 160개가 모두 동일했습니다. [MSDWild 490개의 원음·두 실행의 출력·가중치 SHA-256](evidence/inputs/diarizen-v2-msdwild-pair.json) · [MSDWild 조건별 값](evidence/results.csv) · [NOTSOFAR-1의 녹음별 출력·채점 대조](evidence/inputs/diarizen-nsf-pair.json)

AliMeeting 원거리 마이크 20개에서 4화자 중첩 체크포인트의 DER은 첫 실행 **10.74501%**, 독립 실행 **10.74499%**였습니다. 논문 10.8%와의 차이는 각각 **−0.05499%p**, **−0.05501%p**로 허용 오차에 들었습니다. 독립 실행은 CPU에서 10개, GPU에서 10개를 처리했습니다. 두 실행의 RTTM 19개는 동일했습니다. 나머지 회의 R8006_M8012_MS803에서는 979개 구간 중 한 구간의 시작만 20밀리초 늦어졌고 끝 시각은 같았습니다. [20개 원음·기기·출력·채점 대조](evidence/inputs/diarizen-v2-alimeeting-pair.json)

NOTSOFAR-1 단일 마이크 160개에서 4화자 중첩 모델의 첫 전체 DER은 **16.72902%**로 논문 16.7% 대비 **+0.02902%p**입니다. 독립 실행의 전체 점수는 대기 중입니다. [공식 챌린지 주석의 발화별 검산](evidence/inputs/diarizen-nsf-challenge-eval.json) · [조건별 실측](evidence/results.csv)

VoxConverse v0.3 시험 232개에서 4화자 중첩 체크포인트의 첫 전체 DER은 **9.16202%**였습니다. 논문 9.1%와의 차이는 **+0.06202%p**이며, 독립 재실행값은 대기 중입니다. [체크포인트별 결과](evidence/results.csv)

AISHELL-4 시험 20개에서 4화자 중첩 체크포인트의 DER은 첫 실행 **10.01137%**, 독립 실행 **9.90600%**였습니다. 논문 10.1% 대비 각각 −0.08863%p와 −0.19400%p로 독립 실행이 허용 오차를 벗어났습니다. 같은 원음에서 공식 SoX 명령으로 얻은 두 입력은 732,977,488개 PCM 샘플 중 329,784,930개에서 달랐고 최대 차이는 16비트 PCM 2단위였습니다. L_R004S02C01에서만 두 번째 가설을 대입하면 전체 DER이 0.14852%p 낮아졌습니다. 이 회의에서 추정 화자는 5명에서 6명으로 바뀌었고 정답은 7명이었습니다. [회의별 점수와 단일 회의 교체 검산](evidence/inputs/diarizen-v2-aishell-independent.json) · [20개 입력의 샘플 차이](evidence/inputs/diarizen-v2-sox-dither.json)

AISHELL-4 시험 20개에서 2화자 중첩 모델의 DER은 첫 실행 9.82409%, 독립 실행 9.98412%로 논문 9.8%보다 각각 0.02409%p, 0.18412%p 높았습니다. 같은 8채널 원음에 공식 SoX 변환을 두 번 적용하면 디더 난수가 달라집니다. 한 회의에서 두 파형을 같은 모델에 교차 입력했을 때 겹치는 입력창의 1,105,017프레임 중 3,826개에서 화자 활동 판정이 바뀌었습니다. [SoX 파형 교차 검증](evidence/inputs/diarizen-sox-crossover-cpu.json) · [프레임별 차이](evidence/inputs/diarizen-sox-powerset.json)

RAMC 시험 43건에서는 같은 예측과 평가 시간을 두고 정답 화자 ID만 바꿨습니다. 배포 RTTM의 세 번째 ID에는 음악·웃음·미식별 소리 등 2,358개 구간이 있습니다. 논문은 대화당 두 화자를 명시하지만 저자가 사용한 정답 파일은 미확인입니다. [2화자 중첩 모델 검산](evidence/inputs/diarizen-ramc-label-control-full.json) · [4화자 중첩 모델 검산](evidence/inputs/diarizen-v2-ramc-label-control-full.json)

| DiariZen 체크포인트 | 논문 DER | 배포 RTTM | 차이 | 실제 참가자 두 명 | 차이 |
|---|---:|---:|---:|---:|---:|
| 2화자 중첩 | 11.0% | 11.51613% | +0.51613%p | 11.03924% | +0.03924%p |
| 4화자 중첩 | 11.0% | 11.47436% | +0.47436%p | 10.99602% | −0.00398%p |

**NVIDIA Nemotron 3 Diarization.** AMI 혼합 헤드셋, 네 지연 조건에서 두 독립 실행이 DER과 화자 수 지표를 충족했습니다. 아래 값은 AMI 시험 회의 16개 전체의 결과입니다. 혼합 헤드셋 0.64초에서 화자 수 정확도 81.25%, MAE 0.1875도 배포표와 일치했고 두 실행의 프레임 출력 38,044,800개와 RTTM 16개가 같았습니다. AliMeeting 원거리 마이크의 네 지연 조건도 통과했습니다. NOTSOFAR-1 혼합 헤드셋 30.4초에서는 모든 수치가 일치 범위에 들었으나 입력 혼합 방식은 검증 중입니다. [프레임 출력 검산](evidence/inputs/nemo-ihm-0.64-repeat-frames.json) · [화자 수와 모든 DER](evidence/results.csv)

| 지연 | 혼합 헤드셋 공개 → 관측 (%) | 차이 (%p) | 원거리 단일 마이크 공개 → 관측 (%) | 차이 (%p) |
|---|---:|---:|---:|---:|
| 30.4초 | 9.25 → 9.25659 | +0.00659 | 11.14 → 11.42599 | +0.28599 |
| 1.04초 | 9.48 → 9.50422 | +0.02422 | 12.80 → 12.86302 | +0.06302 |
| 0.64초 (배포표) | 9.62 → 9.59215 | −0.02785 | 13.06 → 12.69799 | −0.36201 |
| 0.32초 | 10.05 → 10.02688 | −0.02312 | 12.95 → 12.89462 | −0.05538 |

SDM 30.4초의 독립 실행도 16개 회의에서 DER 11.42599%(논문 11.14%, +0.28599%p), 화자 수 정확도 81.25%(공개 87.50%, −6.25%p), 화자 수 MAE 0.1875(공개 0.125, +0.0625)를 기록했습니다. 첫 실행과 비교한 화자 후행확률 38,044,800개와 RTTM 16개가 모두 일치했습니다. [회의별 출력 대조](evidence/inputs/nemo-sdm-tiled-repeat-frames.json) · [독립 실행의 배포 채점기 검산](evidence/inputs/nemo-independent-sdm-30.4-native-score.json)

SDM 1.04초에서는 두 실행 모두 DER 12.86302%로 허용 오차에 들었지만, 화자 수를 맞힌 회의는 16개 중 13개(81.25%)로 공개값 14개(87.50%)와 달랐습니다. 화자 수 MAE도 0.25로 공개값 0.125보다 0.125 높아 이 조건의 판정은 `SCORE_MISMATCH`입니다. [화자별 출력 및 독립 실행](evidence/inputs/nemo-sdm-1.04-repeat-frames.json)

AliMeeting 원거리 마이크 시험의 20개 회의를 두 환경에서 원음부터 각각 평가했습니다. 네 조건에서 프레임별 화자 확률 총 133,952,640개와 RTTM 총 80개가 재실행 결과와 일치했습니다. 0.64초와 0.32초에서는 같은 세 회의에서 화자를 한 명씩 더 검출했습니다. [회의별 화자 수와 네 조건의 채점 성분](evidence/inputs/nemo-ali-far-four-latencies.json) · [0.32초 독립 실행의 프레임별 대조](evidence/inputs/nemo-ali-far-0.32-repeat-frames.json)

| AliMeeting 원거리 지연 | 공개 DER | 첫 실행 DER | 독립 실행 DER | 차이 | 화자 수 정확도 · MAE |
|---|---:|---:|---:|---:|---:|
| 30.4초 | 10.47% | 10.47623% | 10.47623% | +0.00623%p | 100% · 0.00 |
| 1.04초 | 10.80% | 10.83777% | 10.83777% | +0.03777%p | 95% · 0.05 |
| 0.64초 | 11.03% | 11.00663% | 11.00663% | −0.02337%p | 85% · 0.15 |
| 0.32초 | 11.60% | 11.62173% | 11.62173% | +0.02173%p | 85% · 0.15 |

0.64초의 DER은 NVIDIA 모델 카드, 다른 세 지연의 DER은 논문 Table 1과 비교했습니다. 마지막 열의 두 지표는 네 지연 모두 모델 카드의 값과 일치합니다. [논문과 모델 카드 기준값](evidence/inputs/nemo-paper-table1.json)

AliMeeting 근접 마이크 혼합음 20개·30.4초에서 두 환경 모두 DER 6.40788%(공개 6.40%, +0.00788%p)를 기록했습니다. 두 실행의 후행확률 33,475,200개와 RTTM 20개가 일치했습니다. 화자 수 정확도는 95%(공개 90%), MAE는 0.05(공개 0.10)였고, 논문에서 사용한 헤드셋 혼합 규칙을 확인하지 못했습니다. [20개 녹음·프레임 비교](evidence/inputs/nemo-ali-near-30.4-repeat-frames.json) · [공식 채점 결과](evidence/inputs/nemo-independent-ali-near-30.4-native-score.json)

AliMeeting 근접 마이크 1.04초에서는 두 환경 모두 DER 6.59751%(공개 6.59%), 화자 수 정확도 85%(공개 85%), 화자 수 MAE 0.15(공개 0.15)였습니다. 두 실행의 후행확률 33,475,200개와 RTTM 20개가 모두 일치했습니다. 근접 마이크의 저자 혼합음은 확인되지 않았습니다. NOTSOFAR-1 혼합 헤드셋 1.04초의 독립 실행도 완료했습니다. DER은 7.62326%(공개 7.70%), 화자 수 정확도 78.75%(공개 79.37%), MAE 0.2125(공개 0.2062)입니다. 두 환경의 후행확률 49,219,584개와 RTTM 160개가 모두 같았습니다. [AliMeeting 프레임 대조](evidence/inputs/nemo-ali-near-1.04-repeat-frames.json) · [NOTSOFAR-1 프레임 대조](evidence/inputs/nemo-nsf-mhm-1.04-repeat-frames.json) · [NVIDIA 모델 카드](https://huggingface.co/nvidia/Nemotron-3-Diarization/blob/52a432672732425e4c19765b9fec9b5810e6f4ba/README.md)

NOTSOFAR-1 단일 마이크 160개·30.4초에서는 두 실행 모두 DER 10.96973%(공개 11.0%, −0.03027%p)였습니다. 화자 수를 맞힌 녹음은 126개로 정확도 78.75%(공개 78.12%, +0.63%p)였고, MAE는 0.2125(공개 0.2188, −0.0063)였습니다. 두 실행의 후행확률 49,219,584개와 RTTM 160개가 일치했습니다. 이 조건은 화자 수 정확도에서 허용 오차를 벗어났습니다. 회의별로 두 단일 마이크를 짝지으면 정답 인원은 같았지만 80개 회의 중 30개에서 추정 인원이 달랐습니다. 동일한 헤드셋 혼합음으로 평가한 80쌍은 매 쌍에서 후행확률과 화자 구간이 일치했습니다. 배포표와 개별 회의를 대조할 저자 예측은 확보하지 못했습니다. [회의별 마이크 대조](evidence/inputs/nemo-nsf-paired-microphones-30.4.json) · [160개 독립 실행의 프레임별 대조](evidence/inputs/nemo-nsf-sc-30.4-repeat-frames.json)

NOTSOFAR-1 단일 마이크 1.04초에서 두 환경이 160건 모두 추론했습니다. DER은 두 환경 모두 12.89691%(공개값 12.77%, +0.12691%p), 화자 수 정확도는 58.75%(공개값 60.62%, −1.87%p), 화자 수 MAE는 0.425명(공개값 0.4062명, +0.0188명)입니다. 세 지표가 사전 허용 오차를 넘었습니다. [독립 원음 추론과 공식 채점](evidence/inputs/nemo-independent-nsf-sc-1.04-native-score.json) · [프레임·화자 수 대조](evidence/inputs/nemo-nsf-sc-1.04-repeat-frames.json)

NOTSOFAR-1 혼합 헤드셋 0.64초에서 두 환경의 전체 160건 DER은 모두 8.09730%(모델 카드 7.99%, +0.10730%p)였습니다. 프레임별 화자 확률 49,219,584개와 RTTM 160개가 두 실행에서 일치했습니다. 화자 수를 맞힌 녹음은 128건(80%), MAE는 0.20이었습니다. 이 입력에서는 각 회의의 헤드셋 혼합음 한 개를 두 장치 식별자에 연결합니다. 80쌍 모두 정답 화자 수와 추정 구간이 쌍 안에서 같았습니다. 따라서 적중 건수와 인원 절대오차의 합은 각각 짝수입니다. 공개 정확도 79.37%와 MAE 0.2062는 160건 기준으로 적중 127건·절대오차 합 33에 해당합니다. 같은 제약은 1.04초에서도 관측됐습니다. 저자 실행의 정확한 혼합음이나 녹음별 추정 인원은 미확인입니다. [두 환경의 프레임·RTTM 대조](evidence/inputs/nemo-nsf-mhm-0.64-repeat-frames.json) · [80쌍의 원음·구간·인원과 배포표 검산](evidence/inputs/nemo-nsf-headset-pair-counts.json) · [공식 추론 기록과 DER 성분](evidence/inputs/nemo-nsf-mhm-0.64-native-score.json)

같은 NOTSOFAR-1 회의 80쌍에서 1.04초 설정으로 마이크 입력을 대조했습니다. 단일 마이크 녹음은 두 장치의 파형과 출력 확률이 80쌍 모두 달랐고, 추정 인원이 같았던 쌍은 43개였습니다. 혼합 헤드셋은 80쌍 모두 파형·확률·추정 인원이 같았습니다. 녹음 160개 기준 인원 적중은 각각 94건과 126건입니다. [입력 마이크별 원음·확률·RTTM 비교](evidence/inputs/nemo-nsf-paired-microphones-1.04.json)

NOTSOFAR-1 혼합 헤드셋 0.32초에서 새로운 독립 실행의 화자별 확률 49,219,584개와 RTTM 160개가 첫 실행과 모두 일치했습니다. 124건에서 화자 수를 맞혔고, 34건에서 1명, 2건에서 2명을 더 검출했습니다. 1,280개 출력 스트림을 확인한 결과 공식 임계값 0.5를 넘긴 스트림과 최종 RTTM의 화자 집합이 160건 모두 같았습니다. 최적 화자 대응 뒤 남은 추가 트랙 38개의 합계 34.20초는 전부 정답 발화 중이었습니다. 같은 헤드셋 원음을 사용한 80쌍의 확률도 24,609,792개 모두 같았습니다. 이 입력으로는 공개 정확도 74.38%가 가리키는 119건의 정답을 얻지 못했습니다. [두 원음 실행의 확률 검증](evidence/inputs/nemo-nsf-mhm-0.32-repeat-frames.json) · [회의별 임계값과 추가 트랙](evidence/inputs/nemo-nsf-mhm-0.32-threshold-tracks.json)

NOTSOFAR-1 단일 마이크 0.32초에서는 160건의 첫 전체 DER이 14.55713%(공개 14.53%, +0.02713%p), 화자 수 정확도는 56.875%(공개 55%, +1.875%p), 화자 수 MAE는 0.45(공개 0.4625, −0.0125)였습니다. AliMeeting 근접 마이크 0.64초에서는 두 환경 모두 DER 6.74491%(공개 6.74%, +0.00491%p), 화자 수 정확도 85%, MAE 0.15였습니다. 후자의 두 화자 수 지표는 모두 공개값과 일치했으며 저자 헤드셋 혼합음은 확보되지 않았습니다. [단일 마이크 전체 결과](evidence/inputs/nemo-nsf-sc-0.32-native-score.json) · [근접 마이크 두 실행 대조](evidence/inputs/nemo-ali-near-0.64-repeat-frames.json)

NOTSOFAR-1 혼합 헤드셋 160건에서 0.32초 지연의 첫 전체 DER은 **8.69976%**(논문 8.65%, **+0.04976%p**)였습니다. 화자 수 정확도는 77.50%(공개 74.38%, +3.12%p), 화자 수 MAE는 0.2375(공개 0.2687, −0.0312)였습니다. 같은 회의의 두 장치 항목은 80쌍 모두 같은 구간과 화자 수를 냈습니다. 실측은 총 124건 적중·38명 절대오차였고, 배포값이 뜻하는 119건·43명과 달랐습니다. [공식 추론 중 DER 검산](evidence/inputs/nemo-nsf-mhm-0.32-native-score.json) · [80쌍의 화자 수 검산](evidence/inputs/nemo-nsf-headset-pair-counts.json)

**기존 PASS 감사에서 판정 하나를 정정했습니다.** NOTSOFAR-1 헤드셋 30.4초는 두 환경 모두 DER 6.84177%(공개 6.77%), 화자 수 정확도 93.75%, MAE 0.0625명입니다. Microsoft 헤드셋 379개로 만든 혼합음은 80개이며 각각 두 장치 ID에 연결됩니다. NVIDIA의 160개 항목별 혼합음이나 생성 명령은 확인하지 못했습니다. 같은 입력 방식을 쓰는 세 지연에서 공개된 화자 수 적중 건수는 이 쌍의 대칭성과 양립하지 않습니다. 원인을 데이터 단계로 단정할 수는 없지만, 30.4초의 수치 일치만으로 공식 입력 동일성을 판정했던 것은 근거가 부족합니다. 이 조건을 포함한 네 지연을 `PROTOCOL_UNVERIFIED`로 기록했고 원음 실행과 측정값은 보존했습니다. [160개 항목과 판단 근거](evidence/inputs/nemo-nsf-mhm-protocol.json) · [기존 20건의 독립 실행 증거](evidence/inputs/reference-20-raw-executions.json)

DIHARD III 전체 259건 중 LDC가 공개한 한 녹음의 원음과 화자 주석을 확인했습니다. DH_EVAL_0002에서 Community-1의 DER은 34.66619%, DiariZen 2·4화자 겹침 체크포인트는 각각 16.96150%, 16.91771%였습니다. LS-EEND의 원음 독립 실행 두 번은 로짓 4,930개가 모두 같았고, 자동 SAD 15.15417%, 정답 SAD 14.38332%였습니다. 일치하는 공식 UEM은 미확보여서 이 예제의 49.31919초 전체를 채점 영역으로 썼습니다. LS-EEND의 조건별 전체 목표에는 논문 Tables IV–VI의 화자 수별 결과와 정답 SAD 조건도 반영했습니다. [녹음·주석 검증](evidence/inputs/dihard-public-recording.json) · [예제 추론·채점 증거](evidence/inputs/dihard-catalog-run-scores.json) · [논문 조건별 목표](evidence/inputs/lseend-real-paper-targets.json)

**LS-EEND.** AMI의 8 kHz 입력 해시와 공식 Lightning의 화자별 로짓은 시험 1,304,928개, 개발 1,392,044개 모두 두 환경에서 같았습니다. 프레임 단위 스트리밍 디코더는 시험 16건에서 DER 21.21458%(논문 대비 +0.45458%p), 개발 18건에서 21.56658%(+0.59658%p)였습니다. 시험에서는 Lightning과 공통인 화자 판정 1,304,928개 중 14개가 달랐고, DER 차이는 +0.00195%p였습니다. 논문에서 사용한 8 kHz 입력의 해시와 Kaldi 전처리 명령은 확인되지 않았습니다. [시험 원음·로짓 검산](evidence/inputs/lseend-native-independent-test.json) · [개발 원음·로짓 검산](evidence/inputs/lseend-native-independent-dev.json) · [시험 스트리밍 경로](evidence/inputs/lseend-streaming-test.json) · [개발 스트리밍 경로](evidence/inputs/lseend-streaming-dev.json)

LS-EEND의 상위 EEND 코드가 합성음에 사용한 SoX 명령을 AMI 개발 분할에서 가장 짧은 IS1008a에 적용했습니다. 기존 변환과 7,550,667개 중 2,540,193개 PCM 샘플이 달랐고 최대 차이는 16비트 정수 7이었습니다. 같은 체크포인트에서 화자 판정 3개가 바뀌었고 DER은 11.67633%에서 11.69290%로 0.01657%p 높아졌습니다. 저자가 AMI에 이 명령을 사용했다는 기록은 찾지 못해 전체 평가 설정은 유지합니다. [파형·특징·로짓·오류 성분](evidence/inputs/lseend-ami-sox-upstream-pilot.json) · [EEND 합성음 변환 코드](https://github.com/hitachi-speech/EEND/blob/b851eecd8d7a966487ed3e4ff934a1581a73cc9e/eend/bin/make_mixture.py#L39)

AMI 개발 녹음 IS1008a의 8 kHz 입력과 체크포인트를 고정하고, 저자 코드가 생략한 STFT 경계 처리 기본값을 검증했습니다. librosa 0.8.1에서 0.9.2와 같은 `constant`를 명시하면 특징 3,256,110개가 모두 동일했습니다. 0.8.1 기본값 `reflect`를 적용하면 특징 3,246,845개와 화자 활동 판정 6개가 바뀌었고 DER은 11.67633%에서 11.70564%로 0.02931%p 높아졌습니다. 저자 요구사항은 librosa 버전을 지정하지 않아 공식 전체 분할의 설정은 유지했습니다. [같은 원음의 특징·로짓·오류 성분](evidence/inputs/lseend-ami-librosa-padding.json) · [공식 환경 명세](https://github.com/Audio-WestlakeU/FS-EEND/blob/adcdde1327bc731cc4e718aa009b8d78317388e5/LS-EEND/requirements.txt)

| AMI 조건 | 논문 DER | 첫 실행 | 독립 실행 | 차이 |
|---|---:|---:|---:|---:|
| 시험 16건 | 20.76% | 21.21262% | 21.21262% | +0.45262%p |
| 개발 18건 | 20.97% | 21.56797% | 21.56797% | +0.59797%p |
| 시험, 정답 발화 활동 | 16.66% | 17.59739% | 17.59739% | +0.93739%p |
| 개발, 정답 발화 활동 | 16.74% | 17.92184% | 17.92184% | +1.18184%p |

에든버러 AMI 서버에서 개발 18개와 시험 16개의 혼합 헤드셋 WAV를 모두 직접 받아 비교했습니다. 34개 모두 파일 SHA-256과 디코딩한 16 kHz PCM의 SHA-256이 일치했습니다. 검증한 분량은 2,157,634,666바이트, 1,078,811,053샘플입니다. LS-EEND 저자가 만든 8 kHz 입력의 해시와 변환 명령은 미확인입니다. [개발·시험 34건의 에든버러 원본 검증](evidence/inputs/ami-both-ihm-edinburgh.json) · [배포 미러와의 대조](evidence/inputs/ami-ihm-34-mirror.json)

같은 원음 34개를 두 환경의 8 kHz 입력·로짓·HDF5 확률·DER 성분까지 연결했습니다. 시험 DER 21.21262%는 미검출 11.37326%p, 오경보 3.76992%p, 화자 혼동 6.06944%p입니다. 개발 DER 21.56797%는 각각 9.70536%p, 5.05544%p, 6.80717%p입니다. 논문 Table VII는 전체 DER만 제공하므로 개별 성분에 논문 대비 차이를 배분할 근거는 없습니다. [조건별 원음 해시와 네 조건의 오류 성분](evidence/inputs/lseend-ami-source-to-score.json)

## 전사·화자 질의응답

DiCoW v3.3의 원거리 AMI·DiariZen 조건은 논문 Table 1에 18.6%, 체크포인트 카드에 18.7%로 표시됩니다. 결과표의 기준은 논문 18.6%입니다. 조회 시점의 EMMA 공개 단일 채널 정답 화자 표에는 별도 모델 SE-DiCoW 한 행이 있었고, 추정 화자 표는 비어 있었습니다. [논문 20개 지표와 배포 카드 대조](evidence/inputs/dicow-published-targets.json) · [논문](https://arxiv.org/abs/2601.19194v1) · [체크포인트 카드](https://huggingface.co/BUT-FIT/DiCoW_v3_3/blob/c34b64d9a9c5148c65fd355bb188d60343a6b44f/README.md)

**DiCoW v3.3 Turbo.** 공식 ASR 디코더는 beam 5, CTC 가중치 0.2, tcpWER 시간 collar 5초를 사용합니다. AMI 16개 회의의 원거리·혼합 헤드셋 조건은 11,589개 정답 구간의 시간, 화자, 단어 및 단어 정렬이 모두 같습니다. EN2002a 한 회의의 정답 7,864단어에 대해 별도 환경에서 cpWER와 tcpWER의 삽입·삭제·치환 수도 검산했습니다. 정답 화자 구간을 사용한 헤드셋 tcpWER는 16.88708%(1,328개 오류), 원거리 마이크는 21.59207%(1,698개)였습니다. 원거리 마이크에 DiariZen 구간을 사용하면 26.85656%(2,112개)였습니다. 혼합 헤드셋의 정답 화자 조건 16건 전체는 89,875단어에서 삽입 1,717개, 삭제 3,517개, 치환 4,643개로 tcpWER 10.98971%를 기록했습니다. 논문 11.0%와 −0.01029%p 차이이며, 별도 환경에서 EMMA 배포 정답과 채점 코드를 적용한 결과도 9,877개 오류로 같습니다. 독립 환경에서 같은 16개 원음을 다시 디코딩한 결과도 tcpWER 10.98971%였고, 회의별 전사 JSON 16개의 SHA-256이 첫 실행과 모두 같았습니다. [두 환경의 녹음별 결과와 오류 대조](evidence/inputs/dicow-ami-ihm-oracle-paired.json) [16건의 원음·가설·채점 내역](evidence/inputs/dicow-ami-ihm-oracle-ctc-all-word-errors.json) · [EMMA 배포 채점 대조](evidence/inputs/dicow-ami-ihm-oracle-ctc-all-emma-score.json) 그 앞단의 화자 마스크 DER은 AMI SDM 전체에서 10.40%(논문 10.4%), LibriSpeechMix 2화자 2,620개에서 13.19%(논문 13.2%)였습니다. [헤드셋 원음과 오류 수](evidence/inputs/dicow-ami-ihm-oracle-ctc-EN2002a-word-errors.json) · [원거리 정답 화자 조건](evidence/inputs/dicow-ami-sdm-oracle-ctc-EN2002a-word-errors.json) · [원거리 DiariZen 화자 조건](evidence/inputs/dicow-ami-sdm-diar-ctc-EN2002a-word-errors.json) · [데이터셋별 화자 마스크](evidence/inputs/dicow-diarization-intermediates.json)

공식 평가 로더는 manifest 순서대로 화자 두 명씩 묶고, 회의가 바뀔 때도 남은 한 명을 다음 화자와 함께 처리합니다. AMI IHM-mix에서 회의마다 배치를 끊으면 원래 32개 배치 중 5개만 같습니다. 따라서 두 번 얻은 10.98971%는 회의별 실행의 관측값으로 보존하고 이 조건을 `PROTOCOL_UNVERIFIED`로 정정했습니다. 처음 두 회의는 공식 배치와 일치했고 세 번째 회의부터 공식 순서로 다시 처리합니다. [공식 로더로 검산한 배치와 첫 불일치](evidence/inputs/dicow-native-batch-order.json)

LibriSpeechMix 1화자에서도 녹음 ID를 정렬하면 전체 1,310개 배치 중 110개가 달라졌습니다. 보존한 manifest의 첫 두 원음을 함께 새로 디코딩한 결과, 이전 배치로 얻은 두 전사와 바이트 단위로 일치했고 71단어에서 오류가 없었습니다. 첫 224개 원음에서 기존 순서와 수정한 순서의 전사 SHA-256이 224개 모두 일치했습니다. 두 순서 모두 5,277단어 중 오류 67개였습니다. 전체 2,620건에 같은 배치 규칙을 적용하고 있습니다. CTC 메모리 수정은 별도 30초 AMI 대조에서 수정 전후 전사와 32개 오류가 일치했습니다. [공식 순서의 첫 원음 두 건](evidence/inputs/dicow-native-order-pilot.json) · [224건의 동일 원음 전사 비교](evidence/inputs/dicow-native-order-prefix-224.json) · [CTC 수정 전후 비교](evidence/inputs/dicow-compact-ctc-group.json)

LibriSpeechMix 공식 준비 명령은 작업자 4개의 완료 순서로 입력 목록을 작성합니다. 이 명령을 두 번 별도 디렉터리에서 실행해 1·2·3화자 분할의 7,860건을 비교했습니다. 무음 패딩에 매번 부여하는 식별자만 제외하면 녹음별 원음 경로, 시각, 화자, 전사와 나머지 입력 필드가 전부 같았습니다. 1화자 분할에서는 두 준비 실행에 공통인 화자 쌍이 1,310개 중 602개였습니다. 이번 두 추론 환경에는 SHA-256으로 고정한 입력 목록을 사용합니다. 논문 실행 당시의 목록 순서는 확인되지 않았습니다. [두 준비 실행의 분할별 해시와 화자 쌍](evidence/inputs/dicow-librispeechmix-preparation-order.json) · [저자의 데이터 준비 명령](https://github.com/BUTSpeechFIT/mt-asr-data-prep/blob/276833f793b77a1e2f25f2509adfcf31a64f57c4/dataset_scripts/prepare_librispeechmix.sh)

DiCoW의 10개 시험 조건에서 화자 마스크 정렬까지 완료했습니다. 조건별 원음 입력은 합계 20,052건이며, 마스크 DER의 논문값 대비 절대 차이는 최대 0.06%p였습니다. LibriSpeechMix 3화자 2,620건의 DER은 21.73%(논문 21.7%, +0.03%p), 평균 화자 수 오차는 0.66870명(논문 0.67명, −0.00130명)이었습니다. 공식 입력을 원발화와 지연으로 복원해 ASR 입력의 680,239,040개 샘플이 모두 일치함을 확인했습니다. 마스크용 16비트 WAV에서 달라진 1,349개 샘플은 모두 표현 범위를 넘은 값이었습니다. 이 지표는 전사 전 단계이며 최종 tcpWER은 조건별로 따로 집계합니다. [10개 조건별 중간값](evidence/inputs/dicow-diarization-intermediates.json) · [3화자 전체 파형 대조](evidence/inputs/dicow-lsmix-3-waveforms.json) · [클리핑 검산](evidence/inputs/dicow-lsmix-3-clipping.json)

DiCoW의 LibriSpeechMix 세 분할과 LibriMix 네 분할에서 공식 ASR 코드가 채점에 넘기는 정답을 EMMA와 대조했습니다. 혼합음 19,860건의 45,720개 구간 모두 화자, 시작·종료 시각, 정규화 전 원문이 일치했습니다. EMMA의 정답 화자용과 추정 화자용 참조 파일도 이 일곱 분할에서 바이트 단위로 일치했습니다. [분할별 정답과 해시](evidence/inputs/dicow-mixture-emma-references.json)

DiCoW 공식 로더에서 같은 녹음의 화자별로 반복하던 특징 추출을 한 번으로 줄였습니다. AMI 및 LibriSpeechMix 1·2·3화자 원음 7건에서 특징 추출 호출이 15회에서 7회로 줄었고, 특징·화자별 STNO 마스크·라벨과 최종 배치 텐서의 해시가 모두 같았습니다. AMI 30초 원음을 공식 beam 5·CTC 0.2로 다시 디코딩했을 때 두 가설 파일이 이전과 바이트 단위로 같았고 tcpWER 오류도 111단어 중 32개로 같았습니다. 이 설정으로 LibriSpeechMix 2화자 전체 2,620건의 순차 평가를 시작했습니다. [입력별 전후 해시](evidence/inputs/dicow-feature-cache-inputs.json) · [원음 디코딩 전후 비교](evidence/inputs/dicow-feature-cache-decode.json)

DiCoW Libri2Mix와 Libri3Mix의 잡음 포함 시험에서 짧은 WHAM! 잡음을 연장한 파일 537개와 489개를 저자의 Lhotse 코드로 복원했습니다. 두 분할의 혼합음 각 3,000개를 원음에서 생성해 화자 분할 당시 실제 WAV의 SHA-256과 대조했고, 6,000개 모두 일치했습니다. [2화자 입력 검산](evidence/inputs/dicow-libri2-both-waveforms.json) · [3화자 입력 검산](evidence/inputs/dicow-libri3-both-waveforms.json)

LS-EEND의 가장 짧은 AMI 개발 녹음 IS1008a를 원음에서 다시 처리해 기존 실행과 8 kHz PCM 및 특징 9,438프레임의 해시가 일치하는지 확인했습니다. 같은 가중치와 특징으로 PyTorch 2.8의 CPU·RTX 5080에서 공식 모델을 실행했습니다. PyTorch 1.13 CPU 출력 대비 로짓의 최대 절대 차이는 각각 0.00001323·0.00798059였고, 37,752개 화자 활성 판정 중 달라진 값은 두 경우 모두 0개였습니다. 저자 Git 이력 208개 커밋의 텍스트 객체 247개에서 리샘플링 관련 명시적 문구는 8 kHz를 지정한 README에서만 확인했습니다. 저자가 AMI 원음에 적용한 변환 명령 또는 변환된 WAV가 여전히 필요합니다. [백엔드별 실측](evidence/inputs/lseend-ami-backend-control.json) · [공개 이력과 저자 답변](evidence/inputs/lseend-ami-release-history.json)

**MOSS-Transcribe-Diarize.** Movies 800개를 논문 부록의 지시문으로 원음부터 전사했습니다. 시간 표식 정답에서 CER 8.18927%(논문 6.36%, +1.82927%p), cpCER 15.85579%(논문 12.76%, +3.09579%p)였습니다. 같은 원음으로 배포된 시간 표식 없는 정답의 값은 각각 8.17030%, 14.46482%입니다. 한 녹음에서 모델이 같은 발화를 반복해 공식 기본 상한인 5,120토큰에 도달했고, 이 녹음이 전체 CER 오류 5,154개 중 1,703개를 차지했습니다. 별도 환경에서 800개 전체를 원음부터 다시 디코딩한 결과 전사 문장 800개가 첫 실행과 모두 일치했습니다. 두 공개 정답 각각의 CER·cpCER도 재실행에서 동일했고, 해당 녹음은 두 번째에도 종료 토큰 없이 5,120토큰 상한에 도달했습니다. [두 독립 실행의 800개 전사와 점수](evidence/inputs/moss-movies-paired-800.json) 빈 정답 16건의 CER 오류 합계는 15개입니다. MeetEval로 두 배포 주석을 다시 채점했을 때 800건 각각의 CER·유효 cpCER 오류 수가 기존 계산과 일치했습니다. 저자의 녹음별 예측은 확인되지 않았습니다. [채점기별 오류 수](evidence/inputs/moss-movies-scorer-parity.json) · [녹음별 오류 기여도](evidence/inputs/moss-movies-error-counts.json) · [두 정답 배포본 대조](evidence/inputs/moss-movies-references.json) · [시간 길이 검산](evidence/inputs/moss-duration-basis.json)

Movies에서 출력 상한에 도달한 한 녹음은 CER와 cpCER에 각각 1,703개 오류를 기여했습니다. 그 한 녹음의 오류가 0개가 된다고 가정해도 다른 799건에 cpCER 오류 8,276개가 남습니다. 전체 정답 62,936자를 유지한 cpCER의 하한은 **13.14987%**입니다. 논문에 표기된 12.76%에 도달하려면 다른 녹음에서도 최소 243개의 문자 오류가 줄어야 합니다. [녹음별 오류 수와 하한 계산](evidence/inputs/moss-movies-error-counts.json)

Movies에서 정규화 후 전사 문자가 모두 맞고 화자 채점이 가능한 239건(15,452자) 중 18건에서 화자별 문자 오류 472개가 발생했습니다. 두 공개 정답의 같은 문자를 사용한 11건에서는 화자 표식의 유무로 cpCER 채점 자격이 달라져 오류 962개와 정답 839자가 한쪽 집계에만 들어갔습니다. 정답 두 버전에서 문자와 화자별 문자열이 모두 같은 784건의 오류 수는 전부 같았습니다. [800건의 전사·화자 배정·정답 버전별 검산](evidence/inputs/moss-movies-speaker-errors.json)

출력 상한에 도달한 Movies 녹음 `val_000145`의 원음, 체크포인트, GPU 오디오 특징, greedy 설정 및 5,120토큰 상한을 고정하고 지시문만 바꿨습니다. Movies 논문 지시문은 5,120토큰을 모두 사용했고 CER·cpCER 오류가 각각 1,703자였습니다. 같은 모델의 시간 표식 지시문은 88토큰에서 EOS로 종료했고 42자 정답에 대한 두 오류 수는 35·54자였습니다. 이 녹음의 반복 출력이 지시문에 따라 달라짐을 확인했습니다. 전체 Movies 공식 점수는 원래 논문 지시문으로 산출했습니다. [두 조건의 입력·종료·채점 기록](evidence/inputs/moss-movies-capped-prompt-control.json)

AliMeeting의 원거리 8채널을 평균해 저장한 20개 FLAC을 독립 환경의 공식 MOSS 오디오 입력기로 읽었습니다. 입력기가 반환한 float32 파형은 620,727,557개 샘플 모두에서 파일에 저장된 24비트 PCM과 정확히 일치했습니다. 이 검사는 전사 전에 수행했으며 전체 CER와 cpCER은 전사 완료 후 집계합니다. [20개 회의별 파형 해시와 최대 오차](evidence/inputs/moss-alimeeting-reader.json)

Podcast 25편의 첫 실행은 CER 31.73456%(논문 5.97%, +25.76456%p), cpCER 32.58155%(7.37%, +25.21155%p)였습니다. 두 지표의 차이는 0.84698%p로 논문의 1.40%p보다 0.55302%p 작았습니다. 마지막 완결 전사와 정답의 종료 시각을 에피소드별로 비교했습니다.

| 마지막 완결 전사와 정답의 시간 차이 | 에피소드 | CER | cpCER | 문자 오류 / 정답 문자 |
|---|---:|---:|---:|---:|
| 60초 이내 | 6 | 14.26266% | 17.01101% | 20,151 / 141,285 |
| 60초 초과 | 19 | 35.27268% | 35.73463% | 246,095 / 697,693 |

요청한 65,536토큰을 소진한 녹음은 없었습니다. 독립 문자 정렬 한 가지에서 삭제 225,747개 중 205,566개가 마지막 완결 전사 시점 이후에 시작하는 정답 구간에 속했습니다. 공식 구간 파서가 끝 시각 없이 남겨 둔 마지막 글자는 19편에서 합계 386자였습니다. 실제 채점기는 이 글자까지 포함했습니다. 이 386자를 모두 제외해도 전체 CER이 달라질 수 있는 상한은 0.04601%p입니다. 협력 프로젝트의 채점값과 부록 정규화 적용값의 CER 차이는 0.00139%p 미만이었습니다. 공개 저장소에서도 긴 전사의 조기 종료가 보고됐습니다. 이번 첫 실행의 마지막 토큰 ID와 논문 실험의 에피소드별 출력은 미확인입니다. [25편의 길이·오류·해시 검산](evidence/inputs/moss-podcast-extent.json) · [OpenMOSS 이슈와 개발자 답변](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize/issues/26#issuecomment-5065836718)

별도 환경에서 첫 Podcast 원음을 다시 추론한 전사문과 구간은 첫 실행과 일치했습니다. GPU 추론의 입력 토큰열 SHA-256은 CPU에서 재생성한 39,270개 토큰의 SHA-256과 같았습니다. 모델은 16,347번째 출력 토큰으로 EOS(151645)를 냈고, 출력 예산 49,189토큰이 남았습니다. 마지막 완결 구간은 2,063.77초, 정답 마지막 구간의 끝은 2,957.94초였습니다. 뒤에 끝 표식 없는 짧은 전사가 남았으며 채점에는 그 텍스트도 포함했습니다. 이 종료 토큰을 관측한 표본은 현재 1편입니다. [독립 원음 추론과 종료 토큰 검산](evidence/inputs/moss-podcast-independent-extent-pilot.json)

SGLang Omni가 별도로 실행한 공개 Podcast 25편에서도 누락 화자 시간이 5시간을 넘었습니다. 두 실행은 같은 채점기 소스, 시간 표식 지시문, 요청 상한 65,536토큰을 사용했습니다. 정답 화자 시간은 모두 65,967.104초였습니다. 같은 채점기로 비교했을 때 이번 원음 추론의 CER / cpCER는 31.73595% / 32.58291%, 공개 CI는 33.09841% / 33.91415%였습니다. 누락 화자 시간은 각각 18,978.205초와 19,872.401초였습니다. 외부 실행도 논문과 큰 차이를 보이지만 공개 집계에는 파일별 원음 해시, 체크포인트 리비전, 예측, 종료 사유가 없어 논문과의 차이가 처음 발생한 지점은 확정할 수 없습니다. [공통 채점기·입력 조건 대조](evidence/inputs/moss-serving-comparison.json) · [SGLang 시험 작업](https://github.com/sgl-project/sglang-omni/actions/runs/39838669448/job/120041188734) · [배포한 Podcast 점수](https://huggingface.co/datasets/ZhuofengLi/sglang-omni-moss-transcribe-diarize-f758-evidence/blob/c9841db65164857ae8e085996b3ef6effe866073/current-20261022/ci-multispeaker-aggregates/moss_transcribe_diarize_googletime_results.json)

Movies에서 SGLang CI는 시간 표식 지시문과 길이에 따른 생성 상한으로 CER 5.88217%, cpCER 13.26745%를 기록했습니다. 이번 논문 지시문과 고정 5,120토큰 조건은 같은 채점기에서 8.16544%, 15.85579%였습니다. 재구축 중 두 지시문으로 모두 전사한 원음 41개를 대조하면 정답이 있는 40개에서 CER는 시간 표식 지시문 6.76706%, 논문 지시문 5.86740%였습니다. 전체 집합의 점수 차이에서 지시문 하나의 기여도는 미확정입니다. [비교 조건과 수치](evidence/inputs/moss-serving-comparison.json) · [배포한 Movies 점수](https://huggingface.co/datasets/ZhuofengLi/sglang-omni-moss-transcribe-diarize-f758-evidence/blob/c9841db65164857ae8e085996b3ef6effe866073/current-20261022/ci-multispeaker-aggregates/moss_transcribe_diarize_results.json)

25개 원음 WAV의 1,066,610,416샘플을 배포 전처리기의 30초 창으로 나누면 2,234개 창입니다. 각 녹음의 전체 길이와 시간 표식으로 복원한 입력 토큰 수가 첫 실행의 25개 기록과 모두 일치했습니다. 첫 녹음의 99개 창으로 검증한 후 나머지 24편도 별도 환경의 공식 CPU 전처리기에 통과시켰습니다. 25편의 입력 토큰열과 창별 오디오 토큰 수가 모두 계산값에 일치했고, 총 536,160,000개 특징값의 에피소드별 SHA-256을 보존했습니다. 원래 GPU 추론에서 기록된 값과 직접 대조한 항목은 입력 토큰 수입니다. [25편의 실제 전처리 출력](evidence/inputs/moss-podcast-frontends.json) [25편의 입력 길이](evidence/inputs/moss-podcast-inputs.json) · [첫 원음의 전체 전처리 검산](evidence/inputs/moss-podcast-inputs-pilot.json)

Dixtral의 공식 Git 이력 54개 커밋에서 서로 다른 텍스트 파일 버전 317개를 검사했습니다. 공개 NSF-QA 데이터셋의 네 리비전에서도 파일 목록을 확인했습니다. 배포 측에서 Gemini 2.5 Flash 판정기에 넘긴 프롬프트와 응답 판독 코드는 확인되지 않았습니다. 이 자산은 Table 4의 내용·감정·성별 정확도에 필요합니다. ROUGE-L 요약은 별도의 네 문항 배치로 진행하고 있습니다. [공식 코드·데이터 배포 이력 검사](evidence/inputs/dixtral-judge-release-history.json)

**Dixtral.** NSF-QA 원음 160개에서 379명과 두 마이크 조건의 요약 758개를 생성했습니다. 한 문항씩 생성한 요약을 참조 5개로 채점한 ROUGE-L은 38.27549점(논문 41.4점, −3.12451점)입니다. 참조별 3,790개 점수를 두 계산법으로 확인한 최대 차이는 1.12×10⁻¹⁶이었습니다. 같은 화자·같은 정답으로 두 마이크 녹음을 모두 GPU에서 처리한 330쌍에서 ROUGE-L의 평균 절대차는 6.25441점이었습니다. Table 4의 내용·감정·성별 질의 12,112개는 별도 평가이며 논문의 Gemini 판정 프롬프트가 공개 자료에서 확인되지 않았습니다. [요약 채점 검산](evidence/inputs/dixtral-summary-rouge.json) · [QA 대상 목록](evidence/inputs/dixtral-eval-roster.json)

요약 758개 중 첫 실행에서 CPU가 맡은 96개를 점검했습니다. 같은 원음·화자·질문의 첫 64개를 별도 GPU 환경에서 다시 생성했을 때 문장이 동일한 경우는 24개였고 이 부분의 ROUGE-L은 36.50708점에서 36.66303점으로 바뀌었습니다. 나머지 GPU 출력 662개를 고정하면, 미검증 CPU 요약 32개가 모두 만점을 받아도 전체 점수의 상한은 40.86167점입니다. 첫 96개의 실행 장치·인코더 배치 차이만으로는 41.4점을 설명할 수 없습니다. 저자의 QA 평가 코드로 원음 한 건의 네 문항을 함께 처리했을 때, 같은 화자의 요약 세 건은 모두 같은 문장으로 생성됐고 참조 5개 중 최고 ROUGE-L은 25.64103점이었습니다. 앞서 한 문항씩 처리한 CPU 경로의 같은 화자는 29.62963점이었습니다. 나머지 한 문항의 생성 문장은 정답과 일치했습니다. 이어 동일 CPU 환경에서 같은 저자 평가기와 동일한 네 문항을 한 건씩 처리했습니다. 배치 크기에 따라 이 화자의 요약 최고 ROUGE-L은 25.64103점(4건)과 33.33333점(1건)으로 달랐고, 나머지 질문의 답변은 같았습니다. 이 대조는 한 화자에 대한 결과입니다. [같은 코드·원음에서 배치만 바꾼 결과](evidence/inputs/dixtral-cpu-native-batch-comparison.json) [네 문항 실제 출력의 해시와 점수](evidence/inputs/dixtral-native-qa-pilot-cpu.json) [64개 질문의 텍스트 해시와 참조별 점수](evidence/inputs/dixtral-summary-device-pairs-64.json) · [네 문항 배치의 원음·순서·범위](evidence/inputs/dixtral-native-qa-protocol.json)

공식 QA 네 문항의 단독 GPU 평가와 같은 원음·가중치·배치를 사용해 블록 단위로 BF16 가중치를 전송했습니다. 디코더 30개 블록만 전송하면 오디오 인코더에서, 인코더 32개 블록을 추가하면 언어 모델에서 GPU 메모리가 소진됐습니다. 입력 임베딩과 출력층도 전송한 세 번째 실행은 답변 JSON 전체가 단독 GPU 실행과 바이트 단위로 같았습니다. 논문 설정을 유지한 평가 시간은 8.7517초와 71.2209초였고 세 번째 실행의 최대 GPU 할당량은 4,522,490,880바이트였습니다. 단독 GPU 파일에는 생성 토큰 ID가 없어 이 비교에서는 공식 채점 입력인 답변을 검증했습니다. [실패한 두 실행과 성공한 파일럿](evidence/inputs/dixtral-staged-qa-pilot.json)

Dixtral의 QA 체크포인트는 논문 Table 3에도 전사 결과가 있습니다. 저자의 ASR 설정에서 확인한 공개 cpWER는 NOTSOFAR-1 24.3%, AMI SDM 19.4%, LibriSpeechMix 1·2·3화자 각각 2.2%·3.1%·5.6%, Mixer 6 채널 4 26.1%입니다. 앞의 다섯 조건의 원음 해시를 검산했습니다. 단일·2·3화자 각각 첫 혼합음을 CPU에서 새로 전사한 결과는 28단어 중 오류 0개, 45단어 중 1개, 52단어 중 2개였습니다. 공식 채점기와 독립 MeetEval에서 오류 성분이 일치했습니다. [원음 3건의 채점 기록](evidence/inputs/dixtral-asr-pilots.json)

AMI 16개 회의를 저자의 300초 분할 도구로 처리한 110개 입력에서 원래 정답 11,589구간의 화자, 단어, 시각이 보존됐습니다. [공식 설정·데이터 검증](evidence/inputs/dixtral-asr-protocol.json)

## 공간 음성 처리

SPATEX의 재생성 장면 중 두 분할은 CPU와 GPU에서 각각 500건씩 원음부터 평가했습니다. matched 분할의 SI-SNRi는 14.41370 / 14.41369 dB로 두 평균의 차이가 0.00001 dB 미만이었습니다. 같은 장면끼리 비교한 최대 차이는 0.30280 dB였습니다. 고정 4마이크 분할은 13.21274 / 13.21344 dB로 논문 12.90 dB보다 각각 0.31274 / 0.31344 dB 높았습니다. 고정 4마이크의 평균 위상차 오차는 0.61342 / 0.61340 rad(논문 0.614), 도달시간차 오차는 4.58333 / 4.62500 µs(논문 5.00)였습니다. 가변 배열 matched의 방위차·5° 이내 보존율은 별도의 공간 평가기로 독립 실행 중입니다. 저자는 원래 2초 WAV를 생성한 뒤 난수 처리 방식이 바뀌었다고 기록했습니다. [500개 matched의 환경별 실측과 장면별 차이](evidence/inputs/spatex-3_var_match-paired-acoustics.json) · [500개 고정 배열의 대조](evidence/inputs/spatex-1_4ch_fixed-paired-acoustics.json) · [저자의 데이터 생성 기록](https://github.com/Wenanzhi/SPATEX/blob/9f9f2b5fe55ddbe15522a45d574526f368a05c48/docs/REPRODUCIBILITY.md)

**SPATEX.** 공개 epoch-85 가중치의 참조 채널 SI-SNRi는 재생성된 500장면씩에서 2–8채널 matched 14.41370 dB(논문 14.23, +0.18370), unmatched 13.47090 dB(논문 13.82, −0.34910), 고정 4채널 평가 13.21274 dB(논문 12.90, +0.31274)였습니다. 가변 채널 두 분할에서 저자 장면별 기록과 새 WAV의 마이크 수가 각각 427/500건 달랐습니다. 저자 6초 데모 세 개의 혼합음·정답 WAV 여섯 파일은 바이트 단위로 복원했고, 새 추론의 18채널 SI-SNRi는 저자 데모값과 최대 0.01429 dB 차이였습니다. 논문 2초 원본 장면과 별도 고정 배열 모델의 epoch-97 가중치는 미확보입니다. [6초 데모의 18채널 검산](evidence/inputs/spatex-author-metrics.json) · [2초 장면별 대조](evidence/inputs/spatex-scene-channels.json) · [가중치 공개 이력](evidence/inputs/spatex-checkpoint-coverage.json)

2–8마이크 matched 500장면의 공간 지표도 두 번째 설치에서 원음부터 측정했습니다. 평균 방위차는 2.56134° / 2.56134°(공개 2.871°, 양쪽 −0.30966°), 5° 이내 보존율은 90.8% / 90.8%(공개 90.4%, 양쪽 +0.4%p)였습니다. 독립 실행은 해당 환경의 기존 436개 원음 추론을 해시로 검증하고 남은 64개를 추론했습니다. 저자 장면 목록과의 마이크 수 차이가 남아 있습니다. [500장면의 독립 비교](evidence/inputs/spatex-matched-doa-independent.json)

SPATEX 논문 소스의 첨부 파일 7개에는 본문·도표·참고문헌·양식이 있고, 본문에서 연결한 배포처는 저자 GitHub입니다. 저자 계정의 공개 저장소 10개 파일 트리와 프로젝트의 이슈·Actions 산출물, Hugging Face 및 Zenodo 제목 검색에서 원본 2초 장면을 찾지 못했습니다. DataCite의 같은 제목 레코드는 논문 DOI 한 건입니다. 초기 공개 커밋에서 저자는 저장한 2초 평가음이 후속 난수 처리 변경보다 앞선다고 명시했습니다. [공개 경로별 조회 결과와 요청할 자산](evidence/inputs/spatex-public-asset-search.json) · [저자 당시 기록](https://github.com/Wenanzhi/SPATEX/blob/9f9f2b5fe55ddbe15522a45d574526f368a05c48/docs/REPRODUCIBILITY.md)

SPATEX 공개 커밋 7개 모두에서 평가 세트 생성 스크립트와 데이터 로더의 Git 객체가 같았습니다. 마지막 세 커밋의 WAV 57개는 모두 6초 데모 경로에 있고, 일곱 커밋에 장면별 생성 메타데이터 또는 평가 세트 압축 파일은 없었습니다. 다른 공개 커밋으로 되돌아가서 원래 생성기를 실행하는 방법은 이 이력에서 확인되지 않았습니다. [커밋별 생성기·WAV·메타데이터 목록](evidence/inputs/spatex-generator-history.json)

장면 ID로 저자의 공개 결과와 이번 출력을 짝지으면, SI-SNRi의 장면별 평균 절대차는 고정 4채널 5.07220 dB, 가변 matched 4.46931 dB였습니다. 이번 두 독립 실행 사이의 같은 통계량은 각각 0.00603 dB, 0.00471 dB였습니다. 고정 4채널의 장면 000358에서 저자의 −25.22330 dB와 이번 13.45435 dB가 가장 크게 갈렸습니다. 같은 장면 ID의 원본 파형을 확보하지 못해 이 녹음의 차이가 발생한 단계를 확정할 수 없습니다. [고정 4채널의 저자·첫 실행·독립 실행 대조](evidence/inputs/spatex-1_4ch_fixed-paired-acoustics.json) · [가변 matched에서 마이크 수별 대조](evidence/inputs/spatex-3_var_match-paired-acoustics.json)

Figure 2의 방향 단서 오차 실험은 저자가 공개한 부호별 표를 기준으로 합니다. 가변 배열 가중치에서 오차 0°·5°·10°·15°의 공개 SI-SNRi는 차례로 12.89836·12.07421·9.11932·4.69989 dB입니다. 재생성한 장면 하나의 +5° 원음 시험에서 SI-SNRi 7.63470 dB와 추출 전후 방위차 2.96320°를 측정했고 저장한 파형으로 두 값을 검산했습니다. 이 단일 장면은 500장면 평균과 직접 비교할 수 없습니다. [저자 부호별 점수와 절댓값별 평균](evidence/inputs/spatex-figure2-targets.json) · [장면 파형에서 재계산한 두 지표](evidence/inputs/spatex-figure2-pilot-wave.json)

가변 배열 체크포인트로 Figure 2의 고정 4마이크 원음 500개를 평가한 결과입니다. 5°·10°·15°마다 두 부호의 전체 실행을 마친 뒤 평균을 표시합니다. 방향 오차 0°의 500개 GPU 출력 파형을 별도 CPU 환경에서 다시 채점한 결과, 장면별 SI-SNRi 최대 차이는 0.000001 dB 미만이었습니다. 별도 CPU 설치에서 같은 500개 혼합음을 원음부터 추론했습니다. SI-SNRi는 GPU 13.21355 dB, CPU 13.21344 dB였고, 방위차는 각각 2.39807°, 2.39821°였습니다. 공개값 12.89836 dB와 2.16607° 대비 CPU 차이는 +0.31508 dB와 +0.23214°입니다. CPU가 앞서 완료한 468건은 이 설치의 원음·출력 해시를 검증했고, 중단됐던 32건을 복구 후 추론했습니다. 저자의 원본 장면과 이번에 생성한 장면의 일치 여부는 미확인입니다. [500개 출력 파형과 채점 대조](evidence/inputs/spatex-figure2-cuda-zero-wave-scores.json)

같은 500장면에서 방향 단서를 −5°와 +5°로 바꿔 원음부터 각각 추론했습니다. 두 부호의 평균 SI-SNRi는 **12.32703 dB**(공개 12.07421, +0.25282 dB), 출력과 정답의 방위차는 **2.57668°**(공개 2.32244°, +0.25424°)였습니다. 0°에서 5°로 바뀔 때 SI-SNRi는 이번 장면에서 0.88652 dB, 저자 장면에서 0.82415 dB 감소했습니다. 두 부호의 출력 파형 1,000개를 별도 환경에서 채점했을 때 장면별 SI-SNRi의 최대 차이는 0.000001 dB 미만이었습니다. [장면별 변화와 저자 곡선 대조](evidence/inputs/spatex-figure2-5-paired-changes.json) · [−5° 출력 검산](evidence/inputs/spatex-figure2-cuda--5-wave-scores.json) · [+5° 출력 검산](evidence/inputs/spatex-figure2-cuda-+5-wave-scores.json)

<!-- spatex-figure2 -->
| 방향 단서 오차 | 지표 | 저자 공개값 | 첫 실행 | 차이 | 독립 실행 | 차이 |
|---:|---|---:|---:|---:|---:|---:|
| 0° | SI-SNRi (dB) | 12.89836 | 13.21355 | +0.31519 | 13.21344 | +0.31508 |
| 0° | 출력과 정답의 방향 차이 (°) | 2.16607 | 2.39807 | +0.23200 | 2.39821 | +0.23213 |
| 5° | SI-SNRi (dB) | 12.07421 | 12.32703 | +0.25282 | 12.32692 | +0.25271 |
| 5° | 출력과 정답의 방향 차이 (°) | 2.32244 | 2.57668 | +0.25424 | 2.57659 | +0.25415 |
| 10° | SI-SNRi (dB) | 9.11932 | 대기 | — | 9.34199 | +0.22266 |
| 10° | 출력과 정답의 방향 차이 (°) | 3.14672 | 대기 | — | 3.45207 | +0.30535 |
| 15° | SI-SNRi (dB) | 4.69989 | 대기 | — | 4.89654 | +0.19664 |
| 15° | 출력과 정답의 방향 차이 (°) | 4.88679 | 대기 | — | 5.21765 | +0.33086 |
<!-- /spatex-figure2 -->

**PhaseCoder.** LOCATA 정적 원음 31개에서는 두 환경의 확률 29,298개가 일치했습니다. 한 화자만 발화한 326구간에서 두 분할에 같은 비중을 주면 논문 부록 B의 마이크 8개 중심에서 계산한 MAE 8.13639°(논문 7.44°, +0.69639°), Acc@10 84.74206%(논문 86.96%, −2.21794%p)였습니다. 이동 원음 8개에서도 확률 28,234개가 일치했고, 발화·위치가 유효한 466구간에서 마이크 중심으로 고친 MAE는 12.48009°(논문 9.85°, +2.63009°)였습니다. 추적 장치 기준점으로 계산한 수정 전 값은 12.58482°였습니다. [이동 음원 8건의 좌표 수정 전후 대조](evidence/inputs/phase-task3-centroid.json) RSL2019 시험 원음 80개의 확률 1,332,432개도 두 실행에서 같았습니다. RSL2019 개발 분할의 첫 원음을 별도 설치 환경에서 직접 가져와 추론한 결과 10프레임의 확률값 380개가 일치했습니다. 전체 개발 분할의 원음 추론은 계속 진행 중입니다. 논문에 사용한 발화 마스크와 다화자 처리 규칙은 미확인입니다. [개발 원음 한 건의 독립 대조](evidence/inputs/phase-rsl-dev-independent-pilot.json) · [정적 LOCATA](evidence/inputs/phase-locata-independent.json) · [이동 LOCATA](evidence/inputs/phase-locata-task3-independent.json) · [RSL2019 마스크별 오차](evidence/diagnostic-results.csv)

기존 LOCATA 진단 채점은 추적 장치의 기준점을 썼습니다. 논문 부록 식 (6)·(7)에 따라 매 추적 시점의 실제 마이크 8개 좌표로 중심을 계산했습니다. 같은 확률 출력과 발화 마스크에서 MAE는 7.92262°에서 8.13639°로 바뀌고 Acc@10은 동일했습니다. 원음 파일에 기록된 프레임 중심 시각도 31건 모두 확인했으며 명목 샘플 시각과의 최대 차이는 0초였습니다. 저자가 사용한 녹음 30건의 목록과 발화 마스크가 필요합니다. [두 환경의 수정 전후 채점](evidence/inputs/phase-locata-centroid-control.json) · [PhaseCoder 부록 B](https://arxiv.org/abs/2601.21124v2)

ICML 최종 논문도 LOCATA Task 1·2에 각각 16건·14건을 명시합니다. 배포본에는 16건·15건이 있고 Task 2에서 실제 발화가 있는 정답 트랙은 2개인 녹음 5건, 3개인 녹음 6건, 4개인 녹음 4건입니다. 누락된 녹음 한 건만으로 차이가 설명되는지 확인하려고, 현재 프레임·채점 규칙을 고정하고 Task 2에서 하나씩 제외하는 15가지 경우를 모두 계산했습니다. MAE와 Acc@10 각각에서 허용치에 드는 경우가 0개였습니다. 실제 저자의 녹음과 프레임 선택은 미확인입니다. [15가지 제외 결과와 VAD 해시](evidence/inputs/phase-static-roster-control.json) · [ICML 출판사와 저자 페이지 조사](evidence/inputs/phase-paper-public-assets.json) · [ICML 최종 논문](https://proceedings.mlr.press/v306/dementyev26a.html)

LOCATA의 Task 1 원음 16개를 모두 유지하고, Task 2 원음 15개에서 하나씩 제외하는 15가지 경우를 검산했습니다. 발화 마스크와 두 분할의 가중치를 고정하면, 논문값과의 절대 차이는 MAE에서 최소 **0.44421°**, Acc@10에서 최소 **1.55942%p**였습니다. 현재 채점 조건에서는 녹음 한 개의 포함 여부만으로 두 지표의 차이를 설명할 수 없습니다. [15가지 목록별 각도 오차와 정확도](evidence/inputs/phase-locata-independent.json)

LOCATA 데이터셋이 제공하는 위치 추적 파일에서 녹음별 회전행렬과 마이크 좌표를 읽어 공식 모델의 위치 임베딩을 다시 계산했습니다. 기존 문서 표의 반올림 좌표와 최대 0.4 mm 차이가 있었습니다. 첫 원음 12프레임에서 확률이 달라진 것을 확인한 뒤, 두 환경에서 정적 원음 31개 전체를 처리했습니다. 각 환경에서 771프레임의 29,298개 확률값이 모두 같았습니다. 반올림 좌표로 얻었던 결과와 비교하면 37개 방향 중 최댓값이 바뀐 프레임은 20개입니다. 같은 326개 발화 구간에서 MAE는 8.13639°에서 **7.92927°**, Acc@10은 84.74206%에서 **84.92725%**가 됐습니다. 논문 대비 +0.48927°와 −2.03275%p이고 저자의 녹음 명단과 마스크는 미확인입니다. [녹음별 좌표·확률·두 환경 검증](evidence/inputs/phase-static-tracked-geometry.json) · [LOCATA 위치 추적 데이터 설명](https://www.lms.tf.fau.de/locata-datasets/)

같은 마이크 좌표 수정을 LOCATA Task 3 첫 원음에서 확인한 뒤 이동 화자 녹음 8개에 적용했습니다. 743프레임의 확률 28,234개가 두 설치 환경에서 일치했습니다. 같은 발화 구간 466개에 대한 MAE는 12.48009°에서 12.25812°로 바뀌어 공개값 9.85°보다 2.40812° 높았습니다. 별도로 정적 녹음에서는 비교 논문 GI-DOAEnet 식 (26)·(27)처럼 먼저 각 녹음을 평균하면 MAE 8.54745°, Acc@10 81.31124%였습니다. PhaseCoder 저자가 적용한 집계 규칙은 미확인입니다. [이동 녹음별 원음·마이크 좌표·두 실행 점수](evidence/inputs/phase-task3-tracked-geometry.json) · [정적 녹음별 가중치 비교](evidence/inputs/phase-static-tracked-geometry.json)

LOCATA 조직위의 MATLAB 코드로 48 kHz 발화 마스크를 120 Hz 위치 추적 시각으로 옮겼습니다. 두 환경에서 얻은 같은 31개 원음의 추론 결과를 이 마스크로 각각 채점했습니다. 창 중심의 실제 오디오 샘플에서 마스크를 읽었을 때와 비교해 평가 대상이 달라진 곳은 평가 분할 Task 2 녹음 10의 한 프레임이었습니다. 327개 구간의 MAE는 7.94368°, Acc@10은 84.76871%였습니다. 이 시간 정렬 차이로 논문값과의 격차를 설명할 수 없습니다. [녹음별 변경과 두 채점 결과](evidence/inputs/phase-locata-challenge-vad-control.json) · [LOCATA 조직위 평가 코드](https://github.com/cevers/sap_locata_eval/blob/2787cdabf21bc96453c0d4f3c66db9c9c9f40434/functions/read_ground_truth.m)

RSL 개발 녹음 중 공개 압축 파일에서 읽은 WAV와 개별 SHA-256이 일치하는 원음을 사용해 독립 환경에서 115건을 추가 추론했습니다. 1,181프레임에서 새로 계산한 방향 확률 44,878개와 네 발화 검출 모드의 마스크가 첫 실행과 모두 일치했습니다. 전체 압축 파일은 스트리밍으로 검증 중입니다. [115개 녹음의 원음·모델·환경·출력 해시](evidence/inputs/phase-rsl-dev-local-independent.json)

**ArrayDPS.** Spatialized WSJ0-2Mix와 3Mix의 원 목록 각 3,000개를 원발화부터 복원했습니다. 2Mix의 모델 입력 SDR, SI-SDR, PESQ, eSTOI 모두 논문 Mixture 행의 표기 정밀도에 맞았습니다. 4마이크·2화자 첫 혼합음에서 400단계 추론 5회 후 선택한 출력은 SDR 10.12805 dB, SI-SDR 9.55078 dB, PESQ 2.66380, eSTOI 0.75169였습니다. 같은 혼합음의 저자 공개 데모는 14.30954 dB, 13.56887 dB, 3.45362, 0.83072였습니다. 4개 표의 첫 실행은 60,000회입니다. 11월 26일 23시 19분에 기수행 추론 31회의 해시를 확인하고 Table 2의 분리 실행과 원음 복원을 재개했습니다. 무압축 float32 예측만 24.20 GB입니다. SMS-WSJ 조건에는 별도로 WSJ0 평가 발화 333개 또는 완성된 혼합음·정답 1,332세트가 필요합니다. [입력과 샘플별 출력 차이](evidence/ARRAYDPS.md) · [실측 기반 실행량](evidence/inputs/arraydps-run-cost.json)

Table 2의 원래 순서대로 처음 10개 혼합음에서 환경당 50회, 총 100회의 400단계 추론을 대조했습니다. 각 혼합음에서 재구성 SNR이 가장 높은 출력을 선택한 SI-SDR 평균은 10.53437 / 12.03198 dB였고, 혼합음별 두 시드 집합 간 차이는 −2.08255~+12.70395 dB였습니다. 다섯 추론 사이 SI-SDR 표준편차의 혼합음별 평균은 3.19241 / 3.11564 dB였습니다. 각각의 50회에 기록된 추론 시간 합계는 2,396.85초와 2,241.61초였습니다. 3,000개 중 앞 10개에서 측정한 변동성이며 전체 Table 2 비교값은 비워 두었습니다. [100개 출력·시드·선택 기준과 네 지표](evidence/inputs/arraydps-table2-paired-first10.json)

저자가 4채널 조건에서 다섯 번의 출력을 모두 공개한 시험 혼합음 5개를 독립 환경에서 400단계씩 25회 분리했습니다. 기준 마이크의 혼합음과 화자 정답은 다섯 건 모두 공개 PCM과 일치했습니다. 같은 기준 마이크로 렌더링한 저자 출력과 비교하면 혼합음별 평균 SI-SDR 차이는 순서대로 −4.57, −8.26, −6.92, −8.28, −8.86 dB였습니다. 두 번째 혼합음에서는 입력·체크포인트·난수 시드를 고정하고 배포 README의 SMS-WSJ 설정을 사용하자 6.64984 dB에서 14.91833 dB로 바뀌었습니다. 여러 설정이 함께 달라집니다. 저자가 Spatialized WSJ0 Table 2에 사용한 설정을 확인할 때까지 이 값은 3,000개 전체의 재현 성능에 포함하지 않습니다. [공개 파형 25쌍과 독립 추론 25회의 대조](evidence/inputs/arraydps-five-author-observations.json)

Table 2의 첫 혼합음에서 두 별도 설치 환경이 각각 다른 사전 지정 시드로 400단계 분리를 5회씩 실행했습니다. 재구성 SNR로 선택한 SI-SDR은 첫 환경 9.55078 dB, 독립 환경 8.68211 dB였고, 각 환경의 5회 평균과 표본 표준편차는 9.05491 ± 0.48408 dB와 8.90598 ± 0.38180 dB였습니다. 원음 3,000건 중 1건에서 확인한 변동입니다. 저자의 실행 시드는 미확인입니다. [두 환경의 시드·분리 출력 해시·네 지표](evidence/inputs/arraydps-table2-first-draws-pair.json)

ArrayDPS 2화자 분할을 다시 복원한 후 혼합음 3,000개와 화자별 정답 6,000개의 파일 SHA-256 및 디코딩한 정수 PCM 해시를 최초 클린 생성 기록과 대조했습니다. 9,000개 파일의 PCM 값 833,918,826개가 동일했습니다. 대표표의 분리 SI-SDR은 3,000개 전체의 5회 추론이 끝나야 집계합니다. [복원된 전체 입력 검증](evidence/inputs/arraydps-2mix-restored-pcm.json)

### LS-EEND 4화자 예제의 체크포인트 로딩 수정

4화자 합성 평가의 공식 코드가 공개 체크포인트의 디코더 키 56개를 읽지 못하는 오류를 재현했습니다. 저자의 스트리밍 진입점과 동일한 이름 변환을 적용하고 엄격한 키 일치 검사를 통과시켰습니다. 두 독립 환경에서 8 kHz 원본 2개를 각각 처리했습니다. 특징, 정답, 로짓 및 37,998개 출력 확률이 모두 같았습니다. 0.25초 칼라와 길이 11의 중앙값 필터를 적용한 공식 DER은 양쪽 모두 1.02119%였고, 채점 분모 24,775에서 누락 144, 오경보 109, 화자 혼동 0이었습니다. 논문은 4화자 시험 500개에서 8.34%를 보고하며 공개한 두 예제만의 점수는 제시하지 않습니다. [가중치 키와 실행별 검증](evidence/inputs/lseend-simulation-two-examples.json) · [저자의 디코더 이름 변환](https://github.com/Audio-WestlakeU/FS-EEND/blob/adcdde1327bc731cc4e718aa009b8d78317388e5/LS-EEND/streaming_infer_dia.py#L128-L130)

저자의 스트리밍 RTTM이 있는 176번 녹음에서 공식 합성 평가 로더는 끝의 147샘플을 제외해 1,920프레임을 생성했고, 스트리밍 로더는 1,921프레임을 생성했습니다. 같은 1,920프레임의 화자별 판단 17,280개는 저자 RTTM과 모두 같았고 마지막 화자 구간의 끝만 0.1초 짧았습니다. 두 예제 모두 원음의 남은 샘플과 읽기 정밀도를 통제하자 저장된 공식 평가 특징을 정확히 복원했습니다. Hitachi가 배포한 혼합 레시피와 Kaldi 분할기를 실행해 77번·176번의 작업 번호 16·36도 확인했습니다. 해당 레시피의 기본 분할은 훈련·검증이며 LS-EEND 시험용 원발화 목록과 500개 혼합 설정이 여전히 필요합니다. [특징·RTTM 대조](evidence/inputs/lseend-simulation-published-boundaries.json) · [분할기 검증](evidence/inputs/lseend-simulation-source-recipe.json) · [상위 데이터 레시피](https://github.com/hitachi-speech/EEND/blob/b851eecd8d7a966487ed3e4ff934a1581a73cc9e/egs/callhome/v1/run_prepare_shared.sh)

SPATEX의 2초 unmatched 평가 500개에 대해 원발화 1,391개를 해시로 기록하고, 배열을 만드는 시점까지 공식 생성기를 실행했습니다. 복원한 시드에서는 저자의 CSV와 마이크 수가 다른 장면이 427개에서 0개로 줄었습니다. 생성된 배열은 sparse 247개와 random 253개입니다. 2초 장면의 원래 마이크 좌표와 혼합음 해시는 저자 CSV에 없습니다. [500개 장면별 입력과 결과](evidence/inputs/spatex-unmatched-geometry-roster-500.json)

MOSS Movies의 네이티브 서빙 진입점은 공개 모델을 초기화하면서 CUTLASS 모듈을 가져오지 못해 첫 요청 전에 종료됐습니다. SGLang 0.5.22가 지정한 NVIDIA CUTLASS 4.8.0 패키지와 모듈 경로를 복원해 해당 생성자가 사용하는 커널을 포함한 모듈 4개의 import와 소스 해시를 검증했습니다. 이 검사는 Movies 전사의 실측값이나 독립 실행 수에 포함하지 않았습니다. [실패 로그와 수정 검증](evidence/inputs/moss-native-serving-startup.json)

### RSL2019 공개 도표와 NOTSOFAR 입력 대조

PhaseCoder 최종 논문 두 그림에서 같은 점 256개의 거리와 방위각을 짝지었습니다. 100 cm에서 129개, 150 cm에서 127개이며, 126개의 방위각은 모델의 10° 격자 중간에 있습니다. 서로 다른 거리·방위각 조합 119개는 공개 개발 녹음에서 모두 찾았습니다. 그림의 223개 점은 공개 시험 녹음 80개의 거리·방위각 범주 20개 밖에 있습니다. 그림에는 녹음 ID와 프레임별 발화 구간이 없어 표의 시험 목록을 특정할 수 없습니다. 개발 녹음에서는 두 환경이 원음부터 처리한 13,325건의 방향 확률 4,080,136개와 발화 마스크가 일치했습니다. [발표 논문](https://proceedings.mlr.press/v306/dementyev26a.html) · [점별 복원값](evidence/inputs/phase-rsl-published-embeddings.json) · [원음별 독립 대조](evidence/inputs/phase-rsl-dev-overlap-13325.json)

Nemotron NOTSOFAR 0.64초 조건에서는 회의 80개마다 두 장비의 입력을 비교했습니다. 단일 채널에서는 80쌍 모두 원음과 화자 확률이 달랐고 41쌍에서 추정 화자 수가 같았습니다. 헤드셋 믹스에서는 80쌍 모두 같은 원음·확률·구간이었고, 160건 중 128건은 정답 화자 수와 일치했으며 32건은 한 명 많았습니다. 단일 채널의 정답 일치는 87/160(54.375%)으로 공개값 55.00%보다 0.625%p 낮습니다. 저자의 녹음별 추정값이 없어 어느 녹음에서 차이가 생겼는지는 확정할 수 없습니다. [마이크별 원음·확률·RTTM 비교](evidence/inputs/nemo-nsf-paired-microphones-0.64.json)

### SPATEX matched 500장면과 공식 배치 크기 대조

같은 matched 원음 8개와 체크포인트에서 GPU의 공식 혼합정밀도 추론을 비교했습니다. 배치 8과 배치 2의 SI-SNRi 차이는 평균 **−0.03508 dB**, 장면별 절댓값은 최대 **0.19310 dB**였습니다. 장면 000003의 GCC-PHAT 지연 차이는 배치 2에서 0 µs, 배치 8에서 8.92857 µs였고 저자의 CSV는 8.92857 µs입니다. 공개 음향 평가 프로그램의 기본 배치는 8이고 방향 보존 평가 프로그램의 기본 배치는 2입니다. 논문 결과표의 배치 크기와 정밀도 조합은 공개 기록에서 특정되지 않습니다. [GPU 장면별 대조](evidence/inputs/spatex-batch-control-cuda.json) · [저자의 평가 실행 코드](https://github.com/Wenanzhi/SPATEX/blob/9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05/src/training/run_testsets.py) · [저자의 결과표 출처 설명](https://github.com/Wenanzhi/SPATEX/blob/9f9f2b5fe55ddbe15522a45d574526f368a05c48/docs/REPRODUCIBILITY.md)

CPU에서 앞의 8개를 저자 프로그램 기본 배치 크기 8로 원음부터 다시 실행했습니다. 배치 크기 2에서 얻은 같은 장면과 비교하면 장면별 SI-SNRi 차이는 최대 **0.000032 dB**, 출력 파형의 최대 절대차는 **0.00000643**이었습니다. 이 통제의 범위는 해당 CPU 환경과 8개 장면입니다. 저자도 과거 결과표의 배치 크기와 정밀도를 특정하지 않았습니다. [배치별 입력·출력·체크포인트 해시](evidence/inputs/spatex-batch-control-cpu.json) · [저자 재현 문서](https://github.com/Wenanzhi/SPATEX/blob/9f9f2b5/docs/REPRODUCIBILITY.md)

### MOSS 회의 원음의 독립 추론

AISHELL-4 시험 20개 중 배포 순서 앞의 3개를 공식 8채널 FLAC에서 각각 추론했습니다. 생성 토큰 37,048개가 두 환경에서 같았고, 양쪽 모두 CER **10.71549%**, cpCER **10.95062%**였습니다. AliMeeting 원거리 시험 20개 중 앞의 5개는 생성 토큰 158,384개와 다섯 종료 위치가 같았습니다. 두 환경에서 CER **27.81598%**, cpCER **21.10423%**를 기록했습니다. 각 부분집합의 논문값이 없어 전체 점수와의 차이는 계산하지 않았습니다. [AISHELL-4 입력과 채점](evidence/inputs/moss-aishell-original-first-3-pair.json) · [AliMeeting 입력과 채점](evidence/inputs/moss-alimeeting-first-5-pair.json)

### ArrayDPS 분리 연산과 SMS-WSJ 필터

원음의 첫 1.024초와 이미 지정된 두 난수 시드를 사용해 확산 400단계 중 첫 단계의 조건부 점수를 대조했습니다. 두 시행을 하나의 배치로 합치면 원래 코드가 두 시행을 함께 정규화해 32,768개 값 전부가 달라졌고, 최대 차이는 17.85582였습니다. 시행별 정규화를 적용해도 최대 차이가 0.00001145였고, 정규화 이전의 잡음 제거기 출력부터 수치 차이가 있었습니다. 전체 분리에는 공식 단일 시행 경로를 유지합니다. [원음 해시와 최초 차이](evidence/inputs/arraydps-trial-batch-first-score-cpu.json)

SMS-WSJ의 공식 여섯 채널 필터 네 개를 담은 전송 시험에서 압축 구간 재요청을 수정했습니다. 두 파일에 걸친 입력에서 요청은 298회에서 23회로, 전송량은 1,194,222,823바이트에서 89,790,583바이트로 줄었습니다. 추출한 필터 해시는 같았고, 64번째 항목에서 중단한 뒤 재개해도 같았습니다. 실제 Zenodo 압축 파일에서도 처음 16개 항목을 읽고 재시작 인덱스를 기록했습니다. 여기까지의 항목은 검증 분할에 있습니다. [전송량·해시·재개 검증](evidence/inputs/arraydps-sms-range-cache-control.json) · [실제 수집 실행 기록](evidence/inputs/arraydps-sms-range-handoff.json) · [공식 필터 배포처](https://zenodo.org/records/3517889)

## 검증 및 실행 기록

11월 26일 23시 02분 기준 DiCoW 단일 화자 원음은 2,620건 중 448건을 처리했습니다. 혼합음 일곱 분할 19,860건의 첫 실행에는 정답 화자 45,720건, DiariZen 추정 화자 38,165건의 전사가 필요합니다. 독립 환경에서도 추정 화자 수가 같다고 가정하면 167,322건이 남습니다. 단일 화자 32건당 초기 11개 그룹의 중앙값은 188초, 다른 GPU 작업 두 개와 함께 실행한 두 그룹의 평균은 494초였습니다. 두 처리 속도를 각각 적용한 예상은 약 11.4일과 29.9일입니다. 화자 수와 녹음 길이가 달라지면 속도도 달라지며, 추정 범위는 혼합음 일곱 분할의 처리 시간만 포함합니다. [분할별 전사 수, 실측 시간과 계산 방식](evidence/inputs/dicow-mixture-runtime-estimate.json)

기존 구현은 `/home/yereum/baseline-snapshot-20261125-Wd5Cwo`에 백업했고, 원래 Git HEAD `1422325c48361e3fbfa67538d5831c5edb525ceb`와 실험 저장소를 검증했습니다. 새 결과의 실행 명령, 환경별 패키지, 소스·체크포인트 해시와 수정 diff를 보존했습니다. [백업 검증](evidence/backup.json) · [모델별 실행 명령](README.md) · [가중치 SHA-256](evidence/CATALOG.md) · [설치 환경](evidence/environments) · [공식 코드 수정 diff](patches)

공유 NOTSOFAR-1 데이터는 DiariZen, DiCoW, Nemotron, Dixtral NSF-QA 평가에 사용하고 있습니다. 분할·주석·라이선스 또는 평가 도구가 확인되지 않은 조건은 결과표에 사유를 기록했습니다. CALLHOME과 DIHARD 등에서 접근할 수 없던 원음, DiCoW 및 SPATEX에 사용한 LibriSpeech 원본 2,620개의 파일 검산, 수정 전후의 단계별 진단값도 별도로 열람할 수 있습니다. [접근 확인 기록](evidence/ACCESS.md) · [LibriSpeech 배포 파일 2,712개 검산](evidence/inputs/librispeech-test-clean.json) · [수정 전후 및 중간 출력 기록](RUN_NOTES.md) · [사전 판정 기준](PROTOCOL.md)
