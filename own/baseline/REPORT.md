# 공식 베이스라인 재현 결과

[모델별 검증 단위 수](evidence/model-status.csv) · [조건별 관측값, 공개값, 차이와 독립 실행값](evidence/results.csv) · [소스 커밋과 가중치 SHA-256](evidence/CATALOG.md) · [실행 로그, RTTM, 설정 및 입력 해시](evidence/execution.tar.gz) · [대용량 출력 해시](evidence/output-files.json)

현재 10종 중 논문 전체 또는 배포 성능표 전체를 입증한 모델은 0개입니다. 조건별 성공은 모델별 표에서 별도 집계합니다.

이 보고서의 관측값은 초기화 후 원본 음성에 모델을 적용한 결과입니다. 기존 코드는 검증한 [외부 백업](evidence/backup.json)에 보존했습니다. 새 환경과 원본 출력은 `/home/yereum/speech-official-XyMSS1`에 있습니다. 배포 시점 실행을 증명하는 원 논문의 커밋이 기재되지 않은 모델은 검증표에 실제 사용한 공식 커밋을 기록했습니다. 허용 오차는 첫 전체 평가 전에 [판정 기준](PROTOCOL.md)으로 고정했습니다.

| 모델 | 검증 결과와 차이의 근거 |
|---|---|
| pyannote Community-1 | AMI의 공식 테스트 회의 16개, only_words RTTM, 공식 UEM, collar 0, 겹침 포함. SDM 19.90953%와 혼합 헤드셋 17.04934%를 관측했습니다. 비교값은 모델 배포 카드의 19.9%와 17.0%입니다. 두 조건 모두 별도 설치 환경에서 원음 16개씩 다시 추론해 동일한 DER을 얻었습니다. SDM은 공식 greedy 채점기를 포함한 추가 독립 원음 실행에서도 19.90953%를 확인했습니다. 혼합 헤드셋 WAV 16개는 추가 배포처의 LFS SHA-256과도 일치합니다. |
| DiariZen | WavLM-Large 80% 16초 모델과 WeSpeaker 임베딩을 사용했습니다. GPU batch 32에서 메모리 부족이 발생했습니다. batch 4로 바꿔 공식 예제와 첫 전체 회의 EN2002b의 RTTM이 저자 버전 CPU 출력과 바이트 단위로 일치하는지 확인했습니다. AMI 전체 bundled dscore의 OVERALL DER은 13.98722%로, 공개 14.0%와 −0.01278%p 차이입니다. AliMeeting 20회 전체 DER은 12.48545%로 공개 12.5%와 −0.01455%p 차이입니다. 두 분할의 독립 검증 상태는 CSV에 기록합니다. |
| DiCoW v3.3 Turbo | AMI 원본 수동 주석 1.6.2와 NOTSOFAR-1 160개 원본 단일채널 녹음으로 공식 cutset을 생성했습니다. 저자 예제와 beam 5 원음 소규모 디코딩 및 5초 tcpWER 채점을 실행했습니다. 논문 경로는 TS-ASR의 beam 5, CTC 0.2와 5초 collar tcpWER를 사용합니다. decode-only의 불필요한 학습 데이터 로딩 수정 및 예제 타임스탬프 수정 diff를 보존했습니다. |
| NVIDIA Nemotron 3 Diarization | AMI 혼합 헤드셋 30.4초에서 독립 환경 두 곳이 각각 DER 9.25659%, SCA 87.50%, 화자 수 MAE 0.125를 기록했습니다. 공개 DER은 9.25%입니다. 1.04초에서도 독립 두 실행의 DER 9.50422%, SCA 81.25%, MAE 0.1875가 세 기준을 통과했습니다. NOTSOFAR-1 단일채널 160개 회의·장치 쌍의 30.4초 조건은 DER 10.96973%로 공개 11.00%에 가깝지만 SCA는 78.75%로 공개 78.12%와 달랐습니다. 같은 지연 시간의 SDM에서 공개 11.14% 대비 11.42599%이며 SCA도 6.25%p 차이 납니다. 공개 기준 레이블, 회의별 원음 및 추론 설정은 확보했습니다. 저자의 회의별 예측과의 최초 수치 불일치 위치는 미확정입니다. NOTSOFAR-1 혼합 헤드셋 160조건의 DER은 6.84177%, 공개 6.77%입니다. 메모리에 맞춰 공식 특징 추출기의 배치 분할 한계를 36,000초에서 3,000초로 조정했습니다. 길이가 다른 원음 2개에 대한 직접 추출과 분할 추출의 특징값 및 패딩 차이는 0이었습니다. |
| LS-EEND | AMI 전체 DER 21.21262%, 논문 20.76%, 차이 +0.45262%p입니다. 공식 예제 RTTM 일치, 논문 시기 커밋과 현재 소스의 IS1009a logits 최대 차이 0을 확인했습니다. AMI 개발 분할 18개의 DER은 21.56797%로 공개 20.97%보다 0.59797%p 높습니다. 시험·개발 분할의 원음 길이와 겹침 비율은 원 논문 Table II의 보고값과 대조했습니다. 시험한 입력 전처리에서 저자가 사용한 Kaldi wav.scp 및 중간 특징과의 일치 여부는 미확정입니다. |
| MOSS-Transcribe-Diarize | 0.9B 모델과 v7 논문을 비교합니다. 공식 AISHELL-4 20개 8채널의 논문 지정 채널 평균과 협력 프로젝트가 공개한 입력을 대조했습니다. SGLang 입력 20개 모두 전체 PCM이 1번 채널과 일치합니다. Podcast 25개에서 마지막 자막 시각의 최솟값·평균·최댓값과 화자 수 범위가 논문과 일치합니다. Movies의 유효 주석 784개에서 최단·최장 길이 및 화자 수 범위가 일치하고 평균 11.600초는 공개 11.526초와 차이가 있습니다. 서로 다른 전처리에서 얻은 점수는 따로 관리합니다. |
| SPATEX | 공식 epoch 85, 공식 생성기, 검증된 LibriSpeech test-clean을 썼습니다. 2–8마이크 matched 500장면의 참조 채널 SI-SNRi는 14.41370 dB, 논문 14.23 dB입니다. 같은 크기의 unmatched 500장면에서는 13.47090 dB로 공개 13.82 dB보다 0.34910 dB 낮았습니다. 고정 4마이크 500장면에서 같은 variable-array 가중치는 13.21274 dB였습니다. 2–8마이크 matched 500장면에서 추출 전후의 방향 변화인 DOA drift는 2.56134°(논문 2.871°), 변화가 5° 이내인 비율은 90.8%(논문 90.4%)였습니다. 저자는 재생성 결과와 논문 채점 WAV의 바이트 일치를 확인하지 않았다고 명시했습니다. 9–10마이크 세트와 고정 배열 전용 가중치는 해당 배포본에 없습니다. |
| Dixtral (QA) | NSF-QA 공개 eval 원음, 질문과 요약 참조를 확보했습니다. 3개 배포 커밋의 eval 질문 파일은 같은 Git blob입니다. 논문 Table 1의 entity 1,092문항, yes/no 1,515문항에 대해 공개 파일에서는 1,087개와 1,510개를 확인했습니다. 코드의 compute_qa_metrics는 예측을 저장하고 점수 사전을 비웁니다. 논문이 사용한 질문 ID 및 판정 결과가 필요합니다. 요약은 별도 조건으로 379화자 × 2기기와 5개 참조를 검사합니다. |
| PhaseCoder | 공개 OCDBT 트리를 실제 가중치 키·shape·dtype로 복구했습니다. 프레임 우선 토큰 순서와 마이크 위치 임베딩 순서의 불일치를 2프레임 × 3마이크 시험으로 검출·수정했습니다. 클린 환경 재실행과 LOCATA 원음 31건의 전체 프레임 추론을 기록했습니다. 배포 task 1/2는 16+15개이고 논문은 16+14개입니다. 제외한 녹음 및 다중 화자 프레임의 정답 대응이 미확정입니다. 실제 로드된 95개 텐서 모두 원본 저장소와 바이트 일치했습니다. 원본 VAD상 화자가 하나인 326개 프레임 중심에서 326회 모두 음원 없음 클래스가 가장 컸습니다. 이 관측에서는 각도 MAE를 계산할 수 없습니다. |
| ArrayDPS | SMS-WSJ 1,332개는 원음 접근이 차단되어 있습니다. Spatialized WSJ0-2Mix·3Mix의 공식 목록·방 배치·검산용 다채널 WAV를 확보했습니다. 공식 EMA 텐서 434개를 대조했고, 원발화에서 만든 2화자 녹음 5개와 화자별 정답 10개가 저자 데모와 PCM 단위로 일치했습니다. [자산·코드·조건 검증](evidence/ARRAYDPS.md) |

`FULLY_REPRODUCED`는 CSV의 개별 조건에만 부여합니다. 열에 관측값이 비어 있으면 공개값을 실제 점수로 사용하지 않았습니다. `SCORE_MISMATCH`는 전체 실행과 공개값의 차이, `BLOCKED`는 특정 필수 자산 또는 프로토콜을 확인할 수 없는 상태, `NOT_EVALUATED`는 유효한 전체 점수를 아직 산출하지 않은 상태입니다.

라이선스가 필요한 평가 음원의 공식 배포 경로와 작업 환경에서 확인한 접근 상태를 [원음 배포표](evidence/ACCESS.md)에 기록했습니다.

공개 버전 3.1의 평가 예측·회의별 점수로 AMI, AISHELL-4, AliMeeting 평가 영역과 주석을 별도 점검했습니다. 72개 회의에서 공개된 총 참조 발화 시간과의 차이는 최대 0.0041초였고, DER은 최대 0.0057%p 차이였습니다. Community-1 관측값은 별도로 새로 생성한 출력에서 계산했습니다. [프로토콜 대조 기록](evidence/inputs/pyannote-scorer-protocol.json)

DiariZen의 AMI SDM을 별도 설치 환경에서 원음부터 재실행한 DER은 13.98722%입니다. Table 8의 2화자 중첩용 체크포인트와 4화자 중첩용 체크포인트를 구분해 각각 8개 데이터셋을 추적합니다. AISHELL-4의 30초 입력에서 기존 FFmpeg 평균과 저자 지정 SoX 출력이 480,000개 중 160,983개 샘플에서 달랐습니다. 변경 전 출력과 중단 시점, 실제 SoX 명령 및 원음·단일채널 해시를 보존했습니다. [전처리 대조](evidence/inputs/diarizen-aishell-preprocessing.json)

DiCoW에서 재구성한 AMI 두 채널은 각 11,589개 구간, NOTSOFAR-1은 38,662개 구간에서 저자가 별도로 배포한 EMMA 정답과 화자·시각·정규화된 텍스트가 모두 일치했습니다. 원 코드의 전체 AMI 첫 회의에서 5-beam CTC 상태 갱신 중 1.45 GiB 임시 할당이 실패했습니다. 수정은 점수가 계산된 후보의 상태만 같은 인덱스에 기록합니다. CPU·GPU에서 활성 빔 전체·일부·없음의 세 경우에 갱신 전후 모든 텐서 원소가 같았습니다. 전체 tcpWER은 디코더 출력이 전 회의에 있을 때만 기록합니다. [정답 대조](evidence/inputs/dicow-reference-comparison.json) · [메모리 수정](patches/dicow-ctc-state-memory.patch)

Community-1의 AliMeeting 채널 1 전체 DER은 21.14767%로 공개 20.3%와 0.84767%p 차이가 났습니다. AVA-AVD에서는 저자의 영상 18개와 54개 클립의 정답을 확보했습니다. 앞선 pyannote 배포의 공개 RTTM을 이용해 첫 발화부터 자르는 자료 저자 레시피와 5분 고정 평가창을 대조했습니다. 5분 평가창과 배포 코드의 greedy 화자 대응을 적용했을 때, 54개 클립의 공개값 대비 최대 DER 차이는 0.01298%p였습니다. AMI 두 채널의 첫 실행·독립 실행과 AliMeeting에서 greedy 채점 결과는 기존 관측값과 동일했습니다. 공식 채점기를 포함한 독립 원음 실행도 별도로 기록합니다. [54개 클립별 차이](evidence/inputs/ava-windows.json)

DiCoW의 합성 조건 7개에서 원음과 저자 메타데이터로 재구성한 19,860개 혼합음의 정답 45,720개 구간을 독립 공개 정답과 대조했습니다. 모든 구간의 녹음·화자·시작·끝·채점용 텍스트가 일치했습니다. [합성 분할별 대조](evidence/inputs/dicow-synthetic-references.json)

PhaseCoder의 마이크 위치 방송 순서를 배포본 그대로 둔 원음 실행도 별도로 수행했습니다. 동일한 LOCATA 31개 녹음에서 단일 활성 화자가 있는 프레임 중심 326개 중 34개에 방향을 출력했습니다. task 1에서는 248개 중 24개, task 2에서는 78개 중 10개였습니다. 원래 순서에서도 두 태스크 모두 이 진단 집합의 10도 이내 정답은 0개였습니다. 변경한 순서에서는 326개 모두 음원 없음이었습니다. 논문과 같은 평가 대상 녹음과 VAD 판정 규칙이 미확인인 상태에서 이 진단값을 논문 MAE로 대체하지 않았습니다. [동일 원음의 위치 임베딩 대조](evidence/inputs/phase-real-geometry.json)

DiCoW의 AMI SDM에서 저자의 마스크 정렬 프로그램이 출력한 중간 DER은 10.40%, MSCE는 0.375입니다. 논문 Table 1의 중간값은 각각 10.4%, 0.38입니다. NOTSOFAR-1의 160개 원음에서도 마스크 DER 12.63%, MSCE 0.36875를 얻었습니다. 논문 중간값은 12.6%, 0.37입니다. 음성 인식의 최종 tcpWER은 별도 조건으로 기록했습니다. [마스크 중간 출력](evidence/inputs/dicow-diarization-intermediates.json)

DiariZen은 AliMeeting 20개 전체를 독립 환경에서 다시 추론해 첫 실행과 같은 12.48545%를 얻었습니다. AISHELL-4에서 SoX로 전처리한 첫 전체 실행은 9.82409%로 공개 9.8%와 0.02409%p 차이였습니다. 같은 AISHELL-4의 Community-1은 모델 카드 방식으로 20개 원음을 모두 읽었고, DER 11.21094%로 공개 11.7%보다 0.48906%p 낮았습니다. 서로 다른 두 모델의 전처리와 성능 기준은 각각의 배포 문서에 따랐습니다.

LS-EEND의 후행확률에 연속 시간 AMI 정답과 공개 UEM을 적용하고 각 화자의 동시 발화를 개별 트랙으로 보존한 DER은 시험 21.21274%, 개발 21.56798%입니다. 공식 프레임 채점값과의 차이는 각각 0.00012%p 이내입니다. 공식 프레임 채점기에도 트랙 ID를 명시해 시험 16개와 개발 18개를 다시 채점했으며, 이 경우 두 DER 모두 원래 값과 일치했습니다. 저자의 합성 시험 8종은 각 500개 혼합음에 사용한 원발화·겹침·레벨의 목록이나 해당 완성 음원이 필요합니다. [연속 시간과 기존 방식의 대조](evidence/inputs/lseend-scorer-diagnostic.json) · [공식 채점기 시험 분할](evidence/inputs/lseend-overlap-test.json) · [개발 분할](evidence/inputs/lseend-overlap-dev.json)

DiCoW의 CTC 메모리 수정 전후, 같은 30초 원음에서 정답과 가설 텍스트 파일의 SHA-256이 각각 일치했습니다. LibriSpeechMix에서는 원 데이터셋 생성기와 논문 저자의 ASR 코드가 지연 시간을 각각 버림과 반올림으로 샘플화합니다. 2화자 2,620건 중 1,316건, 3화자 2,620건 중 1,988건의 오프셋이 한 샘플 달랐습니다. 각 분할 첫 혼합음에서 ASR 코드의 반올림으로 합성한 PCM16은 ASR 입력과 바이트 단위로 같았습니다. 전체 ASR에는 논문 저자 코드의 동작을 유지했습니다. [CTC 소규모 검증](evidence/inputs/dicow-ctc-pilot.json) · [파형·오프셋 검증](evidence/inputs/dicow-mixture-audio-pilots.json)

Dixtral은 같은 원음·화자·질문을 CPU와 GPU에서 각각 디코딩해 224바이트의 요약 응답이 일치했습니다. 전체 요약에서는 두 장치가 서로 다른 질문을 맡으며, 합산 전 코드가 질문의 중복과 누락, 원음 해시, 질문별 참조 5개를 확인합니다. [장치 간 대조](evidence/inputs/dixtral-cpu-gpu-pilot.json)

PhaseCoder는 RSL2019의 공식 18,450,132,997바이트 아카이브를 발행처 MD5와 대조했습니다. 80개 시험 녹음의 250 ms 윈도 35,064개에 모델을 적용했습니다. 녹음 저자의 도면과 제조사 도면을 대조해 네 마이크의 실제 각도를 확인했습니다. 시험에 쓰지 않은 0° 보정 음원에서 여섯 마이크 쌍의 관측 시간차는 0·6·6·6·6·0샘플로 기하학적 예측과 0.34샘플 이내로 일치했습니다. 수정한 좌표로 원음 80개를 다시 추론했을 때 4,325개 윈도에서 방향이 검출됐습니다. WebRTC 네 모드의 발화 프레임 기준 Acc@10은 0.511–0.729%였습니다. 논문의 마스크와 채점 코드가 공개되지 않아 이 값은 진단용입니다. [배열 좌표의 근거](evidence/inputs/rsl-recording-geometry.json) · [보정 전후 진단](evidence/inputs/phase-rsl-summary.json) [RSL2019 공식 배포](https://zenodo.org/records/4925958) · [녹음별 입력·출력 해시](evidence/execution.tar.gz)

LS-EEND Table VII에서 정답 발화 활동을 제공하는 추가 조건도 평가했습니다. 배포 함수가 첫 시험 회의의 8,388개 모델 프레임과 83,880개 정답 프레임을 직접 곱하면서 예외가 발생했습니다. 저자 파일에 적힌 10배 서브샘플링 한 줄을 활성화한 뒤, 파일 하나에서 출력 길이와 이진 판정을 확인했습니다. 시험 16개와 개발 18개의 새 추론에 적용한 DER은 각각 17.59771%와 17.92120%입니다. 논문값은 16.66%와 16.74%입니다. 이 값은 Table VII의 일반 조건과 구별합니다. [실제 수정 diff](patches/lseend-oracle-sad-frames.patch)

DiariZen의 NOTSOFAR-1 원음 160개와 주석 80개의 해시를 Microsoft 배포본과 대조했습니다. 가공 전 발화 주석으로 산출한 DER은 20.47974%였습니다. CHiME 공식 정규화 결과가 빈 발화를 제외하자 저자가 공개한 학습용 RTTM 526개 모두에서 발화 시각과 화자 분할이 정확히 일치했습니다. 이 변환을 적용한 시험 DER은 17.88824%로 공개값 17.9%와 −0.01176%p 차이입니다. 독립 원음 실행은 별도 조건으로 추적합니다. [공식 원음 확인](evidence/inputs/nsf-microsoft-origin.json) · [526개 주석 비교](evidence/inputs/diarizen-nsf-reference.json) · [수정 전후 점수](evidence/inputs/diarizen-nsf-score.json)

Community-1은 MSDWild의 공식 few.val 490개를 원음부터 추론해 DER 23.42712%를 얻었습니다. 배포값 22.8%와 +0.62712%p 차이입니다. 공개된 이전 버전의 녹음별 평가 보고서와 대조하면 정답 발화 초 수는 490개에서 반올림 오차 이내였습니다. 같은 버전의 공개 예측 RTTM을 공식 greedy scorer에 입력한 DER은 25.05026%로 당시 보고서의 25.33%와 달랐습니다. 평가 영역 차이로 일부 파일의 오경보 차이는 설명되지만 전체 차이의 원인은 아직 확인하지 못했습니다. [녹음별 대조](evidence/inputs/community-msd-vox-protocol.json) · [평가 영역 대조](evidence/inputs/community-msdwild-regions.json)

Nemotron의 전체 분할 실행 14건에서 공식 화자 수 함수를 각 녹음에 직접 적용했습니다. 14건 모두 기존 산출값과 SCA·화자 수 MAE가 일치했습니다. [녹음별 정답과 추정 화자 수](evidence/inputs/nemo-speaker-counting.json)

Dixtral의 저자 저장소와 NSF-QA 배포본, 저자의 NOTSOFAR 포크 두 브랜치를 확인했습니다. 논문의 Gemini 판정 프롬프트와 채점 구현은 해당 배포에 없습니다. [조사한 리비전과 파일 목록 대조](evidence/inputs/dixtral-judge-assets.json)

MOSS의 AISHELL-4에서는 20개 공식 TextGrid의 10,572개 발화에서 전사·시각·화자 배정이 배포된 평가 정답과 모두 일치했습니다. 협력 프로젝트의 채점기와 논문 부록 A.2에서 지정한 괄호·태그 제거를 적용한 점수를 함께 보존합니다. 부록 A.1의 LaTeX에서 직접 추출한 Movies 입력 지시는 기본 타임스탬프 지시와 달랐습니다. 같은 3.80초 원음에서 지시를 바꾸어 출력 형식이 달라지는 것을 확인했습니다. 기본 지시로 생성한 Movies 41건은 수정 전 진단으로 보존했습니다. [공식 지시문과 소스 해시](locks/moss-paper-prompts.json) · [같은 원음의 변경 전후 출력 해시](evidence/inputs/moss-paper-prompt-pilot.json) · [AISHELL 주석 검증](evidence/inputs/moss-aishell-reference.json) · [데이터셋 길이 산정 기준](evidence/inputs/moss-duration-basis.json)

RAMC 시험 분할 43개 녹음과 대응하는 전사 43개를 OpenSLR 원 배포본에서 검증했습니다. 전체 압축 파일 SHA-256은 `65d2ff24cc3cd1312d70a008387abea81fd24aa82ac52b18cd1f8630107dc3e5`입니다. [RAMC 원본 확인 기록](.artifacts/data/ramc/origin.json)


SPATEX의 공식 2초 세 설정은 입력 디렉터리 경로를 제외한 모든 값이 재생성 설정과 일치했습니다. 저자가 원본 장면 ID와 출력을 공개한 별도 6초 데모 세 개에서 최초 차이를 확인했습니다. 같은 ID로 재생성한 matched 장면은 마이크 7개, 공개 장면은 6개였습니다. unmatched 장면은 각각 6개와 8개였습니다. 고정 배열에서는 목표 방위가 180.358°와 321.185°로 달랐습니다. 저자가 배포한 원음 채널에 공식 가중치를 직접 적용한 출력의 최대 샘플 차이는 각각 0.00135, 0.00204, 0.00394였습니다. 2초 벤치마크의 원본 WAV와 장면별 설정은 여전히 필요합니다. [장면별 파형·좌표·해시 대조](evidence/inputs/spatex-published-scenes.json)

MOSS Movies의 자막이 있는 배포본과 타임스탬프가 없는 배포본에서 오디오 SHA-256은 800개 전부 일치했습니다. 논문 정규화 후 전사 내용이 다른 녹음은 3개, 화자별 내용이 다른 녹음은 5개였습니다. 두 배포의 주석을 각각 사용해 동일한 새 원음 추론을 채점합니다. [두 공개본의 녹음별 대조](evidence/inputs/moss-movies-references.json)

PhaseCoder에서는 녹음 좌표를 0°, 90°, 180°, 270°에서 수집한 보정음 5개로 검사했습니다. 마이크 6쌍에서 측정 지연과 기하학적 예측의 최대 차이는 녹음별 0.33–1.33샘플이었습니다. RSL 시험 원음 80개의 38클래스 출력에서, 외부 VAD가 발화를 검출한 프레임의 방향 37개 중 최댓값을 선택하는 진단도 수행했습니다. WebRTC의 네 모드에서 각도 MAE는 90.67–90.83°, Acc@10은 4.94–6.11%였습니다. 논문에 명시되지 않은 무음 클래스 처리 하나로 점수 차이가 해소되지는 않았습니다. [녹음 좌표 검증](evidence/inputs/phase-rsl-angle-calibrations.json) · [발화 조건부 진단](evidence/inputs/phase-rsl-spoken-direction.json)

DiariZen의 공식 AISHELL-4 SoX 명령은 8채널을 PCM16 단일채널로 변환하면서 자동 디더를 적용합니다. 동일한 원음의 첫 4초를 두 번 변환하면 64,000개 샘플 중 28,791개가 달랐고 최대 차이는 PCM16 2단위였습니다. 원인 대조에서만 디더를 끄자 모든 샘플이 일치했습니다. 실제 20개 독립 실행에는 공식 명령을 그대로 사용했습니다. 20개 출력 해시가 모두 달랐고 모든 샘플 차이는 2단위 이내였습니다. [효과 체인·대조 시험·녹음별 분포](evidence/inputs/diarizen-sox-dither.json)

AISHELL-4 전체의 첫 DER은 9.82409%, 독립 환경의 DER은 9.98412%였습니다. 논문값 9.8%와의 차이는 각각 +0.02409%p와 +0.18412%p로, 판정은 `INDEPENDENT_MISMATCH`입니다. 동일한 원음 20개를 다시 전처리·추론한 두 실행의 RTTM은 20개 모두 달랐습니다. 가장 큰 차이가 난 L_R004S02C01에서는 개별 DER이 9.17654%에서 12.03769%로 변했고, 정답 화자 7명에 대해 각각 6명과 5명을 추론했습니다. 첫 실행의 다른 19개 예측을 고정하고 이 회의의 RTTM만 독립 출력으로 바꿔 채점하자 DER이 0.14481%p 상승했습니다. 두 전체 실행 간 차이 0.16003%p의 90.49%입니다. [회의별 화자 수·정답·출력 해시·DER](evidence/inputs/diarizen-aishell-independent.json)

MSDWild에서는 공개된 3.1 RTTM과 평가표 사이의 화자 배정 차이도 검사했습니다. 정답 화자 시간이 0.04초 이상 달랐던 소규모 화자 집합 92개에서 가능한 모든 부분 일대일 대응을 열거했습니다. 85개는 어떤 배정으로도 공개된 정답 일치 시간을 재구성할 수 없었습니다. 이 계산은 RTTM의 밀리초 반올림과 평가표의 반올림 오차를 허용합니다. 공개된 구간과 동일한 구간을 가정하면 화자 라벨을 바꾸거나 무음 평가 영역을 줄이는 것만으로는 이 85개의 차이를 설명할 수 없습니다. [녹음별 가능한 대응과 오차 상한](evidence/inputs/community-msdwild-assignments.json)

MSDWild 저자가 배포한 정답 세 가지를 대조했습니다. `few.val.rttm`과 전체 `all.rttm`의 시험 부분에서 490개 녹음, 화자 구간 14,209개의 행과 순서가 일치했습니다. 녹음별 RTTM으로 분리한 바이트도 490개 모두 저자의 각 Git blob과 일치했습니다. [정답 파일별 해시](evidence/inputs/msdwild-reference-releases.json)

Nemotron AliMeeting 근거리 30.4초 조건의 화자 수 정확도는 95%이고 배포값은 90%입니다. 화자 수가 달랐던 유일한 녹음 R8009_M8028은 정답 2명, 추론 3명입니다. 추가로 검출된 화자의 두 구간은 1,363.17–1,366.21초와 1,422.79–1,423.22초입니다. 짧은 헤드셋 채널에 적용한 무음 패딩은 1,922.94초부터 마지막 0.066초입니다. 저자의 녹음별 예측과 정확한 믹싱 출력은 공개 자료에서 확인하지 못했습니다. [20개 회의의 화자 수·발화 시각 대조](evidence/inputs/nemo-ali-near-count-timing.json)

Community-1의 AliMeeting 녹음 R8002_M8002_MS802를 CPU 환경 두 개에서 각각 추론했습니다. pyannote.audio 4.0.0과 PyTorch 2.8.0을 고정하고 pyannote.core, NumPy, SciPy, scikit-learn에 2025년 9월 당시 설치 가능한 버전을 적용한 환경을 비교했습니다. 입력 파형, 세그멘테이션, 화자 수, 임베딩, 프레임별 화자 배정이 모두 바이트 단위로 일치했습니다. 양쪽의 RTTM 1,014개 구간도 기존 전체 20개 녹음 실행에서 나온 해당 RTTM과 일치했습니다. [버전·단계별 대조](evidence/inputs/community-dependency-probe.json)

LS-EEND 개발 녹음 IS1008a에서 같은 8 kHz PCM을 저자 Kaldi 로더의 파일 경로와 파이프로 각각 읽었습니다. 로더의 float64·float32 차이로 특징값은 최대 0.00005925, 화자 출력 로짓은 최대 0.002185만큼 달랐습니다. 9,438프레임 × 4화자의 이진 발화 판정은 모두 일치했습니다. [원음·특징·로짓 대조](evidence/inputs/lseend-kaldi-reader.json)

Dixtral QA의 가장 짧은 평가 녹음에서 저자 데이터셋의 질문 인덱스와 공식 collator를 거쳐 모델에 들어가는 네 텐서를 검사했습니다. 원음과 목표 화자, 질문이 같을 때 입력 토큰, attention mask, 오디오 특징, 화자 활동 마스크가 모두 요약 실행 경로와 일치했습니다. [공식 경로의 입력별 해시](evidence/inputs/dixtral-summary-input-parity.json)

PhaseCoder RSL2019 개발 음원에서는 14,876개 녹음, 119,803개 구간을 추론한 다음 2채널 WAV를 만났습니다. `RSL_100_210_F001_30.wav`의 크기는 98,247샘플 × 2채널입니다. 재개 코드는 네 마이크의 원음이 없는 파일을 별도로 기록합니다. 이미 처리한 구간은 원음 해시를 대조한 뒤 건너뜁니다. [중단 시점과 처리된 녹음 목록](evidence/inputs/rsl-dev-stereo-interruption.json) · [재개 전후 파일 하나에서의 출력 대조](evidence/inputs/rsl-dev-coverage-pilot.json)

DiariZen Table 8의 VoxConverse 232개 원음을 2화자 겹침 체크포인트로 추론한 DER은 9.187083435176307%입니다. 공개 9.2%와 −0.012916564823693%p 차이로 독립 재실행을 기다립니다. 최초 dscore가 정답 병합 과정에서 추가된 빈 줄 232개를 거부했습니다. 정답 원본 해시와 19,479개 구간의 토큰 순서를 검증한 후 가장 짧은 녹음에서 수정 사항을 확인하고 전체 232개의 새 추론 출력을 채점했습니다. [정답 수정 전후 검증](evidence/inputs/diarizen-vox-reference.json)
