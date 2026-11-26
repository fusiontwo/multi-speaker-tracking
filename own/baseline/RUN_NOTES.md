# 재현 실험의 단계별 기록

원음 확보, 전처리 비교, 저장된 예측의 채점 검산, 공식 추론 및 독립 재실행에서 남긴 기록입니다. 각 수치는 그 단락에 적힌 입력·실행기·채점 방식에 대응합니다. 이후 공식 진입점에서 새로 측정한 값과 현재 판정은 [재현 보고서](REPORT.md)와 [조건별 결과표](evidence/results.csv)에 있습니다.

Community-1의 AISHELL-4 시험은 공식 프로토콜이 지정한 첫 번째 마이크를 사용합니다. 8채널 FLAC에서 이 채널을 선택한 기존 시험과 무압축 WAV 시험이 파일럿에서 같은 DER·CSV·RTTM·JSON을 냈습니다. 독립 전체 실행과 첫 실행의 공통 회의에서도 원 정밀도 화자 구간과 채점 성분이 일치했습니다. 첫 실행의 8개 녹음은 원래 경로로 처리하고, 뒤의 12개는 각 8채널 원음에서 별도로 추출했습니다. 이 12개에서 PCM 443,971,520샘플의 해시와 녹음당 세 구간의 공식 디코더 부동소수점 입력을 대조했습니다. 같은 프로세스의 저자 benchmark가 다음 녹음을 열 때 사용할 경로만 전환했으며 입력·열린 파일·RTTM·채점값을 기록합니다. [파일럿의 파형·출력 검증](evidence/inputs/community-aishell-microphone1-encodings.json) · [PCM 검증과 파일 전환 코드](tools/accelerate_community_aishell.py)

DiariZen의 MSDWild 2화자 중첩 모델은 독립 환경에서 490개를 원음부터 재처리했습니다. CPU의 318번째 녹음이 저장되었을 때 입력·RTTM 해시를 확인하고, 같은 Python 설치와 배치 크기 4로 GPU에 남은 172개를 넘겼습니다. 두 전체 실행의 DER은 각각 15.58000259864665%였고, 각 녹음의 RTTM 파일 SHA-256이 전부 일치했습니다. [장치 전환 시점의 기록](evidence/inputs/diarizen-msdwild-device-handoff.json) · [490건별 검증표](evidence/inputs/diarizen-msdwild-pair.json)

[DiCoW 중간 지표](evidence/inputs/dicow-diarization-intermediates.json) · [SPATEX 장면 대조](evidence/inputs/spatex-published-scenes.json) · [PhaseCoder 구간별 평가](evidence/inputs/phase-locata-task3-full.json) · [ArrayDPS 입력 검증](evidence/inputs/arraydps-2mix-unprocessed.json)

LS-EEND에서 처리한 AMI 개발 녹음 IS1008a의 혼합 헤드셋 원본을 에든버러 배포 서버에서 다시 받았습니다. 16 kHz 원음의 15,101,333개 샘플과 WAV 파일 30,204,093바이트가 이번 재구축의 입력과 각각 일치했습니다. 시험 분할의 TS3003a에서도 공식 WAV 48,180,608바이트와 PCM 24,090,282샘플이 각각 일치했습니다. EN2002b의 배포 URL에서는 HTTP 503을 관측했습니다. 논문 추론에 사용한 8 kHz 변환본은 계속 미확인입니다. [개발 원음과 해시](evidence/inputs/ami-dev-ihm-edinburgh-IS1008a.json) · [시험 원음과 해시](evidence/inputs/ami-test-ihm-edinburgh-TS3003a.json)

DiCoW의 LibriSpeechMix 1화자 첫 32건에서 공식 디코더가 CTC 후보 500개에 필요한 배열을 전체 어휘 크기로 초기화하다 742 MiB 할당에 실패했습니다. 후보 수만큼 할당한 뒤에는 다음 배치의 1.45 GiB 상태를 만들면서 이전 CTC 객체를 동시에 보유해 중단됐습니다. 고정 커밋의 별도 체크아웃에서 새 점수 계산 전에 이전 객체를 해제했습니다. 원래의 배치 2, beam 5, CTC 0.2를 적용했고 CPU·CUDA에서 후보별 점수와 상태가 원 코드와 일치했습니다. 30초 AMI 원음에서 기준·첫 수정·두 번째 수정의 전사 파일이 같았으며 세 실행 모두 111단어 중 32개 오류였습니다. 같은 LibriSpeechMix 32개 원음을 두 번째 수정으로 처리한 결과 665단어에 오류 0개였고 독립 설치의 MeetEval 검산과 일치했습니다. 2,620건 전체 결과는 실행 종료 후 집계합니다. [메모리 할당 수정](patches/dicow-ctc-prefix-workspace.patch) · [이전 상태 해제](patches/dicow-release-previous-ctc.patch) · [상태별 수치 대조](evidence/inputs/dicow-ctc-prefix-states.json) · [실패 로그·자원 사용량·원음·전사·점수](evidence/inputs/dicow-compact-ctc-group.json)

DiCoW의 AMI 추론 38건에서 실제 Hydra 설정의 공식 가중치 경로, beam 5, CTC 가중치 0.2, 평가 배치 2 및 입력 파일을 검산했습니다. 정답 화자 구간을 사용하는 34건과 DiariZen 추정 구간을 사용하는 4건을 확인했습니다. 후자에서는 전체 화자 마스크 목록과 해당 회의에 전달된 구간·순서가 일치했습니다. 검증용 복사본에서 녹음 ID를 유지하고 첫 구간을 0.1초 옮기자 검증기가 불일치를 검출했습니다. [38개 설정·입력 해시와 대조 시험](evidence/inputs/dicow-ami-decoder-inputs.json)

DiariZen의 4화자 중첩 모델로 MSDWild few.val 490개 원음을 추론하고 dscore의 0초 collar, 겹침 포함 설정으로 DER 15.749212398288433%를 얻었습니다. 논문 Table 8의 15.8%보다 0.05079%p 낮습니다. 독립 환경에서 490건을 원음부터 다시 처리한 결과 총 DER과 녹음별 DER이 일치했고 490개 RTTM의 SHA-256이 두 실행에서 모두 같았습니다. [체크포인트와 녹음별 대조](evidence/inputs/diarizen-v2-msdwild-pair.json) 같은 실행을 기다리던 다른 작업이 처음부터 추론할 수 없도록 기존 실행 명령과 각 녹음의 해시를 검사합니다. 완료된 AMI 조건에 동일 명령을 두 곳에서 동시에 제출한 검산에서 새 추론 없이 19개 결과·설정의 SHA-256과 수정 시각이 보존됐고, 다른 배치 설정을 제출한 명령은 거부됐습니다. [중복 실행 검산](evidence/inputs/diarizen-duplicate-launch.json) · [조건별 지표](evidence/results.csv)

Nemotron의 AliMeeting 원거리 시험은 같은 원음 20개(16 kHz, 620,727,557샘플)와 같은 강제 정렬 정답으로 네 지연의 두 실행을 검증했습니다. DER은 30.4초에서 10.47623%, 1.04초에서 10.83777%, 0.64초에서 11.00663%, 0.32초에서 11.62173%였습니다. 30.4초와 0.32초 사이에 누락은 5.63588%에서 6.26892%, 오검출은 4.14151%에서 4.32043%, 화자 혼동은 0.69884%에서 1.03238%로 변했습니다. 두 짧은 지연의 인원 오류는 R8008_M8014·R8008_M8016(3명을 4명), R8009_M8022(2명을 3명)에서 발생했습니다. [녹음·체크포인트 SHA-256과 채점 결과](evidence/inputs/nemo-ali-far-four-latencies.json)

Dixtral QA의 저자 설정은 네 문항을 한 배치로 생성합니다. 배포된 19,512행에서 화자와 질문 순서를 보존했고, 요약이 들어 있는 1,516개 배치(6,064행)에는 요약 참조 3,790개가 모두 들어 있습니다. 원음 160개를 검산하고 저자 토크나이저로 서로 다른 질문 6,825개와 정답 7,347개의 인코딩·디코딩을 대조했습니다. 최단 녹음에서 원래 배치 1428–1431을 공식 QA 평가기로 디코딩했습니다. 세 요약의 출력 해시가 일치했고 다른 한 질문에서는 정답과 생성 문자열이 일치했습니다. 이 화자의 다섯 참조 중 최고 ROUGE-L은 네 문항 CPU 실행 25.64103점, 앞서 한 문항씩 처리한 CPU 실행 29.62963점이었습니다. 이어 같은 네 원래 문항의 동일 압축 cutset과 CPU 환경으로 저자 평가기를 한 건씩 실행했습니다. 두 Hydra 설정에서 출력 경로와 평가 배치 크기만 달랐고 런타임의 가중치·모델 마스크·패키지 해시는 같았습니다. 한 건씩 생성한 세 요약은 서로 같았고 그 화자의 ROUGE-L은 33.33333점이었습니다. 네 건 배치와의 −7.69231점 차이는 이 화자에 해당합니다. 인물 질문은 두 경우 모두 정답과 같았습니다. [배치 크기별 쌍대 원음 시험](evidence/inputs/dixtral-cpu-native-batch-comparison.json) [공식 질문 배치](evidence/inputs/dixtral-native-qa-protocol.json) · [토크나이저 검산](evidence/inputs/dixtral-qa-tokenizer-roundtrip.json) · [원음 추론·다섯 참조별 점수](evidence/inputs/dixtral-native-qa-pilot-cpu.json)

MOSS Movies 첫 146개 원음을 독립 환경에서 새로 디코딩했고, 146개 모두 첫 실행과 같은 문자열을 생성했습니다. 최대 오류를 낸 val_000145의 두 입력 길이는 233토큰, 두 출력 길이는 5,120토큰이었습니다. 독립 실행에서 마지막 토큰은 EOS가 아니었습니다. 이 문장의 정답 42자와 CER 오류 1,703개는 전체 결과에 포함했습니다. 이후 독립 실행 800건 모두에서 원문 해시가 첫 실행과 같았습니다. 시간 표식 정답의 CER 8.18927%, cpCER 15.85579%, 시간 표식 없는 정답의 CER 8.17030%, cpCER 14.46482%도 각각 두 환경에서 일치했습니다. [800개 원음·전사별 해시와 두 채점 결과](evidence/inputs/moss-movies-paired-800.json) 첫 실행의 val_000001은 생성 토큰 수와 장치 이름을 기록하기 전의 원음 시험으로, 당시의 출력 SHA-256을 보존했습니다. [146개 녹음의 결과 대조](evidence/inputs/moss-movies-paired-146.json) · [전체 800개 첫 실행에서의 오류 기여도](evidence/inputs/moss-movies-error-counts.json)

Community-1의 RAMC 43개 원음에서 공식 채점기의 DER은 20.63320%로 공개 20.8%와 −0.16680%p 차이였습니다. 같은 예측을 RTTM에서 다시 읽으면 20.63426%였습니다. 같은 평가 시간 구간에서 정답의 실제 참가자 두 명만 남기면 20.84980%로 변했습니다. 배포 RTTM의 세 번째 ID는 음악·웃음 등을 포함한 2,358개 구간을 가리킵니다. 원저자가 그 ID를 포함했는지 확인되지 않아 이 조건은 `PROTOCOL_UNVERIFIED`입니다. [녹음별 결과·정답·평가 구간 해시](evidence/inputs/community-ramc-reference-control.json) · [공개 점수](https://huggingface.co/pyannote/speaker-diarization-community-1)

DiariZen의 RAMC 전체 43건에서 두 체크포인트 모두 논문 DER은 11.0%입니다. 배포자가 제공한 RTTM으로 채점하면 2화자 중첩 모델은 11.51613%(+0.51613%p), 4화자 중첩 모델은 11.47436%(+0.47436%p)였습니다. 같은 예측과 평가 시간에서 두 대화 참가자만 남기면 각각 11.03924%(+0.03924%p), 10.99602%(−0.00398%p)였습니다. 두 결과 모두 정답 화자 ID 선택에 민감하며, 논문에 사용한 정답 파일이 확인되지 않아 `PROTOCOL_UNVERIFIED`입니다. [2화자 중첩 체크포인트](evidence/inputs/diarizen-ramc-label-control-full.json) · [4화자 중첩 체크포인트](evidence/inputs/diarizen-v2-ramc-label-control-full.json)

LS-EEND의 AMI 시험 16개와 개발 18개를 별도 Python 환경과 별도 Lightning 설치에서 원음부터 다시 실행했습니다. 8 kHz 변환 파일의 해시가 녹음별로 같았습니다. 시험 326,232프레임의 화자별 로짓 1,304,928개와 개발 348,011프레임의 로짓 1,392,044개에서 두 실행 간 최대 절대 차이는 0이었습니다. 두 환경 모두 시험 DER은 21.21262%(논문 20.76%, +0.45262%p), 개발 DER은 21.56797%(논문 20.97%, +0.59797%p)였습니다. [시험 검산](evidence/inputs/lseend-native-independent-test.json) · [개발 검산](evidence/inputs/lseend-native-independent-dev.json)

LS-EEND 개발 원음 18개를 저자가 배포한 프레임 단위 스트리밍 경로에서도 처리했습니다. 두 디코더가 함께 출력한 348,011프레임의 화자 판정 1,392,044개 중 18개가 달랐고, 스트리밍 디코더는 끝에 총 15프레임을 더 출력했습니다. 스트리밍 DER은 21.56658%(논문 20.97%, +0.59658%p)로 Lightning보다 0.00139%p 낮았습니다. [녹음별 출력·해시·채점 성분](evidence/inputs/lseend-streaming-dev.json)

같은 두 LS-EEND 실행에서 각각 추론한 후행확률에 논문 Table VII의 정답 발화 활동(oracle SAD)을 적용했습니다. 두 환경 모두 시험은 17.59739%(논문 16.66%, +0.93739%p), 개발은 17.92184%(논문 16.74%, +1.18184%p)였습니다. 두 환경의 최종 화자 판정은 전부 일치했습니다. Lightning과 모델 직접 호출을 비교하면, 모든 화자 확률이 0.5 이하인 발화 구간에 화자 한 명을 배정하는 단계에서 시험 3프레임·개발 2프레임의 화자 선택이 달랐습니다. [시험에서 달라진 프레임의 확률과 화자](evidence/inputs/lseend-oracle-comparison-test.json) · [개발 검산](evidence/inputs/lseend-oracle-comparison-dev.json)

PhaseCoder의 LOCATA 정적 평가에서는 공식 원음 31개, 771개 구간의 38개 클래스 확률 29,298개가 독립 실행과 모두 일치했습니다. 마이크에서 한 화자만 발화하고 위치 추적이 유효한 구간은 개발 56개, 평가 270개였습니다. 두 분할에 같은 비중을 주면 MAE 7.92262°, Acc@10 84.74206%였습니다. 논문은 Task 2에 두 화자 녹음 14개를 명시합니다. 공개된 Task 2 원음과 화자별 위치·발화 주석에서는 2명 발화 5개, 3명 발화 6개, 4명 발화 4개를 확인했습니다. 저자가 선택한 녹음과 구간이 미확정이어서 정확한 논문 조건은 `BLOCKED`입니다. [원음별 출력과 화자 수·독립 점수](evidence/inputs/phase-locata-independent.json) · [논문 4.1절](https://arxiv.org/abs/2601.21124v2)

Nemotron AMI 혼합 헤드셋 0.64초 조건의 두 독립 실행에서 16개 회의의 DER은 9.59215%였습니다. NVIDIA 배포표의 9.62%와 −0.02785%p 차이입니다. 화자 수 정확도 81.25%, MAE 0.1875도 배포표와 일치했습니다. 프레임 출력 38,044,800개와 16개 RTTM 파일이 두 실행에서 모두 같았습니다. 0.64초는 배포표에 추가된 지연 조건입니다. [독립 원음 추론 비교](evidence/inputs/nemo-ihm-0.64-repeat-frames.json)

AMI 16개 시험 회의를 혼합 헤드셋(MHM)과 단일 원거리 마이크(SDM) 각각에서 네 지연 설정으로 모두 추론했습니다. MHM 네 조건은 각각 별도 환경에서 재실행해 세 지표가 허용 오차를 충족했습니다. SDM에서는 지연에 따라 DER 또는 화자 수가 배포값과 달랐습니다. [지표별 수치와 독립 실행값](evidence/results.csv)

| 지연 | MHM DER 공개 → 관측 (%) | SDM DER 공개 → 관측 (%) | SDM 화자 수 정확도 공개 → 관측 (%) |
|---|---:|---:|---:|
| 30.4초 | 9.25 → 9.25659 | 11.14 → 11.42599 | 87.50 → 81.25 |
| 1.04초 | 9.48 → 9.50422 | 12.80 → 12.86302 | 87.50 → 81.25 |
| 0.64초 (배포표) | 9.62 → 9.59215 | 13.06 → 12.69799 | 87.50 → 87.50 |
| 0.32초 | 10.05 → 10.02688 | 12.95 → 12.89462 | 87.50 → 81.25 |

Dixtral의 NSF-QA 요약 758건을 원음부터 모두 생성했습니다. 화자·기기별 5개 참조 중 최대 ROUGE-L F1은 38.27549점으로 논문 41.4점보다 3.12451점 낮았습니다. 원음 160개, 요약 참조 비교 3,790개를 확인했고 두 계산법의 참조별 차이는 최대 1.12×10⁻¹⁶이었습니다. Microsoft 원본의 발화 구간 38,662개가 실행 입력과 샘플 단위로 일치했습니다. 화자 조건 14,700,000프레임 중 공식 코드의 실수 시간 변환과 정수 샘플 기준의 차이는 발화 경계 728프레임에 있었습니다. 점수 차이의 원인은 미확정이며 판정은 `SCORE_MISMATCH`입니다. [전체 요약 채점 검산](evidence/inputs/dixtral-summary-rouge.json) · [원음별 발화 경계 검증](evidence/inputs/dixtral-speaker-masks.json)

Dixtral의 GitHub 모델과 체크포인트 패키지의 모델에서 메서드 구현이 다른 곳은 생성 중 화자 활동 마스크를 넘기는 `prepare_inputs_for_generation`이었습니다. GitHub 클래스에 같은 공개 가중치를 로드해 키의 누락과 불일치가 없는지 검사했습니다. 같은 GPU와 같은 마이크 원음에서 두 구현이 생성한 첫 요약 224바이트는 일치했습니다. [소스 차이·입력·생성 결과 해시](evidence/inputs/dixtral-git-hub-probe.json)

ArrayDPS의 Spatialized WSJ0-2Mix 시험 3,000개를 재생성한 후 분리 전 혼합음을 채점했습니다. 마이크 1의 SDR 0.15864 dB, SI-SDR −0.00041 dB, PESQ 1.81076, eSTOI 0.545309가 모두 Table 2·4·5의 입력 기준값과 논문 표기 정밀도까지 일치했습니다. 모델 분리 결과로 평가하려면 각 혼합음에서 400단계 추론을 다섯 번 수행해야 합니다. [3,000개 혼합음·6,000개 정답의 검증 결과](evidence/inputs/arraydps-2mix-unprocessed.json)

Spatialized WSJ0-3Mix 시험 3,000개에서도 SDR −3.00293 dB, SI-SDR −3.26170 dB, eSTOI 0.371279가 논문의 입력 기준값과 일치했습니다. PESQ는 화자별 정답 9,000개 중 두 개에서 발화를 검출하지 못해 전체값을 공란으로 두었습니다. 독립적으로 측정 가능한 8,998개의 평균은 1.49595입니다. [지표별 결과와 오류 인덱스](evidence/inputs/arraydps-3mix-unprocessed.json)

DiariZen의 AliMeeting 시험 20개 회의에서 2화자 중첩 체크포인트의 두 독립 원음 실행은 모두 DER 12.48545%(논문 12.5%)였습니다. 20쌍의 RTTM SHA-256과 회의별 DER이 일치했습니다. 4화자 중첩 체크포인트의 첫 실행은 10.74501%(논문 10.8%)였으며, 독립 실행을 기다립니다. [2화자 중첩 모델의 회의별 비교](evidence/inputs/diarizen-alimeeting-pair.json) · [조건별 결과](evidence/results.csv)

전체 평가에 필수인 조건 중 하나라도 원음·정답·평가 자산이 없어 차단되면 모델별 표의 논문 전체 상태를 `BLOCKED`로 표시합니다. 같은 모델에서 이미 통과한 조건의 점수와 검증 상태는 조건별 표에 보존합니다. 공개된 자료로 관측값을 구했지만 논문의 정확한 평가 조건을 확인하지 못한 경우는 `PROTOCOL_UNVERIFIED`로 집계합니다.

Community-1 AMI SDM은 공식 배포 시점의 `benchmark` 함수로 전체 16개 원음을 두 환경에서 각각 새로 처리했습니다. 두 실행 모두 DER 19.90861%로 배포값 19.9%와 +0.00861%p 차이입니다. 회의별 DER 차이는 최대 0이었고, 별도 생성한 RTTM 16개와 공식 점수 CSV의 SHA-256도 모두 일치했습니다. 이전 탐욕적 화자 대응 판정을 철회한 뒤, 공식 최적 대응 채점기를 적용한 이 두 실행으로 `FULLY_REPRODUCED`를 확정했습니다. 공식 함수는 메모리의 예측을 직접 채점합니다. 같은 RTTM 파일을 다시 읽은 값은 19.90953%입니다. [첫 실행](evidence/inputs/community-benchmark-sdm.json) · [독립 실행과 16회 비교](evidence/inputs/community-benchmark-independent-sdm.json) · [공식 채점 코드](https://github.com/pyannote/pyannote-audio/blob/a1ed3bb0440d33d18622e1cb6b138431cfaf4f7a/src/pyannote/audio/__main__.py#L600-L668)

Community-1 AMI 혼합 헤드셋은 첫 실행과 독립 실행에서 각각 회의 16개 원음 전체를 처리했습니다. 두 환경의 공식 메모리 내 DER은 17.04854%로 배포값 17.0%와 +0.04854%p 차이입니다. 회의별 점수 차이는 모두 0이었고 독립적으로 생성한 RTTM 16개와 공식 CSV의 SHA-256도 일치했습니다. 직렬화한 RTTM의 재채점 값은 17.04934%였습니다. [첫 실행](evidence/inputs/community-benchmark-ihm.json) · [독립 실행과 회의별 비교](evidence/inputs/community-benchmark-independent-ihm.json)

Community-1의 AISHELL-4 평가 입력을 추적했습니다. 저자가 1번 마이크로 명시한 프로토콜에서 이전 모델은 12.2%를 기록했고, Community-1 배포표가 같은 비교값과 새 목표 11.7%를 함께 싣고 있습니다. 이 연결에 근거해 공식 채점용 레지스트리에 1번 마이크를 지정했습니다. 시험 원음 20개에서 시작·중간·끝의 60개 구간을 확인했고 채점 파이프라인의 입력은 1번 마이크 PCM과 모두 일치했습니다. 앞서 8개 채널 평균으로 얻은 DER 11.21094%는 별도 진단으로 보관했습니다. [원음 해시·채널 대조](evidence/inputs/community-aishell-channel.json) · [저자가 명시한 평가 채널](https://github.com/FrenchKrab/IS2023-powerset-diarization/blob/6e87578f24891d5b61e0dcd0e5ab4a085a65e251/README.md)

DiariZen의 2화자 중첩 체크포인트는 NOTSOFAR-1 단일 채널 160개에서 첫 실행과 독립 실행의 DER이 모두 17.88824%였습니다. 공개 17.9%와 −0.01176%p 차이입니다. 160개 입력과 두 실행의 녹음별 출력 해시가 모두 일치했습니다. [실행 명령·채점 파일·입출력 대조](evidence/inputs/diarizen-nsf-independent.json)

Nemotron 원 논문 Table 1의 발표값 24개(데이터 조건 8개 × 지연 3종)를 PDF에서 읽어 배포표와 대조했습니다. DER은 24개 모두 같았습니다. 0.64초 지연의 DER 8개와 데이터셋별 화자 수 지표의 출처는 NVIDIA 배포표이며, 결과 CSV에 각 지표의 출처를 기록했습니다. [논문과 배포표 대조](evidence/inputs/nemo-paper-table1.json) · [원 논문](https://arxiv.org/abs/2611.12246v1)

Nemotron 30.4초 조건은 추가로 두 데이터셋에서 독립 환경의 원음 실행까지 통과했습니다. AliMeeting far 전체 20회의 두 실행은 모두 DER 10.47623%, 화자 수 정확도 100%, 화자 수 MAE 0이었습니다. 공개 DER은 10.47%입니다. NOTSOFAR-1 mixed headset의 전체 160개 회의·장치 조합은 두 실행이 모두 DER 6.84177%, 화자 수 정확도 93.75%, 화자 수 MAE 0.0625였습니다. 공개 DER 6.77%와 0.07177%p 차이입니다. 3–4명·5–7명 하위 집합의 DER도 각각 5.31146%, 7.95209%로 사전 허용 오차를 통과했습니다. Microsoft가 지정한 회의 80개의 헤드셋 379개를 전부 검증했습니다. 원음 길이와 시작점을 그대로 유지해 산술평균한 480,011,600개 샘플 모두 평가 입력과의 차이가 24비트 PCM 한 양자화 단위 이내였습니다(최대 0.572). 장치별 160개 강제 정렬 정답도 논문이 지정한 원본 파일과 일치했습니다. NVIDIA는 헤드셋 혼합 조건을 명시하며 혼합 WAV의 바이트 해시는 공개하지 않았습니다. [원음·혼합음·정답 검산](evidence/inputs/nemo-nsf-headset-pcm.json) · [배포 모델의 평가 조건](https://huggingface.co/nvidia/Nemotron-3-Diarization#evaluation-dataset)

Nemotron AMI mixed headset의 0.32초 지연 조건은 시험 회의 16개에서 두 환경 모두 DER 10.02688%를 기록했습니다. 공개 10.05%와 −0.02312%p 차이이며, 화자 수 정확도 81.25%와 MAE 0.1875는 공개값과 같습니다. 통과 조건 6개의 첫 실행과 독립 실행에서 처리한 496개 결과에 NeMo 공식 메모리 내 구간 변환기와 채점기를 적용한 DER·화자 혼동·오경보·누락은 RTTM에서 다시 계산한 값과 모두 일치했습니다. [0.32초 공식 채점](evidence/inputs/nemo-independent-ihm-0.32-native-score.json) · [16개 입력의 독립 실행별 프레임 비교](evidence/inputs/nemo-ihm-0.32-repeat-frames.json)

Nemotron AliMeeting far의 1.04초 지연 조건도 전체 회의 20개에서 독립 검증을 마쳤습니다. 두 환경 모두 DER 10.83777%(공개 10.80%), 화자 수 정확도 95%, 화자 수 MAE 0.05였습니다. 통과한 Nemotron 조건 6개에서 두 환경이 생성한 후행확률 230,330,304개 원소가 모두 같았고 RTTM 248쌍의 해시가 일치했습니다. [1.04초 원음 실행과 프레임 비교](evidence/inputs/nemo-ali-far-1.04-repeat-frames.json) · [NOTSOFAR-1 후행확률 비교](evidence/inputs/nemo-nsf-mhm-30.4-repeat-frames.json)

DiariZen의 4화자 중첩 체크포인트로 AMI SDM 시험 회의 16개를 두 환경에서 원음부터 처리했습니다. 두 실행의 DER은 모두 13.92123%로 논문값 13.9%와 +0.02123%p 차이였습니다. 두 환경에서 생성한 회의별 RTTM 16개의 해시와 회의별 DER이 각각 일치했습니다. 같은 분할의 2화자 중첩 체크포인트도 두 실행의 DER이 13.98722%였고 RTTM 16개가 모두 일치했습니다. [4화자 중첩 체크포인트의 실행별 대조](evidence/inputs/diarizen-v2-ami-pair.json) · [2화자 중첩 체크포인트의 실행별 대조](evidence/inputs/diarizen-ami-pair.json)

DiariZen의 MSDWild few.val 490개를 원음에서 추론한 DER은 15.58000%였습니다. 공개 15.6%와 −0.02000%p 차이로 독립 실행을 기다립니다. Community-1의 AVA-AVD 54개 구간에서 저장 RTTM으로 계산한 DER은 탐욕적 대응 45.32111%, 최적 대응 45.26309%였습니다. 배포값은 44.6%입니다.

DiCoW와 SPATEX의 LibriSpeech test-clean 원음 2,620개를 포함한 2,712개 파일을 배포 아카이브와 다시 바이트 단위로 대조했습니다. 아카이브 MD5는 OpenSLR 공개값과 일치하며, 파일 2,712개의 SHA-256도 모두 일치했습니다. DiCoW 입력 검산 스크립트에서 보고서 경로 변수를 마지막 원음 경로로 덮어쓸 수 있던 오류를 수정했습니다. 2화자 혼합음 한 건으로 수정본을 실행해 104,800개 샘플의 이전 검산 결과와 두 원음의 SHA-256을 확인했습니다. [전체 파일 해시](evidence/inputs/librispeech-test-clean.json) · [수정 후 혼합음 검산](evidence/inputs/dicow-lsmix-2-waveforms-pilot.json) · [발행처 체크섬](https://www.openslr.org/resources/12/md5sum.txt)

DiCoW의 LibriSpeechMix 2화자 시험 2,620개에서 저자 정렬기로 측정한 화자 마스크 DER은 13.19%(논문 13.2%), 평균 화자 수 절대 오차는 0.01336(논문 0.01)이었습니다. 원발화와 공식 지연으로 합성한 502,284,356개 샘플이 ASR 입력과 모두 일치했습니다. 이 중 50개 혼합음의 822개 샘플에서 16비트 WAV의 표현 범위를 넘었습니다. 상한 683개·하한 139개를 잘라내면 마스크 추론에 실제로 사용한 파형과 정확히 같았습니다. 1화자 시험 원음 2,620개에서도 311,239,690개 샘플을 대조했고 차이는 0이었습니다. 최종 음성 인식 지표는 tcpWER입니다. [2화자 입력 대조](evidence/inputs/dicow-lsmix-2-waveforms.json) · [50개 녹음의 포화 샘플](evidence/inputs/dicow-lsmix-2-clipping.json) · [1화자 입력 대조](evidence/inputs/dicow-lsmix-1-waveforms.json) · [정렬 지표](evidence/inputs/dicow-diarization-intermediates.json)

DiCoW의 LibriSpeechMix 1화자 2,620개에서 추론한 화자 마스크는 저자 정렬기로 DER 12.21%, 평균 화자 수 절대 오차 0.00344를 기록했습니다. 논문 중간값은 12.2%와 0.00입니다. ASR의 전체 tcpWER는 별도로 집계합니다. [화자 마스크 중간 평가](evidence/inputs/dicow-diarization-intermediates.json)

DiCoW의 Libri3Mix both 시험 혼합음 3,000개에서도 원음부터 화자 마스크를 계산했습니다. 저자 정렬기의 DER은 27.64%로 논문의 27.6%와 +0.04%p 차이가 났고, 평균 화자 수 절대 오차는 0.98867로 공개 0.99와 일치하는 범위였습니다. Libri3Mix clean도 다른 혼합음 3,000개 전체를 처리했습니다. DER은 29.55%(공개 29.6%), 화자 수 오차는 0.937(공개 0.94)이었습니다. Libri2Mix clean 3,000개도 DER 12.90%(공개 12.9%)와 화자 수 오차 0.00133(공개 0.00)이었습니다. 이 조건에서 발화 누락이 12.88%p였고, 세분 값은 저자 채점기가 소수점 넷째 자리까지 출력한 비율에서 환산했습니다. Libri2Mix both 3,000개에서 DER은 9.11%(공개 9.1%), 화자 수 오차는 0.00267(공개 0.00)이었습니다. 이 네 분할의 최종 ASR 오류율은 아직 산출하지 못했습니다. [전체 정렬 결과 해시와 중간 지표](evidence/inputs/dicow-diarization-intermediates.json)

PhaseCoder의 입력과 방위각 변환을 독립 음원으로 점검했습니다. 마이크 네 개와 음원 방향 여덟 개를 물리적으로 정해 둔 발화 32구간에서 배포 모델의 방향 클래스에 부록 B 식 7·11의 부호 있는 10° 격자를 적용한 평균 각도 오차는 2.81°였습니다. 배포 노트북 격자로 같은 출력의 오차는 172.40°였습니다. 32개 중 3개는 전체 클래스의 최댓값이 무음이어서 이 비교는 방향 클래스 안에서 계산했습니다. 마이크 토큰 순서를 수정한 모델의 같은 조건 오차는 35.00°였습니다.

논문 Figure 4에서 읽은 정답 궤적 230개 점을 LOCATA Task 3의 원본 위치 추적값 8개와 대조했습니다. eval recording4의 평균 차이는 1.35°, 다음 후보는 21.16°였습니다. 그림의 모델 예측 55개 점은 10° 격자에서 최대 0.12° 이내입니다. 확인한 녹음 원음에서 논문의 250 ms 프레임을 추론하고 같은 시각을 비교했을 때 부호 있는 격자의 평균 차이는 14.92°였고, 21개가 그림 판독 정밀도 이내였습니다. 55개 중 49개는 모델의 전체 클래스 최댓값이 무음이었습니다. 저자의 발화 프레임 선택 기준과 후처리는 아직 확인 중입니다. [그림의 원 좌표와 녹음 후보별 오차](evidence/inputs/phase-figure4.json)

같은 그림의 예측점 55개 중 51개는 160 ms 간격 시각에서 가로 한 픽셀 안에 있었습니다. 해당 원음을 새로 추론하면서 250 ms 입력창의 시작·중앙·끝을 각각 이 시각에 맞춘 결과, 그림과의 평균 각도 차이는 8.65°·16.88°·16.69°였습니다. 그림 판독 정밀도 0.2° 이내의 점은 각각 20·19·21개였고, 전체 클래스 최댓값이 무음인 점은 45·45·47개였습니다. 공식 음성 활동 정답에서 해당 시각에 발화가 있는 점은 45개였습니다. 그림에 표시할 프레임을 고르는 저자 규칙은 확인되지 않았습니다. [51개 시각별 예측과 음성 활동](evidence/inputs/phase-figure4-clock.json)

PhaseCoder의 배포 마이크 순서와 부록의 방위각 격자를 적용해 RSL2019 시험 원음 80개를 두 환경에서 모두 추론했습니다. 35,064개 구간의 클래스 확률 1,332,432개와 마스크 320개의 해시가 두 실행에서 같았습니다. WebRTC 0·1·2·3 모드에서 각도 MAE는 각각 19.68°·17.97°·15.29°·10.99°, Acc@10은 70.40%·72.60%·76.19%·83.21%였습니다. 논문값은 11.63°와 82.31%입니다. 논문에서 실제 사용한 발화 마스크는 미확정입니다. [공개값과 모드별 실측 차이](evidence/diagnostic-results.csv) · [독립 추론 비교](evidence/inputs/phase-rsl-independent.json)

LOCATA Task 1·2에서는 배포 원음에서 단일 화자가 활동한 250 ms 구간 중심 326개를 확인했습니다. 논문처럼 개발·평가 분할에 같은 가중치를 주고 발화 구간의 방향 클래스 37개를 비교한 진단값은 MAE 7.92262°, Acc@10 84.74206%입니다. 논문값 7.44°와 86.96%에 비해 +0.48262°, −2.21794%p 차이입니다. 공식 배포에는 Task 2가 15개, 논문에는 14개입니다. 정확한 평가 대상과 발화 마스크가 확인될 때까지 두 데이터셋의 판정은 `BLOCKED`입니다. [분할별 프레임 수와 계산 결과](evidence/inputs/phase-locata-appendix-directions.json)

LS-EEND의 공식 합성 예제는 새로 설치한 두 번째 Python 3.10.22 환경에서 원음부터 다시 실행했습니다. 저자 RTTM과 두 직접 실행의 RTTM은 55개 구간 전체가 바이트 단위로 일치했고 SHA-256은 `d5bc31001bbe1306ee8765e5a36d3ae07145bc9cd437ef7bd41c294a8333e54e`입니다. 두 번째 설치에는 패키지 빌드용 도구 세 개가 더 있으며 전체 목록을 기록했습니다. [입력·체크포인트·결과 해시와 두 환경 목록](evidence/inputs/lseend-independent-example.json)

LS-EEND 논문 III-E절은 추론 시 학습 집합에서 관측한 최대 화자 수를 사용한다고 설명합니다. 공개 AMI 학습 회의 136개 중 3개에는 화자가 5명이지만, 배포된 AMI 추론 설정의 상한은 4명입니다. 가장 짧은 개발 회의 IS1008a에서 같은 원음과 가중치로 상한을 5명으로 적용했을 때, 9,438프레임 중 다섯 번째 화자의 활성 프레임은 0개였고 앞 네 화자의 이진 판정은 29개 달랐습니다. 각 설정의 전체 결과는 별도로 검증합니다. [입력·설정·출력 해시와 학습 회의 목록](evidence/inputs/lseend-speaker-limit.json) · [LS-EEND 원 논문](https://arxiv.org/abs/2410.06670v2)

상한 5명을 적용한 AMI 개발 18회의 DER은 일반 조건 21.76018%, 정답 음성 활동 제공 조건 18.16836%였습니다. 상한 4명의 관측값은 각각 21.56797%, 17.92120%이며 논문값은 20.97%, 16.74%입니다. 개발 전체에서 다섯 번째 출력이 활성화된 프레임은 14개였습니다. [개발 분할별 오류 성분·입출력 해시](evidence/inputs/lseend-training-max-dev.json)

AMI 시험 16회에서 상한 5명의 DER은 일반 조건 21.03049%, 정답 음성 활동 제공 조건 17.33037%였습니다. 논문값 20.76%, 16.66%와 각각 +0.27049%p, +0.67037%p 차이입니다. 다섯 번째 출력이 활성화된 프레임은 49개였습니다. 개발과 시험 모두 논문의 학습 화자 상한을 적용해도 사전 허용 오차를 넘었습니다. [시험 16회의 입력·사후확률·오류 성분](evidence/inputs/lseend-training-max-test.json)

같은 네 출력 화자에서 상한 변경 전후 발화 판정이 달라진 시험 프레임은 4,226개였습니다. 이 중 4,210개에서 다섯 번째 출력은 비활성이었습니다. 개발에서는 해당 3,392개 프레임 모두 다섯 번째 출력이 비활성이었습니다. 상한 변경이 기존 네 화자의 추론에도 영향을 주었음을 녹음별 사후확률에서 확인했습니다. [34회의 프레임별 비교 집계](evidence/inputs/lseend-shared-heads.json)

SPATEX의 6초 저자 데모에서 채널별 PCM을 다시 결합하고 WAV 컨테이너의 작성기 표식을 복원했습니다. 세 장면의 다채널 혼합음과 정답 6개 모두 저자 SHA-256과 일치합니다. 이 입력으로 새 GPU 추론을 실행하자 18채널의 SI-SNRi는 저자 데모의 채널별 값과 최대 0.01429 dB 차이였습니다. 같은 채점기로 저자가 공개한 FLOAT 예측을 읽었을 때 최대 차이는 0.00047 dB였습니다. 저자의 초기 공개 기록에는 2초 시험 WAV를 난수 처리 변경 전에 생성했다고 적혀 있습니다. 공개된 첫 커밋과 현재 커밋의 시험 생성기 및 데이터셋 코드가 바이트 단위로 일치합니다. 논문 원본 500장면의 대조는 아직 불가능합니다. [복원한 6개 원본 해시](evidence/inputs/spatex-author-wav.json) · [장면·채널별 두 출력의 평가](evidence/inputs/spatex-author-metrics.json) · [저자 초기 재현 기록](https://github.com/Wenanzhi/SPATEX/blob/9f9f2b5fe55ddbe15522a45d574526f368a05c48/docs/REPRODUCIBILITY.md)

SPATEX 저자 저장소의 초기 커밋에 남은 2초 시험 장면별 마이크 수를 새로 생성한 혼합음·정답 WAV 3,000개의 실제 채널 수와 대조했습니다. 2–8채널 matched와 unmatched에서 각각 500개 중 같은 427개 장면의 마이크 수가 달랐습니다. 두 조건 모두 장면 000000은 저자 기록 3채널, 생성 WAV 6채널이었습니다. 고정 4채널 조건 500개는 채널 수가 모두 일치했고 원본 파형 해시는 미확인입니다. 초기 저자 표의 unmatched SI-SNRi 평균 13.80135 dB도 최종 논문의 13.82 dB와 구분해 기록했습니다. [장면별 WAV 검산](evidence/inputs/spatex-scene-channels.json) · [저자 원본 장면별 표](https://github.com/Wenanzhi/SPATEX/tree/9f9f2b5fe55ddbe15522a45d574526f368a05c48/results/per_scene/pact_full)

SPATEX의 공식 epoch-85 체크포인트와 배포 설정도 구분해 확인했습니다. 논문 식 (8)은 PCM·IPD·coherence 세 손실을 명시하고, 저자의 배포 기록은 이 체크포인트를 훈련할 때 가중치 0.1의 보조 활동 손실도 사용했다고 밝힙니다. 추론에는 저자가 공개한 epoch-85 가중치를 사용했습니다. [논문 식 (8)](https://arxiv.org/pdf/2611.03119v1) · [저자의 훈련 설정 설명](https://github.com/Wenanzhi/SPATEX/blob/9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05/docs/DATA_AND_METRICS.md#L40-L53)

이 보고서의 관측값은 초기화 후 원본 음성에 모델을 적용한 결과입니다. 기존 코드는 검증한 [외부 백업](evidence/backup.json)에 보존했습니다. 새 환경과 원본 출력은 `/home/yereum/speech-official-XyMSS1`에 있습니다. 배포 시점 실행을 증명하는 원 논문의 커밋이 기재되지 않은 모델은 검증표에 실제 사용한 공식 커밋을 기록했습니다. 허용 오차는 첫 전체 평가 전에 [판정 기준](PROTOCOL.md)으로 고정했습니다.

ArrayDPS Table 2의 첫 4채널 혼합음에서 400단계 추론을 독립된 난수 초기값 다섯 개로 수행했습니다. 회당 84.53–87.02초가 걸렸습니다. 혼합음 복원 SNR로 선택한 세 번째 출력의 SDR은 10.12805 dB, SI-SDR은 9.55078 dB, PESQ는 2.66380, eSTOI는 0.75169였습니다. 저자 데모가 선택한 동일 녹음의 공개 WAV 두 개를 채점한 값은 각각 14.30954 dB, 13.56887 dB, 3.45362, 0.83072였습니다. 원본 혼합음과 정답 PCM은 저자 WAV와 일치합니다. 공개된 다섯 출력에서 저자의 선택 번호를 복원할 수 있는지 별도로 검산했습니다. 이 한 녹음의 점수와 전체 3,000개 점수를 구분했습니다. [다섯 실행·데모 대조](evidence/inputs/arraydps-author-and-local-five.json) · [공식 데모](https://arraydps.github.io/ArrayDPSDemo/)

같은 두 화자의 첫 혼합음을 Table 4의 2채널과 Table 5의 3채널에서도 원음부터 처리했습니다. 각 조건에서 난수 초기값 다섯 개로 400단계씩 추론했습니다. 복원 SNR로 선택한 출력의 SI-SDR은 2채널 6.86147 dB, 3채널 8.69332 dB였습니다. 각 값은 전체 3,000개 중 1개에 해당합니다. 3채널에서 저자가 공개한 다섯 WAV 쌍을 동일한 정답·채점기로 평가한 SI-SDR 범위는 12.64677–13.33774 dB, 신규 추론 다섯 출력은 8.26771–8.76423 dB였습니다. 저자 웹페이지에 이 3채널 조건의 선택 번호와 난수 시드는 표시되지 않았습니다. [저자와 신규 추론의 회차별 대조](evidence/inputs/arraydps-three-channel-trials.json) [입력·출력 해시, 난수 시드, 선택 규칙 및 다섯 번의 점수](evidence/inputs/arraydps-first-observations.json) Table 7의 첫 3화자·4채널 혼합음에서 공식 IVA 초기화의 SI-SDR은 CUDA에서 3.72066 dB, CPU에서 3.72062 dB였습니다. CUDA에서 이어진 400단계 추론 다섯 출력의 SI-SDR은 −0.23085~1.93290 dB였고 최대 복원 SNR로 선택한 출력은 −0.23085 dB였습니다. 이 녹음에서는 화자별 SI-SDR도 세 명 모두 초기화보다 낮았습니다. [공통 원음과 초기화·최종 출력의 화자별 점수](evidence/inputs/arraydps-iva-first-cuda.json)

같은 4채널 원음·공식 체크포인트·난수 시드 200400000을 고정하고, 배포 README의 SMS-WSJ 추론 설정도 대조했습니다. 2단계 최소 시험 후 400단계를 실행한 결과, 논문 수식을 따른 경로의 첫 SI-SDR은 9.54231 dB, README 경로는 13.25112 dB였습니다. 두 경로의 복원 SNR은 19.36285 dB와 23.87783 dB였습니다. 두 실행에서 후방 확률 기울기 계산, IVA 정규화, 참조 채널 가중치와 확산 설정이 함께 달라집니다. 저자의 첫 공개 출력은 SI-SDR 13.45976 dB였으며 저자의 실제 난수 시드는 확인되지 않았습니다. [파형 해시·실행 설정·같은 채점기로 측정한 네 지표](evidence/inputs/arraydps-readme-comparison.json)

배포된 기울기 계산·IVA 정규화·시간 적분 코드를 유지하고 논문 부록의 수치 설정을 입력한 대조 실행의 SI-SDR은 9.50994 dB였습니다. 이 한 녹음에서 README 대비 −3.74118 dB의 차이는 기울기 수정 패치를 적용하기 전에도 발생했습니다. 이 대조에서는 hop, 확산 잡음 설정과 참조 채널 가중치·적용 조건이 함께 바뀌므로 개별 설정의 효과는 확정할 수 없습니다. [동일 시드의 세 경로와 저장 파형 대조](evidence/inputs/arraydps-release-gradient-comparison.json)

ArrayDPS 원본 PyTorch 1.11.0 환경에서 같은 원음·시드로 400단계를 CPU에서도 마쳤습니다. 논문 부록 설정의 SI-SDR은 CPU 9.44462 dB와 CUDA 9.54231 dB였고, 화자별 추정 파형의 상관계수는 각각 0.99700, 0.99483이었습니다. 이 녹음에서 두 런타임의 차이는 README 설정과 논문 설정 간 차이보다 작았습니다. [CPU·CUDA의 모델 소스 해시와 파형 비교](evidence/inputs/arraydps-original-runtime-comparison.json)

| 모델 | 검증 결과와 차이의 근거 |
|---|---|
| pyannote Community-1 | AMI의 공식 테스트 회의 16개, only_words RTTM, 공식 UEM, collar 0, 겹침 포함. SDM 19.90953%와 혼합 헤드셋 17.04934%를 관측했습니다. 비교값은 모델 배포 카드의 19.9%와 17.0%입니다. 두 조건 모두 별도 설치 환경에서 원음 16개씩 다시 추론해 동일한 DER을 얻었습니다. SDM의 추가 독립 실행에서 파이프라인 내부의 탐욕적 대응으로 계산한 DER은 19.90953%였습니다. 공식 benchmark가 RTTM을 쓰기 전에 계산한 첫 DER은 SDM 19.90861%, 혼합 헤드셋 17.04854%입니다. 혼합 헤드셋 WAV 16개는 추가 배포처의 LFS SHA-256과도 일치합니다. |
| DiariZen | WavLM-Large 80% 16초 모델과 WeSpeaker 임베딩을 사용했습니다. GPU batch 32에서 메모리 부족이 발생했습니다. batch 4로 바꿔 공식 예제와 첫 전체 회의 EN2002b의 RTTM이 저자 버전 CPU 출력과 바이트 단위로 일치하는지 확인했습니다. AMI 전체 bundled dscore의 OVERALL DER은 13.98722%로, 공개 14.0%와 −0.01278%p 차이입니다. AliMeeting 20회 전체 DER은 12.48545%로 공개 12.5%와 −0.01455%p 차이입니다. 두 분할의 독립 검증 상태는 CSV에 기록합니다. |
| DiCoW v3.3 Turbo | AMI 원본 수동 주석 1.6.2와 NOTSOFAR-1 160개 원본 단일채널 녹음으로 공식 cutset을 생성했습니다. 저자 예제와 beam 5 원음 소규모 디코딩 및 5초 tcpWER 채점을 실행했습니다. 논문 경로는 TS-ASR의 beam 5, CTC 0.2와 5초 collar tcpWER를 사용합니다. decode-only의 불필요한 학습 데이터 로딩 수정 및 예제 타임스탬프 수정 diff를 보존했습니다. |
| NVIDIA Nemotron 3 Diarization | AMI 혼합 헤드셋 30.4초에서 독립 환경 두 곳이 각각 DER 9.25659%, SCA 87.50%, 화자 수 MAE 0.125를 기록했습니다. 공개 DER은 9.25%입니다. 1.04초에서도 독립 두 실행의 DER 9.50422%, SCA 81.25%, MAE 0.1875가 세 기준을 통과했습니다. NOTSOFAR-1 단일채널 160개 회의·장치 쌍의 30.4초 조건은 DER 10.96973%로 공개 11.00%에 가깝지만 SCA는 78.75%로 공개 78.12%와 달랐습니다. 같은 지연 시간의 SDM에서 공개 11.14% 대비 11.42599%이며 SCA도 6.25%p 차이 납니다. 공개 기준 레이블, 회의별 원음 및 추론 설정은 확보했습니다. 저자의 회의별 예측과의 최초 수치 불일치 위치는 미확정입니다. NOTSOFAR-1 혼합 헤드셋 160조건의 DER은 6.84177%, 공개 6.77%입니다. 메모리에 맞춰 공식 특징 추출기의 배치 분할 한계를 36,000초에서 3,000초로 조정했습니다. 길이가 다른 원음 2개에 대한 직접 추출과 분할 추출의 특징값 및 패딩 차이는 0이었습니다. |
| LS-EEND | AMI 전체 DER 21.21262%, 논문 20.76%, 차이 +0.45262%p입니다. 공식 예제 RTTM 일치, 논문 시기 커밋과 현재 소스의 IS1009a logits 최대 차이 0을 확인했습니다. AMI 개발 분할 18개의 DER은 21.56797%로 공개 20.97%보다 0.59797%p 높습니다. 시험·개발 분할의 원음 길이와 겹침 비율은 원 논문 Table II의 보고값과 대조했습니다. 시험한 입력 전처리에서 저자가 사용한 Kaldi wav.scp 및 중간 특징과의 일치 여부는 미확정입니다. |
| MOSS-Transcribe-Diarize | 0.9B 모델과 v7 논문을 비교합니다. 공식 AISHELL-4 20개 8채널의 논문 지정 채널 평균과 협력 프로젝트가 공개한 입력을 대조했습니다. SGLang 입력 20개 모두 전체 PCM이 1번 채널과 일치합니다. Podcast 25개에서 마지막 자막 시각의 최솟값·평균·최댓값과 화자 수 범위가 논문과 일치합니다. Movies의 유효 주석 784개에서 최단·최장 길이 및 화자 수 범위가 일치하고 평균 11.600초는 공개 11.526초와 차이가 있습니다. 서로 다른 전처리에서 얻은 점수는 따로 관리합니다. Movies 800개 전체에서 논문 프롬프트와 시간표시 정답으로 얻은 CER은 8.18927%, cpCER은 15.85579%입니다. 논문 공개값은 6.36%, 12.76%입니다. |
| SPATEX | 공식 epoch 85, 공식 생성기, 검증된 LibriSpeech test-clean을 썼습니다. 2–8마이크 matched 500장면의 참조 채널 SI-SNRi는 14.41370 dB, 논문 14.23 dB입니다. 같은 크기의 unmatched 500장면에서는 13.47090 dB로 공개 13.82 dB보다 0.34910 dB 낮았습니다. 고정 4마이크 500장면에서 같은 variable-array 가중치는 13.21274 dB였습니다. 2–8마이크 matched 500장면에서 추출 전후의 방향 변화인 DOA drift는 2.56134°(논문 2.871°), 변화가 5° 이내인 비율은 90.8%(논문 90.4%)였습니다. 저자는 재생성 결과와 논문 채점 WAV의 바이트 일치를 확인하지 않았다고 명시했습니다. 9–10마이크 세트와 고정 배열 전용 가중치는 해당 배포본에 없습니다. |
| Dixtral (QA) | NSF-QA 공개 eval 원음, 질문과 요약 참조를 확보했습니다. 3개 배포 커밋의 eval 질문 파일은 같은 Git blob입니다. 논문 Table 1의 entity 1,092문항, yes/no 1,515문항에 대해 공개 파일에서는 1,087개와 1,510개를 확인했습니다. 코드의 compute_qa_metrics는 예측을 저장하고 점수 사전을 비웁니다. 논문이 사용한 질문 ID 및 판정 결과가 필요합니다. 별도 요약 조건의 379화자 × 2기기와 5개 참조 전체에서 ROUGE-L은 38.27549점이었습니다. 논문값은 41.4점입니다. |
| PhaseCoder | 공개 가중치 95개 텐서가 모두 배포본과 일치합니다. 독립 방향 대조와 논문 그림은 부호 있는 10° 격자를 지지했습니다. RSL 시험 80개와 LOCATA 정적 녹음 31개의 진단 결과는 아래에 기록했습니다. 논문의 발화 프레임 목록, 무음 클래스 처리, LOCATA Task 2에서 빠진 녹음 ID가 필요합니다. |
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

DiariZen의 NOTSOFAR-1 원음 160개와 주석 80개의 해시를 Microsoft 배포본과 대조했습니다. 가공 전 발화 주석으로 산출한 DER은 20.47974%였습니다. CHiME 공식 정규화 결과가 빈 발화를 제외하자 저자가 공개한 학습용 RTTM 526개 모두에서 발화 시각과 화자 분할이 정확히 일치했습니다. 이 변환을 적용한 시험 DER은 17.88824%로 공개값 17.9%와 −0.01176%p 차이입니다. 독립 환경의 160개 출력 RTTM이 첫 실행과 모두 바이트 단위로 일치했고 전체 DER도 17.88824%였습니다. [공식 원음 확인](evidence/inputs/nsf-microsoft-origin.json) · [526개 주석 비교](evidence/inputs/diarizen-nsf-reference.json) · [수정 전후 점수](evidence/inputs/diarizen-nsf-score.json)

NOTSOFAR-1 시험 정답도 CHiME 배포 코드의 `normalize_notsofar1_annotation`으로 직접 검산했습니다. Microsoft의 원본 전사 80개에 공식 세션·화자 매핑을 적용했습니다. 160개 장치 녹음의 채점용 RTTM에서 32,270개 구간의 시작·종료·화자와 중복 횟수가 모두 일치했습니다. 저자의 `test_sc/rttm` 자체는 공개되지 않았으며, 이 비교는 정규화된 공식 평가 주석과의 내용 일치를 확인합니다. [시험 전체 대조](evidence/inputs/diarizen-nsf-challenge-eval.json) · [공식 주석 변환 함수](https://github.com/chimechallenge/chime-utils/blob/152882404f572d40769ef02bf91c5a9a9cfc9c78/chime_utils/dgen/notsofar1.py#L84-L115) · [Microsoft 평가 분할](https://github.com/microsoft/NOTSOFAR1-CHALLENGE)

Community-1은 MSDWild의 공식 few.val 490개를 원음부터 추론했습니다. 저장된 RTTM의 DER은 탐욕적 대응 23.42712%, 최적 대응 23.41686%이며 배포값은 22.8%입니다. 공개된 이전 버전의 녹음별 평가 보고서와 대조하면 정답 발화 초 수는 490개에서 반올림 오차 이내였습니다. 같은 버전의 공개 예측 RTTM을 파이프라인의 탐욕적 채점기에 입력한 DER은 25.05026%로 당시 보고서의 25.33%와 달랐습니다. 평가 영역 차이로 일부 파일의 오경보 차이는 설명되지만 전체 차이의 원인은 아직 확인하지 못했습니다. [녹음별 대조](evidence/inputs/community-msd-vox-protocol.json) · [평가 영역 대조](evidence/inputs/community-msdwild-regions.json)

Nemotron의 전체 분할 실행 14건에서 공식 화자 수 함수를 각 녹음에 직접 적용했습니다. 14건 모두 기존 산출값과 SCA·화자 수 MAE가 일치했습니다. [녹음별 정답과 추정 화자 수](evidence/inputs/nemo-speaker-counting.json)

Dixtral의 저자 저장소와 NSF-QA 배포본, 저자의 NOTSOFAR 포크 두 브랜치를 확인했습니다. 논문의 Gemini 판정 프롬프트와 채점 구현은 해당 배포에 없습니다. [조사한 리비전과 파일 목록 대조](evidence/inputs/dixtral-judge-assets.json)

MOSS의 AISHELL-4에서는 20개 공식 TextGrid의 10,572개 발화에서 전사·시각·화자 배정이 배포된 평가 정답과 모두 일치했습니다. 협력 프로젝트의 채점기와 논문 부록 A.2에서 지정한 괄호·태그 제거를 적용한 점수를 함께 보존합니다. 부록 A.1의 LaTeX에서 직접 추출한 Movies 입력 지시는 기본 타임스탬프 지시와 달랐습니다. 같은 3.80초 원음에서 지시를 바꾸어 출력 형식이 달라지는 것을 확인했습니다. 기본 지시로 생성한 Movies 41건은 수정 전 진단으로 보존했습니다. [공식 지시문과 소스 해시](locks/moss-paper-prompts.json) · [같은 원음의 변경 전후 출력 해시](evidence/inputs/moss-paper-prompt-pilot.json) · [AISHELL 주석 검증](evidence/inputs/moss-aishell-reference.json) · [데이터셋 길이 산정 기준](evidence/inputs/moss-duration-basis.json)

RAMC 시험 분할 43개 녹음과 대응하는 전사 43개를 OpenSLR 원 배포본에서 검증했습니다. 전체 압축 파일 SHA-256은 `65d2ff24cc3cd1312d70a008387abea81fd24aa82ac52b18cd1f8630107dc3e5`입니다. [RAMC 원본 확인 기록](.artifacts/data/ramc/origin.json)

DiariZen Table I와 공개 시험 원음의 헤더·채점 정답을 비교했습니다. 일곱 데이터셋 모두 녹음 수와 총시간이 표의 정밀도에서 일치했습니다. RAMC에서는 공식 변환기가 대화마다 참가자 2명 외에 공통 ID `G00000000`을 세 번째 화자로 기록합니다. 원전사에서 이 ID의 2,358개 구간(합계 2,045.14초)은 미식별 표식 `[*]` 1,360개, `[+]` 628개, 웃음 279개, `[SONANT]` 86개, 음악 5개였습니다. 첫 대화에서 동일한 원음 추론 결과와 동일 채점 구간에 배포 정답을 적용한 DER은 28.53478%, 두 참가자의 구간만 남기면 29.44650%였습니다. 43개 전체를 원음부터 추론한 뒤 동일한 채점 범위에서 비교하면 배포 정답은 DER 11.51613%, 두 참가자의 정답은 11.03924%였습니다. 논문값은 11.0%입니다. 자동으로 채점 범위를 다시 계산하면 3개 대화의 경계도 바뀌므로, 이 대조에는 배포 정답으로 만든 공통 평가 범위를 고정했습니다. 논문 저자가 이 ID를 처리한 규칙이 확인될 때까지 RAMC는 `PROTOCOL_UNVERIFIED`입니다. [두 정답을 적용한 전체 대조](evidence/inputs/diarizen-ramc-label-control-full.json) AMI·AliMeeting은 원음으로 구한 녹음당 평균이 각각 33.984분·32.330분이며 표의 34.1분·32.4분은 표에 적힌 총시간을 녹음 수로 나눠 반올림한 값과 일치합니다. [일곱 평가 분할](evidence/inputs/diarizen-test-splits.json) · [RAMC 원전사 및 두 정답의 해시](evidence/inputs/ramc-placeholder.json) · [첫 대화의 채점 대조](evidence/inputs/diarizen-ramc-label-control-first.json) · [데이터 제공자의 변환 코드](https://github.com/MagicHub-io/MagicData-RAMC/blob/3f945d23f3707fd2a7972f6730ebc5053d5f15bb/sd/scripts/prepare_magicdata_180h.py#L65-L90)


SPATEX의 공식 2초 세 설정은 입력 디렉터리 경로를 제외한 모든 값이 재생성 설정과 일치했습니다. 저자가 원본 장면 ID와 출력을 공개한 별도 6초 데모 세 개에서 최초 차이를 확인했습니다. 같은 ID로 재생성한 matched 장면은 마이크 7개, 공개 장면은 6개였습니다. unmatched 장면은 각각 6개와 8개였습니다. 고정 배열에서는 목표 방위가 180.358°와 321.185°로 달랐습니다. 저자가 배포한 원음 채널에 공식 가중치를 직접 적용한 출력의 최대 샘플 차이는 각각 0.00135, 0.00204, 0.00394였습니다. 2초 벤치마크의 원본 WAV와 장면별 설정은 여전히 필요합니다. [장면별 파형·좌표·해시 대조](evidence/inputs/spatex-published-scenes.json)

MOSS Movies의 자막이 있는 배포본과 타임스탬프가 없는 배포본에서 오디오 SHA-256은 800개 전부 일치했습니다. 논문 정규화 후 전사 내용이 다른 녹음은 3개, 화자별 내용이 다른 녹음은 5개였습니다. 두 배포의 주석을 각각 사용해 동일한 새 원음 추론을 채점합니다. [두 공개본의 녹음별 대조](evidence/inputs/moss-movies-references.json)

MOSS Movies 800개 전체에서 부록 A.1 프롬프트로 탐욕적 디코딩을 마쳤습니다. 논문 CER·cpCER·Δcp는 6.36%, 12.76%, 6.40%p입니다. 부록 A.2 정규화를 적용한 뒤 시간표시가 있는 정답으로 측정한 값은 8.18927%, 15.85579%, 7.66652%p였고, 같은 예측과 시간표시 없는 정답에서는 8.17030%, 14.46482%, 6.29452%p였습니다. 두 배포본 모두 정규화 후 텍스트가 빈 정답이 16개였습니다. 추가로 11개 원음의 정답은 시간표시 배포본에 단일 화자 태그가 있고 다른 배포본에는 태그가 없습니다. 이 11개가 cpCER에서 차지하는 분자는 962, 분모는 839자이며 태그 없는 정답은 배포 채점기에서 해당 지표의 집계 대상에서 빠졌습니다. [공개 정답별 분자·분모와 해당 녹음 목록](evidence/inputs/moss-movies-error-counts.json)

녹음 val_000145는 체크포인트 기본값인 5,120토큰까지 같은 발화를 반복했습니다. 이 출력 하나가 시간표시 정답 전체 CER 오류 5,154개 중 1,703개를 차지했습니다. 출력 토큰 수를 기록한 799개 중 상한에 도달한 녹음은 이 한 개였고 초기 파일 1개의 출력 토큰 수는 미기록입니다. 두 정답의 전체 점수에는 800개 예측을 모두 제출했습니다. [출력 해시와 오류 기여도](evidence/inputs/moss-movies-error-counts.json) · [생성 토큰 상한](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/blob/10304d926740cf5a5cee05a268086e3265197910/generation_config.json)

MOSS Movies 원음 800개에서 배포 전처리기로 읽은 16 kHz 파형은 원본 PCM 148,118,772개와 모두 일치했습니다. CPU에서 계산한 Whisper log-mel 값 192,000,000개는 협력 프로젝트 SGLang Omni의 일반·단축 전처리 두 경로와 각각 일치했습니다. 실제 ASR 실행은 CUDA를 사용했으며 이 비교에서는 디코더를 실행하지 않았습니다. [음원별 파형·특징 해시](evidence/inputs/moss-movies-features-cpu.json) · [고정한 SGLang 전처리 소스](https://github.com/sgl-project/sglang-omni/blob/91d06c70b00746c0b2b84db12a318240db360f1d/sglang_omni/models/moss_transcribe_diarize/fast_features.py)

동일 원음에 배포 함수의 CUDA bfloat16 자동 정밀도를 적용하면 SGLang CPU 경로와 특징값이 최대 0.001221 달랐습니다. 인코더 입력 형식인 bfloat16으로 변환한 뒤에도 192,000,000개 값 중 21,902,707개가 달랐습니다. 반복 출력이 발생한 val_000145에서 실제 생성 시 캡처한 입력 특징의 해시를 재현했습니다. 다른 입력과 가중치를 고정하고 8,462개 bfloat16 값이 다른 CPU 특징으로 교체한 뒤 재생성한 첫 96개 토큰은 모두 같았습니다. 반복이 시작된 이 구간에서는 전처리 차이가 출력 차이를 설명하지 못합니다. [800개 CUDA 입력 대조](evidence/inputs/moss-movies-features-cuda-autocast.json) · [96토큰 대조 실행](evidence/inputs/moss-movies-prefix-serving-features.json)

같은 7.4초 원음에서 의존성 버전을 바꿔 반복이 시작되는 지점을 검사했습니다. v7 제출일 직전 배포된 Transformers 5.14.1과 전체 평가에서 사용한 5.24.1은 프롬프트·음향 특징 등 다섯 입력 텐서의 해시와 처음 96개 생성 토큰 ID가 모두 같았습니다. 두 출력에서 반복 문구가 같은 위치에 나타났습니다. 이 검사는 두 버전에서 반복이 시작되는 현상을 확인한 것으로, 저자 실행 환경이나 나머지 5,024토큰은 확인되지 않았습니다. [제출일 기준 휠과 해시](locks/moss-july-runtime.json) · [5.14.1 토큰 및 입력](evidence/inputs/moss-movies-prefix-july.json) · [5.24.1 토큰 및 입력](evidence/inputs/moss-movies-prefix-current.json) · [재실행 명령](recipes/moss_july_control.sh)

PhaseCoder에서는 녹음 좌표를 0°, 90°, 180°, 270°에서 수집한 보정음 5개로 검사했습니다. 마이크 6쌍에서 측정 지연과 기하학적 예측의 최대 차이는 녹음별 0.33–1.33샘플이었습니다. RSL 시험 원음 80개의 38클래스 출력에서, 외부 VAD가 발화를 검출한 프레임의 방향 37개 중 최댓값을 선택하는 진단도 수행했습니다. WebRTC의 네 모드에서 각도 MAE는 90.67–90.83°, Acc@10은 4.94–6.11%였습니다. 논문에 명시되지 않은 무음 클래스 처리 하나로 점수 차이가 해소되지는 않았습니다. [녹음 좌표 검증](evidence/inputs/phase-rsl-angle-calibrations.json) · [발화 조건부 진단](evidence/inputs/phase-rsl-spoken-direction.json)

DiariZen의 공식 AISHELL-4 SoX 명령은 8채널을 PCM16 단일채널로 변환하면서 자동 디더를 적용합니다. 동일한 원음의 첫 4초를 두 번 변환하면 64,000개 샘플 중 28,791개가 달랐고 최대 차이는 PCM16 2단위였습니다. 원인 대조에서만 디더를 끄자 모든 샘플이 일치했습니다. 실제 20개 독립 실행에는 공식 명령을 그대로 사용했습니다. 20개 출력 해시가 모두 달랐고 모든 샘플 차이는 2단위 이내였습니다. [효과 체인·대조 시험·녹음별 분포](evidence/inputs/diarizen-sox-dither.json)

AISHELL-4 전체의 첫 DER은 9.82409%, 독립 환경의 DER은 9.98412%였습니다. 논문값 9.8%와의 차이는 각각 +0.02409%p와 +0.18412%p로, 판정은 `INDEPENDENT_MISMATCH`입니다. 동일한 원음 20개를 다시 전처리·추론한 두 실행의 RTTM은 20개 모두 달랐습니다. 가장 큰 차이가 난 L_R004S02C01에서는 개별 DER이 9.17654%에서 12.03769%로 변했고, 정답 화자 7명에 대해 각각 6명과 5명을 추론했습니다. 첫 실행의 다른 19개 예측을 고정하고 이 회의의 RTTM만 독립 출력으로 바꿔 채점하자 DER이 0.14481%p 상승했습니다. 두 전체 실행 간 차이 0.16003%p의 90.49%입니다. [회의별 화자 수·정답·출력 해시·DER](evidence/inputs/diarizen-aishell-independent.json)

MSDWild에서는 공개된 3.1 RTTM과 평가표 사이의 화자 배정 차이도 검사했습니다. 정답 화자 시간이 0.04초 이상 달랐던 소규모 화자 집합 92개에서 가능한 모든 부분 일대일 대응을 열거했습니다. 85개는 어떤 배정으로도 공개된 정답 일치 시간을 재구성할 수 없었습니다. 이 계산은 RTTM의 밀리초 반올림과 평가표의 반올림 오차를 허용합니다. 공개된 구간과 동일한 구간을 가정하면 화자 라벨을 바꾸거나 무음 평가 영역을 줄이는 것만으로는 이 85개의 차이를 설명할 수 없습니다. [녹음별 가능한 대응과 오차 상한](evidence/inputs/community-msdwild-assignments.json)

두 AISHELL-4 변환 파형을 같은 CPU 환경과 같은 DiariZen 가중치로 비교하면 첫 16초 입력창의 178번 프레임에서 처음으로 발화 판정이 갈립니다. 첫 파형에서는 무음 클래스의 로짓이 단일 화자보다 0.02900 높았고, 독립 변환 파형에서는 단일 화자의 로짓이 무음보다 0.01247 높았습니다. 이 녹음 전체에서 겹치는 입력창을 각각 세면 1,105,017개 프레임 중 3,826개에서 이진 화자 활동이 달랐습니다. [파형·분류기 출력 해시와 전체 로짓](evidence/inputs/diarizen-sox-powerset.json)

같은 CPU·환경·가중치를 고정하고 L_R004S02C01 전체에 두 SoX 변환 파형을 차례로 입력했습니다. 첫 변환은 6명·DER 9.17654%, 두 번째 변환은 5명·12.03769%였습니다. 각각의 GPU 실행과 DER이 일치했고, 두 번째 변환은 RTTM의 SHA-256까지 일치했습니다. 첫 변환의 CPU·GPU RTTM 구간 수는 402개와 401개였습니다. CPU에서 두 입력을 비교하면 분할 단계의 이진 값 6,495개가 달랐고, 임베딩과 클러스터링을 거쳐 최종 화자 수도 달라졌습니다. 이 회의에서 전체 실행 간 DER 차이를 재현하는 데 SoX 파형 차이만으로 충분했습니다. [파형·단계별 출력·점수](evidence/inputs/diarizen-sox-crossover-cpu.json)

MSDWild 저자가 배포한 정답 세 가지를 대조했습니다. `few.val.rttm`과 전체 `all.rttm`의 시험 부분에서 490개 녹음, 화자 구간 14,209개의 행과 순서가 일치했습니다. 녹음별 RTTM으로 분리한 바이트도 490개 모두 저자의 각 Git blob과 일치했습니다. [정답 파일별 해시](evidence/inputs/msdwild-reference-releases.json)

Nemotron AliMeeting 근거리 30.4초 조건의 화자 수 정확도는 95%이고 배포값은 90%입니다. 화자 수가 달랐던 유일한 녹음 R8009_M8028은 정답 2명, 추론 3명입니다. 추가로 검출된 화자의 두 구간은 1,363.17–1,366.21초와 1,422.79–1,423.22초입니다. 짧은 헤드셋 채널에 적용한 무음 패딩은 1,922.94초부터 마지막 0.066초입니다. 저자의 녹음별 예측과 정확한 믹싱 출력은 공개 자료에서 확인하지 못했습니다. [20개 회의의 화자 수·발화 시각 대조](evidence/inputs/nemo-ali-near-count-timing.json)

Nemotron AliMeeting near 20개에서 원본 헤드셋 60개의 PCM 해시를 검증하고 정수 샘플로 혼합음을 다시 계산했습니다. 전체 620,527,372개 샘플에서 실행 입력과 산술평균의 차이는 24비트 PCM 한 단위의 3분의 1 이하였습니다. 길이가 다른 8개 회의의 끝부분은 합계 5,335샘플(0.33344초)입니다. 그 구간의 강제 정렬 정답과 완료된 세 지연 조건의 예측에는 화자 발화가 없었습니다. NVIDIA의 원 혼합 WAV와 헤드셋 길이 처리 규칙은 확인되지 않아 세 조건의 프로토콜 판정은 유지했습니다. [음원·정답·예측별 검산](evidence/inputs/nemo-ali-headset-pcm.json) · [NVIDIA가 명시한 헤드셋 혼합 조건](https://huggingface.co/nvidia/Nemotron-3-Diarization#evaluation-dataset)

Nemotron AMI SDM 1.04초에서 두 환경은 시험 회의 16개 전체에서 DER 12.86302%를 기록했습니다. 원 논문 Table 1의 12.80%와 +0.06302%p 차이로 DER 허용 오차에 들었습니다. 프레임별 출력 38,044,800개와 RTTM 16쌍이 정확히 같았고 두 실행에서 화자 수 정확도 81.25%, MAE 0.25가 나왔습니다. 배포표의 화자 수 정확도 87.50%, MAE 0.125와 차이가 있어 이 조건의 전체 판정은 `SCORE_MISMATCH`입니다. [프레임별 독립 추론 비교](evidence/inputs/nemo-sdm-1.04-repeat-frames.json) · [논문 DER 대조](evidence/inputs/nemo-paper-table1.json)

Nemotron AMI SDM에서 측정한 세 지연 조건 모두 화자 수를 틀린 회의는 ES2004a·ES2004b·EN2002c였습니다. 30.4초 조건은 16회 중 13회 정답이고, 공개 SCA 87.50%는 14회 정답에 해당합니다. ES2004a에서는 최적 화자 대응 뒤 남은 출력이 41개 구간·총 19.16초이며, 저장한 후행확률의 최댓값은 0.91406입니다. 같은 회의의 혼합 헤드셋에서는 화자 수가 세 조건 모두 정확했습니다. 저자의 회의별 결과가 없어 어느 회의가 공개값과 달랐는지는 확인할 수 없습니다. [6개 전체 실행의 후행확률·화자 대응·구간](evidence/inputs/nemo-ami-unmatched-tracks.json)

화자 수가 달랐던 ES2004a와 ES2004b의 전체 SDM 원음으로 메모리 절약용 전처리를 검사했습니다. 배포 체크포인트의 bfloat16 특징 추출기에 두 녹음을 함께 넣어 기본 36,000초와 실행값 3,000초를 비교했습니다. CPU와 CUDA 각각에서 유효 프레임 104,935개와 234,549개 및 배치 패딩까지 두 설정의 원소 차이가 0이었습니다. CPU와 CUDA 간의 특징 해시는 서로 달랐습니다. 실제 벤치마크는 CUDA에서 실행했고, 논문 저자의 중간 특징은 공개 자료에서 확인하지 못했습니다. [두 회의 전체 CUDA 특징](evidence/inputs/nemo-frontend-full-sdm-cuda.json) · [전체 CPU 특징](evidence/inputs/nemo-frontend-full-sdm-cpu.json)

Community-1의 AliMeeting 녹음 R8002_M8002_MS802를 CPU 환경 두 개에서 각각 추론했습니다. pyannote.audio 4.0.0과 PyTorch 2.8.0을 고정하고 pyannote.core, NumPy, SciPy, scikit-learn에 2025년 9월 당시 설치 가능한 버전을 적용한 환경을 비교했습니다. 입력 파형, 세그멘테이션, 화자 수, 임베딩, 프레임별 화자 배정이 모두 바이트 단위로 일치했습니다. 양쪽의 RTTM 1,014개 구간도 기존 전체 20개 녹음 실행에서 나온 해당 RTTM과 일치했습니다. [버전·단계별 대조](evidence/inputs/community-dependency-probe.json)

LS-EEND 개발 녹음 IS1008a에서 같은 8 kHz PCM을 저자 Kaldi 로더의 파일 경로와 파이프로 각각 읽었습니다. 로더의 float64·float32 차이로 특징값은 최대 0.00005925, 화자 출력 로짓은 최대 0.002185만큼 달랐습니다. 9,438프레임 × 4화자의 이진 발화 판정은 모두 일치했습니다. [원음·특징·로짓 대조](evidence/inputs/lseend-kaldi-reader.json)

LS-EEND Table II의 AMI 겹침 비율을 공개 정답 두 종류로 각각 계산했습니다. 학습 136개·개발 18개·시험 16개에서 단어만 포함한 정답은 각각 13.38844%, 14.13095%, 14.58210%로 논문의 13.4%, 14.1%, 14.6%와 일치했습니다. 발성 소리까지 포함한 정답은 같은 회의에서 15.70426%, 16.48908%, 16.16385%였습니다. [정답 340개 해시와 분할별 겹침 시간](evidence/inputs/lseend-annotation-sets.json)

LS-EEND의 공식 Lightning 평가 프로그램으로 IS1008a를 직접 실행했습니다. 공개 AMI 가중치에 남아 있는 이전 디코더 이름과 체크포인트 딕셔너리 형식 때문에 원 코드의 로딩이 실패했습니다. 저자 스트리밍 코드의 이름 대응을 적용했고 체크포인트 하나를 엄격히 로드했습니다. 공식 평가 프로그램이 파일로 저장한 37,752개 로짓을 기존 모델 호출 경로와 비교한 최대 차이는 0.00000644였고, 발화 판정 37,752개가 모두 같았습니다. [평가 진입점 수정](patches/lseend-real-checkpoint.patch) · [가중치·공식 추론 출력 해시](evidence/inputs/lseend-official-test-step.json)

Dixtral QA의 가장 짧은 평가 녹음에서 저자 데이터셋의 질문 인덱스와 공식 collator를 거쳐 모델에 들어가는 네 텐서를 검사했습니다. 원음과 목표 화자, 질문이 같을 때 입력 토큰, attention mask, 오디오 특징, 화자 활동 마스크가 모두 요약 실행 경로와 일치했습니다. [공식 경로의 입력별 해시](evidence/inputs/dixtral-summary-input-parity.json)

Dixtral의 공개 평가 주석 파일 81개와 마이크별 원음 160개를 저자 배포 해시로 검증했습니다. 질문 7,861개가 두 기기의 평가 입력에 각각 한 번씩 연결됐고, 379화자의 요약 참조 1,895개도 두 기기에서 모두 일치했습니다. Table 1과 공개 주석의 차이는 entity −5, topic 0, yes/no −5, detail −2, emotion +7입니다. 이 차이는 공개 파일 자체에서 확인됩니다. [80개 회의와 기기별 질문 대조](evidence/inputs/dixtral-eval-roster.json)

Dixtral Table 4에서 실제로 평가한 세 질문 유형을 배포 주석과 두 기기에 적용하면 내용 8,924건, 감정 2,304건, 성별 884건입니다. 각 유형의 첫 질문을 원음에서 직접 디코딩한 뒤 화자·질문·참조·오디오 해시를 다시 대조했습니다. 전체 정확도 산출에는 논문의 Gemini 2.5 Flash 판정 프롬프트와 정확한 평가 문항 목록이 필요합니다. [3개 질문 실행 검증](evidence/inputs/dixtral-table4-qa-pilot.json) · [저자 저장소의 판정 자료 조사](evidence/inputs/dixtral-judge-assets.json)

Community-1의 AliMeeting 입력 검사에서 마이크 1의 PCM을 원본 8채널 전체의 해시와 비교하던 오류를 수정했습니다. 첫 회의에서 수정 사항을 검산한 뒤, 발행처의 9,555,497,666바이트 아카이브 전체를 SHA-256과 CRC64로 검증했습니다. 시험 원음 20개에서 추출한 마이크 1의 PCM 총 620,727,557샘플이 추론용 FLAC와 모두 일치했고, 공식 벤치마크의 입력 로더가 20개를 모두 열었습니다. [최소 샘플의 수정 전후 비교](evidence/inputs/community-alimeeting-channel1-pilot.json) · [20개 원음·채널별 해시](evidence/inputs/alimeeting-microphone1.json)

PhaseCoder RSL2019 개발 음원에서는 14,876개 녹음, 119,803개 구간을 추론한 다음 2채널 WAV를 만났습니다. `RSL_100_210_F001_30.wav`의 크기는 98,247샘플 × 2채널입니다. 재개 코드는 네 마이크의 원음이 없는 파일을 별도로 기록합니다. 이미 처리한 구간은 원음 해시를 대조한 뒤 건너뜁니다. [중단 시점과 처리된 녹음 목록](evidence/inputs/rsl-dev-stereo-interruption.json) · [재개 전후 파일 하나에서의 출력 대조](evidence/inputs/rsl-dev-coverage-pilot.json)

PhaseCoder Table 1의 소형 모델에 필요한 1.5M 가중치는 저자 저장소와 공개 릴리스에서 확인하지 못했습니다. 배포 저장소에 있는 체크포인트는 6,138,437개 학습 파라미터의 중형 모델 하나입니다. 소형 모델의 RSL 개발·시험 및 LOCATA 점수는 별도 조건 세 개로 기록했습니다. 중형 모델은 논문 4.1절의 이동 화자 평가(공개 MAE 9.85°)도 추적합니다. Figure 4의 회의에서 250 ms 구간 99개의 원음 추론과 원본 마이크 시계·위치 추적값을 대조했습니다. 발화가 있는 유효 중심 72개에서 방향 37개 중 최댓값의 MAE는 13.83112°였고, 모델이 무음 대신 방향을 출력한 5개만 집계한 MAE는 5.28916°였습니다. [공개 체크포인트 확인](evidence/inputs/phase-checkpoint-availability.json) · [논문 4.1절 및 Table 1](https://arxiv.org/abs/2601.21124v2)

DiariZen Table 8의 VoxConverse 232개 원음을 2화자 겹침 체크포인트로 추론한 DER은 9.187083435176307%입니다. 공개 9.2%와 −0.012916564823693%p 차이로 독립 재실행을 기다립니다. 최초 dscore가 정답 병합 과정에서 추가된 빈 줄 232개를 거부했습니다. 정답 원본 해시와 19,479개 구간의 토큰 순서를 검증한 후 가장 짧은 녹음에서 수정 사항을 확인하고 전체 232개의 새 추론 출력을 채점했습니다. [정답 수정 전후 검증](evidence/inputs/diarizen-vox-reference.json)

LS-EEND 공식 Lightning 평가 경로의 AMI 개발 18개 전체 DER은 21.56797%로 논문 20.97%보다 0.59797%p 높았습니다. 348,011프레임과 화자 4개에서 기존 검산 경로와 로짓 최대 차이는 0.000159584였고 이진 판정 1,392,044개가 모두 일치했습니다. 체크포인트 로딩 결함을 고친 뒤에도 점수 차이가 남습니다. [실행 기록과 해시](evidence/execution.tar.gz)

PhaseCoder의 LOCATA 이동 화자 Task 3 전체 원음 8건(개발 3건, 평가 5건)과 위치·발화 주석을 두 환경에서 처리했습니다. 743구간의 38개 클래스 확률 28,234개가 두 실행에서 모두 일치했습니다. 발화와 위치 추적이 유효한 466구간의 MAE는 두 실행 모두 12.58482°로 논문 9.85°보다 2.73482° 높았습니다. 모델이 방향을 검출한 45구간에서는 5.76690°였습니다. 개발·평가에 같은 비중을 주면 각각 12.43577°, 5.86680°입니다. 논문에 사용한 발화 마스크와 무음 처리 규칙이 미확인이라 정확한 조건은 `BLOCKED`입니다. [48개 원본 파일과 첫 실행](evidence/inputs/phase-locata-task3-full.json) · [독립 추론과 녹음별 확률 대조](evidence/inputs/phase-locata-task3-independent.json)

LS-EEND의 AMI 시험 16개도 공식 Lightning 경로에서 끝까지 평가했습니다. DER은 21.21262%로 공개 20.76%와 +0.45262%p 차이입니다. 326,232프레임에서 로짓의 부호와 공식 채점기에 전달한 화자 판정 1,304,928개가 모두 기존 검산 경로와 같았습니다. 두 경로 사이의 차이는 개발·시험 어느 쪽에서도 논문값과의 차이를 설명하지 못했습니다. [시험 파일별 검산](evidence/inputs/lseend-native-test.json) · [개발 파일별 검산](evidence/inputs/lseend-native-dev.json)

Community-1의 AVA-AVD 입력 54건에 대해 저자의 발화 경계 클립과 배포 평가의 300초 고정창이 겹치는 255,467,929개 PCM 샘플을 직접 대조했습니다. 모든 샘플이 일치했습니다. 고정창 밖에 놓인 샘플 112개까지 포함하면 저자 경계의 FLAC 54건을 원래 SHA-256과 동일하게 복원할 수 있습니다. [클립별 시작 샘플·길이·해시](evidence/inputs/ava-clipping-pcm.json)

SPATEX Table 3의 고정 배열 학습 모델은 별도 가중치 `97.pt`를 사용했습니다. 저자 저장소의 이전 커밋에는 장면 500개별 결과가 남아 있고, 합계는 논문의 SI-SNRi 13.22 dB, ΔIPD 0.627, ΔITD 4.75와 표기 정밀도까지 일치합니다. 공개 이력의 일곱 커밋에서 찾은 모델 파일은 가변 배열 학습용 epoch 85 하나였습니다. 고정 배열 가중치가 필요한 이 조건은 `BLOCKED`입니다. Table 1의 네 학습 변형도 공개 설정·저자 집계와 실제 배포된 가중치를 구분해 기록했습니다. [공식 파일 이력과 표별 근거](evidence/inputs/spatex-checkpoint-coverage.json)

Community-1의 공식 benchmark는 원음 추론 직후의 시간 정밀도로 DER을 계산하고 전체 분할 끝에서 CSV를 씁니다. 재부팅으로 일부 회의의 정확한 채점 내역을 잃은 뒤, 새 실행에서는 공식 채점이 끝난 각 녹음의 원래 구간·트랙·화자와 시간 성분을 즉시 저장합니다. MSDWild 02944의 원음 20.15494초를 다시 넣은 시험에서 관측 코드를 넣기 전후의 RTTM과 공식 CSV가 각각 바이트 단위로 일치했습니다. 별도로 설치한 채점기가 보존된 원래 시간 구간으로 복원한 DER은 23.69818%였고 모든 성분이 일치했습니다. [원음과 채점 성분 해시](evidence/inputs/community-native-trace-pilot.json) · [관측 코드](recipes/community_native_trace.py)

LibriSpeechMix 3화자의 입력 검산은 혼합음 1530에서 1샘플 길이 차이를 발견했습니다. 검산 코드가 공개 지연을 직접 샘플로 반올림한 반면, DiCoW의 고정된 Lhotse는 왼쪽 패딩 시간을 먼저 소수점 8자리로 저장한 뒤 샘플로 변환합니다. 1530과 2121에서 각각 한 화자의 시작점이 1샘플 늦어졌습니다. 두 원음에서 수정 전·후 위치와 파형을 먼저 대조했고, 이어 2,620개 전부에서 공식 ASR 입력이 재구성 파형과 일치했습니다. 실제 추론에는 처음부터 공식 Lhotse를 사용했습니다. [1530의 최초 불일치](evidence/inputs/dicow-lsmix-3-waveforms-test-clean-3mix-1530.json) · [2121의 위치 대조](evidence/inputs/dicow-lsmix-3-waveforms-test-clean-3mix-2121.json) · [전체 검산](evidence/inputs/dicow-lsmix-3-waveforms.json)

작업 디스크 여유가 1.02GiB였을 때 중단된 패키지 설치의 임시 디렉터리 21개와 이전 베이스라인의 다운로드 조각 437개를 정리했습니다. 각 조각의 SHA-256과 바이트 범위를 완성된 공식 체크포인트 및 외부 백업의 해당 멤버와 대조했습니다. 외부 백업 아카이브 전체 SHA-256도 재검증했습니다. 정리 직후 여유는 13.35GiB였고, 새 환경의 공식 배포 파일 106개는 다시 검산을 통과했습니다. [삭제한 조각·대응 가중치·검증 기록](evidence/inputs/storage-cleanup-20261126.json)

Dixtral `+decode=qa_ft`는 QA 가중치에 전사용 `decode/w_lora.yaml`을 상속합니다. 병합 완료된 공식 체크포인트를 직접 로드하고, 원 구성의 beam 1·최대 새 토큰 4,000·cpWER·원래 마스크를 사용했습니다. CPU에서는 첫 LibriSpeechMix 녹음의 bfloat16 모델에 float32 마스크를 곱한 뒤 LayerNorm이 혼합 dtype 예외를 냈습니다. 저자 데모의 마스크 입력 정밀도를 따라 CPU 마스크를 은닉 상태와 같은 dtype으로 변환했습니다. 세 개 원음에서 새 전사를 생성한 뒤 독립 채점기의 삽입·삭제·치환 개수를 공식 채점과 대조했습니다. GPU 전체 평가 레시피는 고정된 공식 소스를 사용합니다. 원래 모델 식별자와 로컬 체크포인트 경로를 공식 전사 전처리기에 각각 전달했으며, 1·2·3화자의 4개 배치에서 토큰·특징·마스크를 포함한 모든 텐서가 같았습니다. 다섯 분할의 모든 묶음에서 저자의 순서와 2개씩 짝지은 화자 입력 배치도 확인했습니다. [모델 식별자별 입력 텐서](evidence/inputs/dixtral-asr-input-parity.json) [CPU 수정 diff](patches/dixtral-cpu-stno-precision.patch) · [수정 전 로그 해시와 수정 후 실측](evidence/inputs/dixtral-asr-pilots.json) · [논문과 분할·배치 검증](evidence/inputs/dixtral-asr-protocol.json)

Community-1의 MSDWild 공식 원음 평가에서 녹음 01226의 메모리 내 DER은 46.81649%였지만 공식 RTTM을 읽으면 25.65284%였습니다. 배포 파이프라인은 정답에 대응한 화자에게 문자열 ID를 주고, 추가로 검출한 화자에게 정수 ID를 유지합니다. RTTM은 정수 1과 문자열 "1"을 모두 같은 글자로 기록했습니다. 원래 화자별 ID를 보존하는 추가 RTTM을 만들어 01226 원음을 독립 CPU 환경에서 다시 추론했습니다. 최초 GPU 실행과 새 CPU 실행의 원음, 화자 구간, 공식 채점 성분, RTTM이 일치했습니다. 추가 RTTM의 DER은 46.81624%입니다. 전체 490건에서 같은 ID 충돌은 11건이었고, 화자를 구별해 내보낸 결과는 동일 가중치를 직접 호출한 490건의 화자별 구간과 모두 일치했습니다. 배포값 22.8%와 비교하는 점수는 원음 추론 직후의 23.41619%입니다. [최소 녹음 재실행](evidence/inputs/community-msdwild-01226-export-pilot.json) · [전체 화자 ID 검산](evidence/inputs/community-msdwild-rttm-labels.json) · [배포 코드의 ID 매핑](https://github.com/pyannote/pyannote-audio/blob/a1ed3bb0440d33d18622e1cb6b138431cfaf4f7a/src/pyannote/audio/pipelines/speaker_diarization.py#L708-L737)

DiCoW의 WHAM! 시험 잡음 3,000개를 다시 확보한 뒤 기존 LibriMix cutset의 모든 참조 파일을 확인했습니다. 2화자 537건과 3화자 489건에서 공식 Lhotse가 생성한 연장 잡음 파일이 임시 저장소에 없었습니다. 각 분할에서 누락 파일 한 개를 원 배포 잡음과 지정 gain으로 재생성해 화자 분할기에 입력한 혼합음 WAV 해시와 대조한 뒤 전체를 복원했습니다. 2·3화자 각 3,000개 입력 해시가 전부 일치했습니다. 원음 실행기는 잡음 포함 조건에서 누락된 참조 파일을 발견하면 같은 공식 함수를 호출합니다. [2화자 시험](evidence/inputs/dicow-libri2-both-waveforms.json) · [3화자 시험](evidence/inputs/dicow-libri3-both-waveforms.json)

Community-1의 추가 RTTM을 첫 버전으로 다른 프로세스에서 생성했을 때 녹음 01226의 해시가 달랐습니다. 문자열로 같은 이름을 가진 두 ID를 순회하는 순서가 달라진 것이 원인이었습니다. 정렬 기준에 ID의 자료형과 원래 값을 포함한 후, 서로 다른 Python 해시 시드로 실행한 CPU 원음 추론·한 건 검산·490건 전체 변환에서 01226의 추가 RTTM SHA-256이 모두 `6a273d2beff44965560e917a5ef6e81997d2983c13dad0877d99beaff97f267b`로 일치했습니다. 수정 전 파일과 비교 실패 로그는 실행 아카이브에 보존했습니다. [수정 전 녹음](evidence/inputs/community-msdwild-01226-export-pilot.json) · [수정 후 원음 재실행](evidence/inputs/community-msdwild-01226-stable-export.json) · [전체 변환](evidence/inputs/community-msdwild-rttm-labels.json)

SPATEX Figure 2에서 방향 단서를 ±5°, ±10°, ±15°로 바꿔도 참조 신호와 마이크 좌표는 같습니다. 공식 평가기가 추론과 채점을 마친 뒤 출력을 float32로 저장하도록 했습니다. +5° 한 장면의 유효 마이크 4개와 패딩을 포함한 8 × 16,000샘플을 다시 읽고, 별도 환경에서 혼합음·정답과 비교했습니다. 정답 방향 359.84370°, 출력 방향 183.11951°에서 저자의 선형 배열 반사 모호성 처리를 거치면 방위차는 2.96320°입니다. 참조 마이크의 SI-SNRi는 7.63470 dB입니다. 표 1·2의 마이크 9–10개 조건은 기하 조건당 1,000장면(9개 500장면, 10개 500장면)으로 평가 단위 표기를 교정했습니다. 고정된 저자 저장소에는 이 두 기하 조건의 원본 파형과 평가 구성이 없습니다. [파일과 지표 검산](evidence/inputs/spatex-figure2-pilot-wave.json) · [논문 평가 조건](https://arxiv.org/pdf/2611.03119v1) · [저자 초기 공개 설정](https://github.com/Wenanzhi/SPATEX/tree/9f9f2b5fe55ddbe15522a45d574526f368a05c48/data_protocol)

DiCoW의 AMI IHM-mix 10.98971% 판정은 공식 평가 로더의 배치 순서를 검산한 뒤 수정했습니다. 두 환경은 같은 오류 9,877개를 냈지만, 회의별 프로세스로 나누면서 화자 배치 32개 중 27개가 달라졌습니다. 첫 불일치는 EN2002c의 마지막 화자와 EN2002d의 첫 화자를 다른 배치로 보낸 지점입니다. 로더의 실제 인덱스 접근으로 화자 순서를 확인하고, 평가 프로세스는 두 화자의 배치가 끝나는 지점에서만 나누도록 수정했습니다. 규칙이 같은 첫 두 회의의 원본 전사·체크포인트·실행 환경을 검산하고, 남은 구간은 원음부터 디코딩합니다. LibriSpeechMix 1화자는 ID 정렬로 1,310개 중 110개 배치가 달라졌습니다. 배포 순서 첫 배치의 전사 두 파일은 이전 전사와 바이트 단위로 일치했고, 71단어에서 오류가 없었습니다. [공식 순서 비교](evidence/inputs/dicow-native-batch-order.json) · [동일 원음의 배치 교차 시험](evidence/inputs/dicow-native-order-pilot.json)

SPATEX의 2–8마이크 matched 및 고정 4마이크 장면 500개씩을 별도 CPU 환경에서 다시 처리했습니다. matched의 SI-SNRi는 첫 실행과 평균 0.00000613 dB 차이였지만 녹음 단위의 최대 절대 차이는 0.30280 dB였습니다. 저자 공간 평가기의 masked SRP-PHAT를 별도 설치에서 실행한 matched 첫 장면의 방위차는 1.11896°였고, 첫 실행의 1.11897°와 대조했습니다. unmatched 500건과 matched의 방위차·보존율은 각각 독립 실행 중입니다. [고정 4마이크의 3개 지표](evidence/inputs/spatex-1_4ch_fixed-paired-acoustics.json) · [matched의 7개 지표](evidence/inputs/spatex-3_var_match-paired-acoustics.json) · [다채널 공간 평가 예제](evidence/inputs/spatex-matched-doa-independent-pilot.json)

LibriSpeechMix 배포 레시피는 작업자 4개에서 먼저 완료된 순서로 cutset을 작성합니다. 별도 디렉터리에서 두 번 준비한 7,860건은 무작위 무음 패딩 식별자를 제외한 모든 입력 필드가 이전에 고정한 목록과 같았습니다. 2화자 분할에서 2,620개 화자 쌍은 두 준비 실행에 모두 존재했지만, 같은 위치에 있던 쌍은 1,981개였습니다. 새 준비 명령은 저자와 같은 작업자 수를 사용하며, 명령 재호출 후 이미 저장된 입력 목록 12개의 SHA-256이 일치했습니다. [분할별 준비 비교](evidence/inputs/dicow-librispeechmix-preparation-order.json)

Dixtral의 한 문항 단위 독립 요약과 QA 실행이 GPU를 기다리던 시점에 두 대기 작업을 종료했습니다. 독립 요약 64개, 내용·감정·성별 답변 131개와 전체 요약 758개의 기존 점수 파일 해시를 보존했습니다. 두 실행 명령 모두 논문 저자의 네 문항 단위 평가기로 연결합니다. [기존 실측의 파일별 SHA-256](evidence/inputs/dixtral-single-question-handoff.json) · [같은 CPU에서 배치 크기만 바꾼 원음 시험](evidence/inputs/dixtral-cpu-native-batch-comparison.json)

PhaseCoder 독립 환경에서 Zenodo 배포 압축파일의 개발 발화 `RSL_100_155_F001_16.wav`를 읽고 공식 체크포인트로 10프레임을 추론했습니다. 원음과 확률 배열 380개의 SHA-256이 첫 실행과 일치했습니다. 소규모 시험은 1 MiB씩 한 요청을 미리 받도록 수정했습니다. 전체 개발 평가에서는 기존과 동일하게 8 MiB 블록을 사용하며 검증한 원본 배포 크기는 18,450,132,997바이트입니다. 공개본에 들어 있는 2채널 녹음은 4마이크 입력을 구성할 수 없어 별도 집계합니다. [첫 개발 발화의 원음·모델·확률 검증](evidence/inputs/phase-rsl-dev-independent-pilot.json)

DiCoW의 변경된 원음 순서로 첫 224개를 실제 추론한 결과, 같은 원음의 기존 순서와 224개 전사 해시, 정답 5,277단어와 오류 67개가 일치했습니다. [224개 원음과 각 배치의 전사 해시](evidence/inputs/dicow-native-order-prefix-224.json)

SPATEX Figure 2의 방향 단서 오차 0°에서 고정 4마이크 원음 두 개를 하나의 GPU 배치로 처리한 뒤, 저장한 파형과 원음으로 두 지표를 다시 계산했습니다. 장면 000000과 000001의 참조 채널 SI-SNRi는 9.30779 dB와 20.54966 dB, 출력과 정답의 방향 차이는 1.63690°와 0.03517°였습니다. CUDA 할당 상한 30%에서 측정한 최대 예약 메모리는 4,284,481,536바이트입니다. 같은 상한을 사용해 500장면 전체의 각도별 원음 추론을 실행합니다. [소규모 시험의 원음·출력 해시와 검산](evidence/inputs/spatex-figure2-cuda-pilot-wave.json)
