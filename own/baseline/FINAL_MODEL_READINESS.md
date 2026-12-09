# 연구용 베이스라인 검증 상태

126개 등록 조건을 분모로 한다. 공개 inference 경로 8/8, 모델 단위 필수 구성요소 6/8, 승인 범위 Strict READY 4/8, 논문 전체 Strict 완료 0/8이다. 아래의 연구 사용 범위는 검증한 입력·산출물에 한정한다.

| 모델 | 공개 inference | 필수 구성요소 | 논문 구현과 대조한 범위 | 승인 READY | 논문 전체 | 연구 사용 범위 및 제한 |
|---|---|---|---|---|---|---|
| Community-1 | 예 | 완료 | 승인 조건 | 예 | 미완 | 단일채널 RTTM. MSDWild 판본과 RAMC 채점 구간 미확인 |
| DiariZen | 예 | 완료 | 승인 조건, 2·4-speaker powerset | 예 | 미완 | 단일채널 RTTM. AISHELL-4의 repeatable SoX 입력에서 두 모델 모두 설치 간 20/20 RTTM 바이트 일치. 논문 당시 PCM 미확인 |
| DiCoW v3.3 | 예 | 완료 | 승인 oracle/estimated 경로 | 예 | 미완 | 시간·화자별 ASR. Plaza에서 연구용 마스크·decoder 개입 후 594/594토큰 일치. 논문 batch 명세 미확인 |
| Dixtral_QA | 예 | 완료 | 승인 cpWER 경로 | 예 | 미완 | 등록한 LibriSpeechMix 조건. 긴 요약·QA 공식 채점 미검증 |
| Nemotron-3 | 예 | 완료 | 원본 streaming 모델 및 16 GB 호환 실행 | 미달 | 미완 | latency별 RTTM. 원본 CUDA 배치는 NOTSOFAR-1 SC·MHM의 8조건에서 실행했다. AMI·AliMeeting 16조건에서 최대 묶음의 원본 CUDA 출력 대조가 남았다. [실행 증빙](audit/resolution-20261207/nemo-vram.json) |
| LS-EEND | 예 | 완료 | 공개 AMI 체크포인트와 공식 scorer | 승인 조건 0개 | 미완 | 8 kHz diarization. AMI 및 oracle SAD의 DER 불일치 |
| SPATEX | 예 | 부분 | variable-array epoch 85 | 승인 조건 0개 | 미완 | 공통 CLI는 4마이크 입력에도 공개 epoch 85를 사용한다. 직접파 지연으로 두 음원을 구별할 수 있는 개발 요청에서 조용한 목표 추출은 공개 모델 30/30, fixed-4 single-target Adam 3,400은 1/30이었다. [실제 RIR과 검증 결과](audit/resolution-20261207/spatex-linear-array.json) |
| PhaseCoder | 예 | 부분 | 공개 6M RAW encoder | 승인 조건 0개 | 미완 | 3–8채널 방위 및 무출력 프레임. 1.5M 임의 배열 일반화 미달. Gemma 로컬 Adam 11,000에서 등록 G3는 8/8, 개발 화자 위치 교환 T2 거리 순서는 0/3. 로컬 평가 4,096문항·24/24셀, 저자 공식 0/24셀. [로컬 결과](audit/sprint-20261208/gemma-terminal/REPORT.md) [G3 자유 생성 판정](audit/final-20261206/gemma/original-g3-11000/g3-verdict.json) |

승인 범위 35조건에는 Community-1 6개, DiariZen 10개, DiCoW 8개, Dixtral 3개, Nemotron 8개가 들어 있다. 처음 네 모델의 27개가 통과했다. 남은 8개는 Nemotron의 AMI SDM·AliMeeting Far 각각 네 latency다. LS-EEND의 AMI 조건은 승인 범위에서 철회됐고 SPATEX·PhaseCoder의 등록 조건은 전체 논문 원장에 있다. 세 모델 모두 승인 범위 안에서 통과를 판정할 조건이 0개다. [승인 범위 정의](research_baseline/approved_scope.json) · [126조건 원장](FINAL_REPRODUCTION_LEDGER.csv)

현행 PASS는 35/126, 승인 조건 27/35다. 사후 결정을 제외하면 각각 29/126, 21/35다. Gemma 공식 평가 24셀은 126개 조건과 별도로 관리하며 완료 0/24다. 설치 A/B는 동일 물리 호스트를 사용한다. 공통 입력·체크포인트 파일의 해시, 설치별 환경 lock 및 출력별 독립 디렉터리는 원장에서 확인할 수 있다. [조건 원장](FINAL_REPRODUCTION_LEDGER.csv) · [Gemma Table 3](research_baseline/paper_faithful/GEMMA_TABLE3_20261203.csv) · [CLI 입력 계약](research_baseline/README.md)


동결 인수 패키지의 승인 검사는 223/223, 범위 밖 검사는 33/43으로 전체 256/266이었다. 12월 3일과 266개 항목의 판정이 모두 같았다. 범위 밖 10개 중 6개는 RAMC 참조 출처, 4개는 Community-1의 MSDWild·RAMC 재채점이었다. 검증기의 고장 주입 대조 73개도 모두 검출했다. [항목별 결과](evidence/inputs/acceptance-test-20261207-1710.json) · [이전 검사와 차이](audit/resolution-20261207/package-acceptance.json)

## 실제 다중화자 녹음의 공통 CLI 검증

두 고정 음원의 LOCATA 개발 녹음 한 건을 공통 진입점으로 8/8 모델에서 끝까지 실행했다. Community-1, DiariZen v2, Nemotron은 각각 두 화자, LS-EEND는 발화 구간 0개를 반환했다. DiCoW와 Dixtral은 Community-1의 추정 RTTM에서 두 화자별 transcript를 생성했다. PhaseCoder RAW는 완전한 250 ms 프레임 25개 중 2개에서 방위를 출력했다. SPATEX는 4채널·8 kHz 파형 50,421샘플을 복원했다. 이 실행으로 측정한 것은 입출력 계약, 경과 시간, 메모리와 출력 무결성이다. 이 녹음에서 DER·WER나 위치 정확도는 산출하지 않았다. [모델별 실행 영수증](audit/resolution-20261207/locata-cli) · [공식 LOCATA 녹음 구성](https://www.lms.tf.fau.de/locata-datasets/)

연구 배포의 확인 범위는 위 표의 모델별 사용 범위 및 제한을 따른다. 전 조건·장시간·무제한 입력에서 논문 결과까지 검증한 모델은 0/8이다. 승인 범위 내 수치 재현 및 회귀 채점 완료 모델은 4/8이다. 추가 녹음 1건은 장시간 사용의 정확도 검증에 포함하지 않았다.

Gemma Table 3의 요구 분모는 spatial SFT 24셀이다. 같은 표에 실린 untuned control 24셀은 이 분모에서 제외한다. Synthetic 12셀과 RSL2019 12셀 각각에 논문값·데이터·task·단위를 대응했다. 현재 E4B backbone은 로컬 훈련에 로드되며, 남은 의존성은 저자 SFT·학습 완료 adapter/projector와 공식 평가 자료다. [현재 24셀](FINAL_GEMMA_METRICS.csv)

공개 PhaseCoder 6M의 3·4·5·6·7·8채널 입력을 같은 LOCATA 원음에서 좌표와 함께 선택했다. 공통 CLI와 공식 함수의 전체 150개 프레임 판정과 시간이 일치했다. 채널 수 순으로 25프레임 중 0·8·6·4·8·2개에서 방위를 출력했다. 기존 8채널 CSV의 SHA-256도 일치했다. [채널별 전수 대조](audit/resolution-20261207/phase-array-cli.json)

16 kHz UMA16 실녹음에서 3·5·8개 마이크를 비연속 순서로 선택해 PhaseCoder CLI에 직접 전달했다. 동일 물리 채널을 PCM에서 먼저 선택한 WAV와 각 8프레임의 CSV가 바이트 단위로 일치했다. 2개와 9개를 요청하면 입력 오류를 반환했다. [녹음·채널 순서·출력 해시](audit/resolution-20261207/phase-uma-subsets.json)

LS-EEND 공통 CLI의 recurrent 경로로 49분 32.256초의 AMI EN2002c 전체 녹음을 처리했다. 원본 두 대역폭 파일의 해시를 검증했고, 29,723프레임 원래 posterior에서 만든 1,250개 구간의 RTTM과 CLI 결과가 바이트 단위로 일치했다. 이 호스트 CPU에서 67.30초, peak RSS 1,091,100 KiB였다. 이 검증의 기준은 공개 recurrent decoder의 원래 출력이다. [장시간 실측](audit/resolution-20261207/lseend-long-cli.json)

DiCoW의 `--respect-frame-mask`를 실제 독립 AMI 개발 발췌 31.25초에서 공통 CLI로 실행했다. Oracle RTTM의 단일 화자로 전사했으며 최종 timestamp는 31.24초였다. [입력 해시·실행 시간·RSS](audit/resolution-20261207/dicow-mask-recording.json)

공통 CLI에서 실제 부동소수점 WAV의 NaN·무한대를 추론 전에 검사한다. 수정 전에는 NaN이 들어 있는 16 kHz 음성과 빈 추정 RTTM으로 DiCoW가 정상 종료하여 JSON을 게시했다. 수정 후 같은 입력은 오류로 종료했다. 각 모델의 채널 수·표본율을 맞춘 별도 WAV로 8/8 모델 모두 오류와 결과 파일 미생성을 확인했다. UMA16에서 사용하지 않는 채널만 무한대인 경우에는 선택한 정상 채널의 추론이 완료됐다. [모델별 입력 해시와 실제 오류](audit/resolution-20261207/nonfinite-cli.json)

LS-EEND 공통 CLI에서 `--max-speakers 5 --frontend kaldi-file`로 같은 AMI checkpoint의 5슬롯 입력 계약을 검증했다. TS3004b(37분 26초, 698구간), 별도 IB4001(29분 41초, 631구간) 모두 batch와 recurrent decoder에서 보존된 원본 RTTM과 바이트 단위로 일치했다. 기본 WAV 판독으로 실행하면 TS3004b의 한 화자 구간이 100 ms 짧았다. 이 녹음의 다섯 번째 슬롯은 1프레임 활성이다. [8개 조합의 출력](audit/resolution-20261207/lseend-frontends/complete.json)

DiariZen 원본 AISHELL-4 출력 중 M_R003S05C01의 마지막 발화가 녹음 끝을 각각 118 ms, 97 ms 넘어서 DiCoW·Dixtral 활동 입력 판독기가 거부했다. 공통 diarization CLI에 `--clip-to-audio`를 추가해 녹음 길이 안의 RTTM을 별도로 내보낼 수 있다. 실제 두 모델 40개 결과에서 모두 ASR 활동 판독을 통과했고, 원래 구간이 녹음 내에 있던 38개 파일은 바이트가 같았다. [녹음별 원본·변환 해시 및 마지막 구간](audit/resolution-20261207/diarization-rttm-archive.json)

DiariZen v2에서 AMI EN2002a의 3.06초와 LOCATA의 5.55초 녹음을 기본 설정과 `--clip-to-audio`로 각각 추론했다. 기본 RTTM은 녹음 끝을 각각 52 ms와 103 ms 넘어 추정 화자 입력 검사에서 거부되었다. 경계 처리를 켠 두 RTTM은 각각 2개·4개 발화 구간을 보존하고 검사를 통과했다. [공통 CLI 실행 결과](audit/resolution-20261207/diarization-rttm-cli.json)
