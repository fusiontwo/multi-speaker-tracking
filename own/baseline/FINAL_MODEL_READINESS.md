# 연구용 베이스라인 검증 상태

126개 등록 조건을 분모로 한다. 공개 inference 경로 8/8, 모델 단위 필수 구성요소 6/8, 승인 범위 Strict READY 4/8, 논문 전체 Strict 완료 0/8이다. 아래의 연구 사용 범위는 검증한 입력·산출물에 한정한다.

| 모델 | 공개 inference | 필수 구성요소 | 논문 구현과 대조한 범위 | 승인 READY | 논문 전체 | 연구 사용 범위 및 제한 |
|---|---|---|---|---|---|---|
| Community-1 | 예 | 완료 | 승인 조건 | 예 | 미완 | 단일채널 RTTM. MSDWild 판본과 RAMC 채점 구간 미확인 |
| DiariZen | 예 | 완료 | 승인 조건, 2·4-speaker powerset | 예 | 미완 | 단일채널 RTTM. AISHELL-4의 설치 간 차이 미해결 |
| DiCoW v3.3 | 예 | 완료 | 승인 oracle/estimated 경로 | 예 | 미완 | 시간·화자별 ASR. NOTSOFAR의 batch 동등성 미확인 |
| Dixtral_QA | 예 | 완료 | 승인 cpWER 경로 | 예 | 미완 | 등록한 LibriSpeechMix 조건. 긴 요약·QA 공식 채점 미검증 |
| Nemotron-3 | 예 | 완료 | 원본 streaming 모델 및 16 GB 호환 실행 | 미달 | 미완 | latency별 RTTM. 원본 CUDA batching의 성능 미검증 |
| LS-EEND | 예 | 완료 | 공개 AMI 체크포인트와 공식 scorer | 미달 | 미완 | 8 kHz diarization. AMI 및 oracle SAD의 DER 불일치 |
| SPATEX | 예 | 부분 | variable-array epoch 85 | 미달 | 미완 | 주어진 배열·방위의 목표 파형. fixed-4 조용한 화자 추출 미검증 |
| PhaseCoder | 예 | 부분 | 공개 6M RAW encoder | 미달 | 미완 | 8채널 방위 및 무출력 프레임. 1.5M·Gemma 전체 시스템 미검증 |

현행 PASS는 35/126, 승인 조건 27/35다. 사후 결정을 제외하면 각각 29/126, 21/35다. Gemma 공식 평가 24셀은 126개 조건과 별도로 관리하며 완료 0/24다. 설치 A/B는 동일 물리 호스트를 사용한다. 공통 입력·체크포인트 파일의 해시, 설치별 환경 lock 및 출력별 독립 디렉터리는 원장에서 확인할 수 있다. [조건 원장](FINAL_REPRODUCTION_LEDGER.csv) · [Gemma Table 3](research_baseline/paper_faithful/GEMMA_TABLE3_20261203.csv) · [CLI 입력 계약](research_baseline/README.md)
