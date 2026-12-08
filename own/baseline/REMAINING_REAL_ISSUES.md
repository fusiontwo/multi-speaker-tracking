# 실제 잔여 문제

2026년 12월 8일 기준 내부 문제는 아래 다섯 가지다. 같은 원인이 여러 공식 조건에 걸친 경우 한 번 집계했다. 외부 자료가 필요한 조건의 수와 내부 학습 실패 수는 서로 다른 분모다. [조건별 근거·수치](PRACTICAL_REPRODUCTION_LEDGER.csv)

| 내부 문제 | 확인한 범위 | 미해결 및 다음 판단 기준 |
|---|---|---|
| SPATEX fixed-4 | 기존 single-target 독립 dev 방향 4/48, quiet 1/32. 같은 훈련 발화의 위치 교환 0/32, 공개 epoch 85는 32/32. 훈련 발화를 새로 뽑은 분기도 quiet 0/32 | 실제 RIR의 서로 구별 가능한 방향에서 학습한 분리기가 음량과 발화에 의존한다. 기존 G3 12/16과 독립 holdout을 유지한다. 공개 variable-array는 승인 |
| PhaseCoder 1.5M | 임의 배열로 이행한 뒤 붕괴. 90° 좌표 회전에서 공개 6M은 119개 음성 중 109개, 정상 1.5M은 9개, 붕괴 모델은 0개가 10° 안에서 따라감 | 체크포인트 교체 실험에서 Transformer 기여가 확인됐으나 블록 복원 후에도 임의 배열 정확도 7.03%. 별도 좌표 정렬·6M 증류 결과까지 개발방에서 낮다. G4와 독립 검증 미통과 |
| PhaseCoder Gemma | 정상 Adam 2,000, 공간 projector 포함 방위 42/64, 제거 시 2/64, 거리 10/64. T2·T4 자유 생성 0/4, 등록 G3 3/8 | 첫 단계의 16,000개 실제 샘플은 모두 T1. 다음 구간은 T1·T3, 이후 T2·T4가 투입된다. 현재 자유 생성·거리 실패를 교사강제 결과로 대체할 수 없다. 원래 11,000 계획과 최종 G3·독립 평가 유지 |
| Dixtral NOTSOFAR-1 | 24.3% 대비 25.677269%. 동일 원본 mask/prompt, Plaza/Beth 연속 토큰 47부터 주기 11. 녹음 장치 사이 chunk 0–4의 단독 교환으로 반복이 사라지고 5–11 교환에서는 유지됨 | native decoder의 음향 의존 생성 실패. 반복 삭제·penalty를 적용하지 않았다. 원본 설정에서 해당 실패가 사라져 전체 cpWER가 개선되는 증거가 필요 |
| LS-EEND Oracle SAD | 평가 17.306410% 대 16.66%, 개발 17.836695% 대 16.74%. 공개 체크포인트, 8 kHz Kaldi·S5, 100 ms 마스크 위치와 비활성 억제·활성 복원 일치 | 추론 출력과 공식 SAD가 일치해도 잔여 DER는 0.646410·1.096695%p. 안정된 음성 구간에서의 누락·화자 혼동과 논문 당시 평가 입력/체크포인트의 대응이 미해결. 일반 AMI 조건은 종결 |

[SPATEX 교차 실험](audit/resolution-20261207/spatex-crossed-scenes/) · [1.5M 회전](audit/practical-20261208/phase-room-rotation.json) · [1.5M 진단 학습](audit/practical-20261208/phase-distill.json) · [Gemma sampler](audit/practical-20261208/gemma-curriculum.json) · [Dixtral 개입](audit/resolution-20261207/dixtral-chunks.json) · [LS-EEND 오류 구성](audit/resolution-20261207/lseend-oracle.json)

## 외부 의존성

- 공식 모델·학습 자료는 SPATEX fixed-4 97.pt, PhaseCoder 1.5M, PhaseCoder-Gemma 공식 SFT·adapter·평가 입력이다. 저자 공개 트리와 배포 endpoint를 다시 확인했다. 공개 6M·variable-array만으로 해당 자산의 결과를 대체하지 않는다. [조회 결과와 revision](audit/practical-20261208/public-assets.json)
- PhaseCoder LOCATA는 tasks 1+2의 로컬 31개 녹음에서 음성 522프레임, 출력 74프레임(14.18%), 적중 64개다. 출력 조건부 pooled Acc@10은 64/74 = 86.49%, 전체 음성 기준은 64/522 = 12.26%다. 녹음별 동일 가중 평균에서는 조건부 86.59%, 전체 음성 13.09%다. 저자 recording list·speech mask·무출력 처리·평균 방식이 없어 이 두 값을 공식 정확도로 승인할 수 없다. RSL은 저자 frame 선택·정규화가 필요하다. [분모별 전수 집계](audit/final-20261206/locata-populations.json) · [공개 이력·녹음 대조](audit/completion-20261203/phasecoder/release-protocol.json)
- RAMC 공식 RTTM/UEM, Nemotron headset mix 정의, Dixtral QA 채점 prompt·요약 집계, 등록 조건의 제한 음성·LS-EEND 원래 모의 혼합은 각각 조건 원장에서 추적한다. Nemotron에서 양쪽 전체 DER가 확보된 조건 중 0.5%p를 벗어난 조건은 없다. 카드의 세부 지표 초과는 해당 셀에 남겼다. 원본 최대 batching의 나머지 조건은 24 GB 이상 장비 확보 시 검증할 수 있다.
- 작업 디스크의 확인 시점 여유는 약 32.0 GB, admission 기준은 43.5 GB다. 기존 유효 checkpoint를 교체하면서 임시 파일도 쓸 수 있어야 한다. 닫힌 합성 진단 출력 7개에서 바이트 검증을 거친 sparse 처리로 회수한 공간은 0이다. 소스에서 다시 컴파일한 코드와 일치하는 단일 링크 Python 캐시 3,555개에서는 96,526,336바이트를 회수했다. 약 11.5 GB가 더 필요하다. Conda의 회수 가능한 패키지는 0, 별도 대용량 볼륨은 읽기 전용이었다. Gemma 전용 사용자 서비스가 디스크 여유와 기존 CPU·GPU guard가 허용할 때 원래 optimizer를 재개한다. 대기 중에는 update가 발생하지 않는다. 잔여 9,000 update는 이전 실측 기준 약 24.7 GPU시간이다. [실제 자원 상태](audit/practical-20261208/resources.json) · [캐시 회수 기록](audit/practical-20261208/bytecode-space.json) · [보존 검증](audit/practical-20261208/sparse-outputs.jsonl) · [재개 절차](REPRODUCE.md)
