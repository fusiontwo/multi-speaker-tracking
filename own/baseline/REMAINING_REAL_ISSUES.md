# 실제 잔여 문제

2026년 12월 9일 기준 내부 문제는 아래 다섯 가지다. 같은 원인이 여러 공식 조건에 걸친 경우 한 번 집계했다. 외부 자료가 필요한 조건의 수와 내부 학습 실패 수는 서로 다른 분모다. [조건별 근거·수치](PRACTICAL_REPRODUCTION_LEDGER.csv)

| 내부 문제 | 확인한 범위 | 미해결 및 다음 판단 기준 |
|---|---|---|
| SPATEX fixed-4 | 원래 Adam 450·750 모두 ±9 dB quiet 0/32, 진단 Adam 3,400은 독립 dev 방향 4/48·quiet 1/32. 같은 훈련 발화의 위치 교환 0/32, 공개 epoch 85는 32/32. 훈련 발화를 새로 뽑은 분기도 quiet 0/32. 단일 장치의 표본 순서·dropout·BatchNorm·역전파 평균을 수정한 뒤 첫 gradient의 8-rank CPU 원본 대비 상대 오차가 0.761760%에서 0.00000705%로 감소했다. [실측](audit/sprint-20261208/spatex-replica-resume.json) | 실제 RIR의 서로 구별 가능한 방향에서 학습한 분리기가 음량과 발화에 의존한다. 기존 G3 12/16과 독립 holdout을 유지한다. 공개 variable-array는 승인 |
| PhaseCoder 1.5M | 임의 배열로 이행한 뒤 붕괴. 90° 좌표 회전에서 공개 6M은 119개 음성 중 109개, 정상 1.5M은 9개, 붕괴 모델은 0개가 10° 안에서 따라감 | 체크포인트 교체 실험에서 Transformer 기여가 확인됐으나 블록 복원 후에도 임의 배열 정확도 7.03%. 실제 방에서 정상 Small의 최종 방위 head만 다시 맞추면 54/979 → 43/979, 붕괴본은 51/979 → 30/979였다. 같은 원본 위상·좌표는 642/979, 공개 6M은 617/979다. G4 미통과. [분류기 교체 검산](audit/sprint-20261208/phase-room-readout.json) |
| PhaseCoder Gemma | Adam 11,000/11,000. T1·T2·T3·T4 표본은 25,222·20,964·14,364·27,450개, 독립 G3는 8/8이다. 독립 개발 T4의 지정 화자 전사 완전 일치는 정상 입력 13/26·공간 제거 7/26이다. | 두 화자가 발화한 T1 장면의 여섯 필드 동시 일치 0/30, 화자 위치 교환 시 T2 거리 비교 0/3이다. 로컬 24/24셀에서 T1 방위 MAE는 Synthetic 7.45°, RSL 33.29°였다. 공식 평가 0/24다. [전체 로컬 결과](audit/sprint-20261208/gemma-terminal/REPORT.md) [훈련 기록](audit/sprint-20261208/gemma-terminal/optimizer.json) · [개발 자유 생성](audit/sprint-20261208/gemma-terminal/full-development.json) · [실제 위치 교환](audit/sprint-20261208/gemma-terminal/source-exchange.json) |
| Dixtral NOTSOFAR-1 | 원본 25.677269%, 논문 24.3%. 음량만 −7.273046 dB로 바꾼 Plaza에서 Beth가 4,000→444토큰으로 EOS, 오류 4,019→308. 전체 분모를 고정한 한 녹음 교체 대조는 24.102984% | 공개 준비 절차와 일치하는 원본 WAV 160/160의 배포 SHA-256을 검산했다. 다섯 번째 음향 창의 375개 projection 위치만 교환해도 Plaza 최초 100토큰에서 반복이 사라졌다. [encoder·decoder 직접 교환](audit/sprint-20261208/dixtral-encoder-exchange.json) 논문 수치를 낸 실행의 실제 Plaza 출력과 입력 처리 기록은 미확보다. [전체 재생성·독립 검산](audit/sprint-20261208/dixtral-full-gain.json) |
| LS-EEND Oracle SAD | 평가 17.306410% 대 16.66%, 개발 17.836695% 대 16.74%. 공개 체크포인트, 8 kHz Kaldi·S5, 100 ms 마스크 위치와 비활성 억제·활성 복원 일치 | 추론 출력과 공식 SAD가 일치해도 잔여 DER는 0.646410·1.096695%p. 안정된 음성 구간에서의 누락·화자 혼동과 논문 당시 평가 입력/체크포인트의 대응이 미해결. 일반 AMI 조건은 종결 |

[SPATEX 교차 실험](audit/resolution-20261207/spatex-crossed-scenes/) · [1.5M 회전](audit/practical-20261208/phase-room-rotation.json) · [1.5M 진단 학습](audit/practical-20261208/phase-distill.json) · [Gemma sampler](audit/practical-20261208/gemma-curriculum.json) · [Dixtral 개입](audit/resolution-20261207/dixtral-chunks.json) · [LS-EEND 오류 구성](audit/resolution-20261207/lseend-oracle.json)

SPATEX는 같은 64개의 2초 훈련 혼합으로 Adam 750→758을 두 번 별도 실행했다. 원래 loss 선분할과 수정한 gradient 평균 모두 독립 개발 작은 화자 0/32, 자연 혼합 두 방향 전체 0/16이었다. 실제 gradient 오차 개선과 선택 성능을 구분해 기록했다. [두 체크포인트와 독립 개발 점수](audit/sprint-20261208/spatex-rank-continuation.json)

## 외부 의존성

- 공식 모델·학습 자료는 SPATEX fixed-4 97.pt, PhaseCoder 1.5M, PhaseCoder-Gemma 공식 SFT·adapter·평가 입력이다. 저자 공개 트리와 배포 endpoint를 다시 확인했다. 공개 6M·variable-array만으로 해당 자산의 결과를 대체하지 않는다. [조회 결과와 revision](audit/practical-20261208/public-assets.json)
- PhaseCoder LOCATA는 tasks 1+2의 로컬 31개 녹음에서 음성 522프레임, 출력 74프레임(14.18%), 적중 64개다. 출력 조건부 pooled Acc@10은 64/74 = 86.49%, 전체 음성 기준은 64/522 = 12.26%다. 녹음별 동일 가중 평균에서는 조건부 86.59%, 전체 음성 13.09%다. 저자 recording list·speech mask·무출력 처리·평균 방식이 없어 이 두 값을 공식 정확도로 승인할 수 없다. RSL은 저자 frame 선택·정규화가 필요하다. [분모별 전수 집계](audit/final-20261206/locata-populations.json) · [공개 이력·녹음 대조](audit/completion-20261203/phasecoder/release-protocol.json)
- RAMC 공식 RTTM/UEM, Nemotron headset mix 정의, Dixtral QA 채점 prompt·요약 집계, 등록 조건의 제한 음성·LS-EEND 원래 모의 혼합은 각각 조건 원장에서 추적한다. Nemotron에서 양쪽 전체 DER가 확보된 조건 중 0.5%p를 벗어난 조건은 없다. 카드의 세부 지표 초과는 해당 셀에 남겼다. 원본 최대 batching의 나머지 조건은 24 GB 이상 장비 확보 시 검증할 수 있다.
- 12월 8일 16:58의 디스크 부족은 이후 보관 파일 26.13 GB를 쓰기 가능한 NTFS로 이전하면서 해소됐다. 기존 경로에서 SHA-256을 재검증했다. 작업 인수 시 ext4 여유는 50.92 GB였고, 기존 학습기가 Adam 2,955까지 진행해 있었다. 닫힌 Nemotron 진단 파일 5개(6.42 GB)를 같은 볼륨으로 옮긴 뒤 기존 경로에서 다섯 SHA와 PyTorch 역직렬화를 확인했다. 1차 이전 직후 작업 디스크 여유는 56.01 GB였다. 이후 종료된 비교 실행 파일 54개를 추가 이전한 직후에는 59.93 GB를 확보했다. [54개 기존 경로 읽기](audit/sprint-20261208/nemo-comparisons-move.json) Gemma의 실제 과제별 표본과 독립 개발 결과는 스프린트 기록에 있다. [디스크 이전 기록](audit/sprint-20261208/snapshot-move.json) · [체크포인트 검산](audit/sprint-20261208/gemma-progress.json) · [스프린트 결과](audit/sprint-20261208/REPORT.md)
