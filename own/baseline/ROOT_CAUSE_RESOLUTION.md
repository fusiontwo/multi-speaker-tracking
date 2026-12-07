# 원인 개입 및 독립 검증 기록

기준은 2026-12-07 08:38 KST의 35/126이다. 등록 판정 변경 0건이다. 이 문서는 각 원인이 설명하는 범위, 실제 개입 결과와 남은 연구 문제를 구분한다.

| 모델 | 확인된 최초 실패·개입 결과 | 독립 검증·남은 문제 |
|---|---|---|
| SPATEX | 분석식에서 source 방향으로 가까운 마이크가 늦게 도착했다. 전파 지연 부호 수정 후 4개 음원의 GCC-PHAT lag가 실제 직접파 RIR과 모두 일치했다. 별도로 완전 무음 target의 활동 라벨이 130/130 active였다. 수정 후 0/130, BCE logit gradient의 부호가 반전됐다. | train 2개·dev 2개에서 도착 순서 검증. 기존 64개 비무음 target의 8,320 frame에서 활동 라벨 변경 0. 문제가 된 fixed-4 RIR 경로의 파형은 부호 수정 전후 동일. quiet-target 일반화와 G3 미해결. [실측 파형](audit/resolution-20261207/spatex-arrival.json) · [활동 검증](audit/resolution-20261207/spatex-activity.json) |
| PhaseCoder | 중심 마이크에서 원본 MPE가 0/0으로 NaN 128개를 만들었다. 반경 0의 임베딩을 0으로 계산하도록 훈련·CLI를 수정했다. | 비중심 임의 배열 3–8채널에서 공식식과 최대 차이 9.51e−16. 실제 dev-clean 발화의 직접파 렌더를 6M CLI로 8프레임 실행, 6프레임 −20°, 2프레임 무출력. +130° 붕괴·잔향 일반화의 원인으로 입증되지 않았다. [독립 입력](audit/resolution-20261207/phase-centroid.json) |
| Nemotron-3 | 첫 FFN GELU와 다음 Linear를 원래 shape·stride·BF16 입력 및 가중치로 독립 실행했다. 양쪽 설치에서 원래 출력과 각각 100% 일치했다. Linear는 CUDA 13.2와 12.9의 서로 다른 cuBLASLt split-K GEMM kernel로 배정됐다. BF16 reduced-precision reduction을 끄자 두 설치의 Linear 출력 SHA-256이 같아졌다. | Native Linear 11,627/32,768 불일치. 동일 입력의 고정밀 CPU 대조 보존. 원래 GELU는 1,605/131,072 불일치. 양쪽에서 FP64 analytic GELU와 FP32 reduction을 함께 적용하자 첫 업데이트에서 불일치한 module return이 465/477에서 0/477로 줄고 16개 posterior가 모두 일치했다. 전체 길이와 공식 고메모리 batch의 DER는 이 실험으로 확정할 수 없다. [첫 streaming 업데이트](audit/resolution-20261207/causal-receipts.json) [A dispatch](audit/resolution-20261207/nemo-dispatch-A.json) · [B dispatch](audit/resolution-20261207/nemo-dispatch-B.json) · [FP64 대조](audit/resolution-20261207/nemo-reference.json) |
| LS-EEND | 공개 checkpoint·회의별 raw posterior·공식 scorer의 비교를 인수했다. AMI eval/dev 20.992594/21.451234%, oracle SAD에서도 약 17.306/17.837%. | 저자 PCM·feature·posterior와 원본 채점의 연결 미확인. 34개 AMI 회의 양쪽 설치의 posterior에서 공개 SAD의 100 ms 결정을 모두 정확히 복원했다. 10 ms 채점으로 등록한 raw·oracle의 회의별 Miss/FA/confusion/분모가 각각 일치했다. SAD가 일정한 100 ms 블록에 남은 oracle confusion은 eval 218,513/221,323, dev 259,131/263,407 tick이다. [모든 회의별 복원](audit/resolution-20261207/lseend-oracle.json) [회의별 표](audit/completion-20261203/lseend/meetings.csv) |
| DiCoW | 동일 target의 native singleton과 실제 partner에서 첫 raw token 260, segment 21부터 다르다. | 등록 16조건에 대해 양쪽 저장 예측으로 새로 채점했다. NOTSOFAR 원래 batch 사양과 동등성 미확인. [실패 batch](audit/final-20261206/dicow/comparison.json) |
| Dixtral_QA | 원본 가중치 마운트 복구, 두 shard 무결성 통과. 원래 6-stream batch를 원본 환경에서 실행했다. | Plaza/Beth의 zero-based continuation token 47부터 11개 ID가 주기적으로 반복되고 EOS 없이 최대 4,000토큰에서 끝났다. 후처리 전부터 반복이 존재한다. 6/6 transcript가 기존 결과와 동일했다. AMI 독립 재실행에서 4/4 EOS 종료, 353/1,253 cp errors. [원본 ID·배치 증빙](audit/resolution-20261207/causal-receipts.json) 공식 judge·마이크 선택 자료 미확인. [가중치 증빙](audit/completion-20261203/dixtral/public-copy.json) |
| DiariZen | 동일 PCM의 4-speaker 단계별 기존 비교 17/20. 남은 회의는 이전 segmentation batch부터 재개했다. | 과거 2·4-speaker 전체 split의 서로 다른 결과와 동일 PCM 실험을 구분한다. [회의별 상태](audit/diarizen-v2-followup/full-meeting/per-record.tsv) |
| Community-1 | 기존 MSDWild 전체 490개의 이전 release 23.416193%, 8월 공개판 22.846463%. | 22.8% 결과의 공식 revision과 RAMC UEM을 확인하지 못했다. [공개판별 비교](audit/final-20261206/community-cause.json) |

고정 배열의 훈련 epoch 0에서 10,000개, 개발 1,000개의 모든 방향·SIR draw를 원본 seed와 실제 파일 길이로 재구성했다. 8개 실제 RIR 렌더에서 타깃과 첫 source image, source 합과 mixture의 바이트가 같았고 파형 SIR이 추출한 두 gain과 일치했다. 목표가 두 간섭원보다 모두 큰 비율은 훈련 24.3%, 개발 24.8%였다. 훈련 방향의 sin/cos와 각 상대 레벨의 Pearson 상관계수 절댓값은 최대 0.0145였다. 이 결과는 해당 epoch에서 목표가 보통 가장 큰 소리로 생성된다는 가설을 지지하지 않는다. [전수 분포 및 waveform 대조](audit/resolution-20261207/spatex-epoch.json)

공식 single-target objective를 사용하는 공통예산 진단 Adam 3,400, paired 3,400, activity-corrected 3,400은 독립 분기다. corrected의 기존 Adam 3,388에서 optimizer·scaler·RNG를 복원하여 12회 진행했다. 해당 개발 handoff는 7/48, 6/48, 2/48, quiet-target은 3/32, 2/32, 1/32였다. 고정 16개 장면의 반복 학습은 공식 100 epochs × 10,000 scenes / effective batch 8 학습으로 산입하지 않았다. 1.5M의 마지막 정상 연속회전 Adam 98,656에서 알려진 배열의 Acc@10는 92.97%, 새 회전은 83.01%였다. 670,000 clean + 30,000 noisy 공식 학습에 산입한 step은 0이다. [SPATEX 등록](audit/completion-20261203/spatex/single/matched-registration.md) · [PhaseCoder 개발 결과](audit/final-20261206/phase)

Gemma T1-first는 Adam 1,021에서 LoRA, projector, 434개 활성 파라미터의 Adam moments, RNG 및 샘플 위치를 복원했다. Gemma의 KV 공유 layer 15개는 donor의 K/V를 사용하므로 자체 K/V LoRA 텐서 60개에는 Adam moments가 생성되지 않는다. 재개 검사는 실제 모듈의 공유 설정으로 이 텐서를 식별한다. 학습 커서는 매 update atomic checkpoint와 함께 보존한다. Stage 종료 시 T1–T4의 teacher-forced와 free generation을 평가한다. 로컬 계획 11,000회이며, 독립 mixed-task Adam 133은 별도다. Table 3 공식 점수는 0/24다. [저장 시각](audit/final-20261206/gemma/commits.jsonl) · [1,024 개발 대조](audit/final-20261206/gemma/matched-dev/dev-01024.json)

35개 PASS의 양쪽 원래 산출물 70개 전체를 바인딩하고 재채점했다. Community는 pyannote.metrics, DiariZen은 dscore, DiCoW는 tcpWER, Dixtral은 cpWER를 사용했다. 각 결과가 기존 등록 기준을 충족했다. 모델 추론을 새로 수행한 실험과는 별개다. A/B는 동일 물리 호스트의 두 설치다. [등록 근거](audit/completion-20261203/acceptance/pass-bindings.json) · [재채점](audit/resolution-20261207/rescored) · [126조건 원장](FINAL_REPRODUCTION_LEDGER.csv)


## 동일 입력에 대한 인과 대조

- **PhaseCoder 1.5M.** 원래 훈련에 쓰지 않은 dev-clean 64개 발화 풀에서 두 배열에 각각 128개 입력을 만들었다. 같은 신호에서 정상 Adam 98,656, 붕괴 Adam 122,656, 공개 6M을 비교했다. 새로운 회전 정사각형과 임의 3D에서 정상 모델의 forced Acc@10은 85.94%, 1.56%, 붕괴 모델은 둘 다 3.91%, 6M은 100%, 79.69%였다. 정상 모델에 붕괴 모델의 두 Transformer 블록을 이식하면 양쪽 모두 1개 클래스가 되고, 반대로 이식하면 24개 클래스가 된다. 역방향 이식 후 임의 배열 정확도는 7.03%였다. 6M이 실제 방향을 출력한 수는 정사각형 38/128, 임의 배열 33/128이다. forced 점수는 무출력 클래스 선택을 허용하는 점수와 구별한다. 분류 head 단독 복구 시 1개 클래스 그대로다. 첫 블록 전체를 정상 모델에 이식하는 것만으로도 임의 배열에서 1개 클래스가 된다. 복구한 클래스 수와 방위 정확도를 각각 기록했다. [상호 가중치 교체 및 입력 해시](audit/resolution-20261207/phase-graft.json)
- **DiCoW.** 원본 collator로 실제 두 샘플을 패딩한 뒤 target 행만 분리해 디코딩하면 최종 전체 token hash가 처음부터 단독으로 처리한 경우와 같다. 같은 패딩에서 상대 화자를 실제로 동시 디코딩하면 달라진다. 최초 차이는 후처리 후 index 260에서 51619→51620이었다. 두 경로의 native segment에서는 동일 단어들의 시작 timestamp token이 50377→50378로 이미 달랐다. [단독](audit/resolution-20261207/dicow-prefix/single/decision.json) · [동일 패딩 단독](audit/resolution-20261207/dicow-prefix/padded_single/decision.json) · [실제 두 행](audit/resolution-20261207/dicow-prefix/pair/decision.json)
- **Gemma.** Adam 1,021의 등록 개발 답변 8개에서 방위 필드 10/16, 고도 8/16, 거리 1/16이 정확했다. 48개 필드는 모두 파싱됐고 한 답변의 여섯 위치 필드가 동시에 맞은 경우는 없었다. 해당 T1–T4 평가의 acoustic 입력은 잔향 장면 채널 평균에 +10 dB였다. 학습에서 쓰는 dry mono를 동일한 가중치·공간 토큰으로 평가할 수 있게 했다. 원래 패널을 함께 보존한다. [필드별 검증](audit/resolution-20261207/gemma-fields.json)
- **SPATEX variable.** 공개 7개 셋의 첫 8개씩 56장면에서 GPU AMP 단독/원래 배치를 직접 비교했다. native inverse는 9장면의 14개 mic-pair lag가 바뀌었고 DC/Nyquist 허수부를 제거한 경우 바뀐 lag는 0개였다. 마지막 검증 대상을 subset별로 기록한다. [장면별 파형 해시 및 lag](audit/resolution-20261207/spatex-inverse)

공간 입력·resume·연산 관측 수정 커밋은 `f7a00b913`이고, encoder 개입·DiCoW 비교·Gemma 음향 비교 커밋은 `44f45b461`이다. SPATEX의 두 수정은 원본과 비교 가능한 별도 패치다. 공식 재현 판정에는 기존 등록 경로를 사용한다.


DiariZen은 과거 두 설치가 받은 mono FLAC를 실제로 디코딩해 각 모델의 20개 회의 732,977,488 샘플을 대조했다. 같은 원본 8채널 입력에 대해 2-speaker에서는 44.99281%, 4-speaker에서는 44.99250%의 샘플이 달랐다. 모든 차이가 −2에서 +2 PCM16 LSB 사이였다. 어느 모델에서도 양쪽의 PCM 전체 SHA가 같은 회의는 없었다. 영향이 큰 L_R004S02C01의 역사적 DER 차이는 각각 +2.86115%p와 −2.93444%p였다. 이 관측과 같은 PCM에서의 단계별 재실행을 분리했다. [샘플 단위 차이](audit/resolution-20261207/diarizen-pcm.json) · [별도 dither draw 대조](evidence/inputs/diarizen-aishell4-dither-repetition.json)

SPATEX의 두 소스 수정은 기존 radial renderer 수정을 보존한 별도 실행 디렉터리에 적용했다. 적용 전후 소스 해시, 원래 git revision, 배포 위치는 [실행 트리 영수증](audit/resolution-20261207/spatex-source.json)에 있다. [복원 명령](audit/resolution-20261207/spatex_source.py)
