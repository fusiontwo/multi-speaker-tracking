# 원인 개입 및 독립 검증 기록

기준은 2026-12-07 08:38 KST의 35/126이다. 기존 Strict PASS 35건을 보존했다. 현재 실측 상태와 등록 당시 판정은 원장의 별도 열에 있다. 이 문서는 각 원인이 설명하는 범위, 실제 개입 결과와 남은 연구 문제를 구분한다.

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

### 등록 개발 입력에서 실행한 추가 개입

- **SPATEX fixed-4.** 등록 validation 16장면에서 동일한 장면을 ±9 dB로 바꿔 32번 비교했다. 단일 목표 Adam 3,400은 두 요청 방향 모두 맞은 경우와 작은 화자를 맞힌 경우가 각각 1/32였다. 공개 variable epoch 85는 두 지표 모두 30/32였다. 동일한 모델에 fixed-4의 여섯 separation block을 이식하면 0/32와 0/32가 됐다. 반대로 fixed-4에 공개 separation block만 이식하면 5/32와 5/32였다. 방위 임베딩만 복원하면 1/32와 1/32였다. 방향 입력만 교정해서 fixed-4 일반화를 복구할 수 없다는 직접 대조다. 각 실험의 모델 hash와 요청별 SI-SNR을 보존했다. [개입별 결과](audit/resolution-20261207/spatex-intervention)
- **PhaseCoder 1.5M.** 정상 Adam 98,656에서 당시 sampler로 2,504 update를 재생했다. 역사적 loss와 예측 histogram을 대조하고 최초 상수 배치의 발화별 offset·파형 입력 hash를 복원했다. 전환 2,502번째 가중치에서 다음 문제 batch의 127/128이 클래스 3이었고, 2,503번째 업데이트 후 해당 배치, 이웃 두 배치, 독립 dev 128개가 각각 128/128로 같은 클래스가 됐다. 직전 가중치에 두 번째 Transformer block의 단일 업데이트만 적용해도 문제 batch의 128/128이 클래스 3이 된다. 동일 업데이트를 되돌려도 다른 파라미터의 변화만으로 128/128이 유지된다. 이 최초 사건의 클래스와 장기 임의 배열 분기의 최종 +130°를 구별한다. [교차 예측 및 실제 sample offset](audit/resolution-20261207/phase-first-update.json)
- **DiCoW.** 원본 decoding에서 seek 11,484, 동일한 3-token prefix, timestamp 50,377과 50,378을 고정했다. 실제 partner를 배치에 넣었을 때도 target의 audio feature와 encoder output SHA-256이 같았다. 두 timestamp의 decoder raw logits는 단독에서 [11.25, 11.125], 실제 배치에서 [11.25, 11.1875]였다. 같은 padding을 쓴 단독 실행은 원래 단독 실행과 같았다. 두 logit의 첫 순위는 유지됐으나 최종 beam이 고른 시작 timestamp는 50,377에서 50,378로 바뀌었다. [단독 강제 prefix](audit/resolution-20261207/dicow-prefix/single/forced-window.json) · [실제 배치](audit/resolution-20261207/dicow-prefix/pair/forced-window.json) · [같은 padding의 단독](audit/resolution-20261207/dicow-prefix/padded_single/forced-window.json)
- **SPATEX variable.** CPU FP32에서는 7개 시험셋에서 각각 장면 하나의 실제 decoder complex spectrum을 같은 stride로 반복했다. 단독 및 여덟 번 복제한 입력의 역변환은 native와 DC/Nyquist 교정 모두 파형 단위로 일치했다. 다른 장면이 섞인 GPU batch의 신경망 출력과 CPU의 동일 spectrum 대조는 별도 실험이다. [CPU FFT 대조](audit/resolution-20261207/spatex-cpu-fft.json) · [GPU 진행 시점의 장면별 집계](audit/resolution-20261207/spatex-inverse-scores.json)

LS-EEND oracle SAD의 경계 오차나 SPATEX 무음 activity 교정으로 논문 조건을 승격한 건수는 0이다. 이 시점까지 물리 대조로 수정한 세 결함은 SPATEX 전파 부호·무음 활동 라벨과 PhaseCoder 중심 좌표다. Nemotron의 첫 업데이트 수치 차이와 DiCoW의 batch timestamp 차이는 별도로 기록했다.

동일 설치에서 L_R004S02C01의 역사적 A/B mono 입력만 교환한 실험을 두 모델 모두 완료했다. 원래 A와 B의 RTTM 4개가 각각 바이트 단위로 재현됐다. A/B 화자 수는 2-speaker powerset 모델에서 6/5명, 4-speaker 모델에서 5/6명이었다. 특히 4-speaker의 역사적 B 파일은 CPU에서 생성됐으나, 동일 PCM으로 이번 GPU 실행에서 같은 RTTM을 얻었다. 이 회의의 양쪽 차이는 원래 물리 입력을 고정하는 것으로 해소된다. [두 모델의 4개 교차 실행](audit/resolution-20261207/diarizen-cross)

공통 연구 CLI의 PhaseCoder는 긴 입력에서도 FFmpeg 원시 파형을 한 프레임씩 읽는다. SPATEX의 CPU attention 그룹 분할 옵션은 실제 LOCATA 녹음 6.302667초를 기존 자원 제한 안에서 23.51초, peak RSS 1,286,528 KiB로 처리했다. 원본 전체 연산과 그룹 분할을 공개 장면과 LOCATA의 독립 2초 발췌에서 각각 비교했고 두 경우 모두 출력 PCM이 샘플 단위로 같았다. 원래 6.3초 CPU 연산은 memory pressure로 중단됐다. [단기 파형 동등성](audit/resolution-20261207/spatex-attention-groups.json) · [완료한 전체 녹음](audit/resolution-20261207/locata-cli/spatex.json)

MSDWild 490개 녹음의 두 배포판 출력을 전체 UEM에 잘라 화자별 활동 구간을 합치고, 화자 이름을 바꿔도 같은 분할인지 확인했다. 231개는 이름만 달랐다. 259개는 활동 구간의 화자 분할이 실제로 달랐다. 그중 236개는 채점 성분에도 차이가 있었고, 23개는 분모·miss·false alarm·confusion이 모두 같았다. 490개 입력별 원본 산출물 해시를 보존했다. [전체 분할 대조](audit/resolution-20261207/community-partitions.json)

SPATEX의 세 분기를 동일 Adam 3,400에서 평가했다. 같은 16개 훈련 장면과 세 레벨에서 모두 방향 전환 48/48, quiet-target 32/32였다. 독립 개발의 방향 전환 및 quiet-target 결과는 공식 single objective 4/48·1/32, paired 11/48·6/32, activity-corrected paired 4/48·2/32였다. 앞선 handoff의 7/48·6/48·2/48은 이전 평가 시점의 값이다. 등록 holdout은 열지 않았다. [Adam 3,400에서 평가한 세 분기](audit/resolution-20261207/spatex-3400)

Gemma Adam 1,071의 projector 앞뒤에서 방위·고도·거리를 독립적으로 예측했다. 학습 384장면 629음원에서 고정 ridge를 적합하고 화자가 겹치지 않는 개발 128장면 228음원 전체에서 검증했다. 정답 화자 구간 안에 온전히 포함된 250 ms 창만 사용했다. encoder의 평균절대오차는 방위 7.85°, 고도 7.63°, 거리 0.976 m였다. projector 출력에서는 6.62°, 6.63°, 1.019 m였고 훈련 평균을 예측한 거리 오차는 0.993 m였다. 이 개발셋에서 방향은 projector 뒤에서도 읽을 수 있었지만 거리의 선형 예측은 평균 기준과 비슷했다. 이 검사는 화자 구간을 제공하므로 자유 생성 성능은 별도다. [전체 입력 해시와 음원별 결과](audit/resolution-20261207/gemma-spatial-fields.json)

Gemma의 로컬 SFT 데이터에서 동일 위치를 가리키는 T4 질문을 수정했다. T4 훈련 질문 3,000개 중 특정 방위·거리 질문은 332개였다. 그중 6개는 두 화자의 위치를 같은 값으로 양자화했는데 한 명의 전사만 정답으로 요구했다. 새 장면 생성기는 한 위치가 두 화자와 일치하면 해당 질문 생성을 재시도한다. 기존 훈련 manifest는 그대로 보관하고, 로딩할 때 이 6개만 원래 Appendix D의 거리 비교 질문으로 바꿨다. 원래 음원·화자·전사·샘플 순서는 보존했다. 개발 평가용 기존 T4 32개는 변경 0건이다. 별도의 개발 장면 3개에서 양쪽 화자를 각각 지정한 6개 대조도 올바른 한 화자를 선택했다. Adam 1,071까지 처리한 8,568개 훈련 항목에서 수정 질문을 본 횟수는 0이었다. 이후 checkpoint는 수정 질문 집합의 해시를 함께 보존한다. 기존 G3 및 공식 Table 3 점수 변화는 아직 검증하지 않았다. [전체 훈련 질문과 독립 대조](audit/resolution-20261207/gemma-question-binding.json)

SPATEX 공개 7개 셋의 GPU FP32 전수 대조를 완료했다. 7 × 500장면, 96,606개 유효 마이크 쌍을 단독 및 배치 8(각 셋의 끝 배치는 4)로 처리했다. 원본 역변환에서는 750장면 1,171쌍의 GCC lag가 달랐다. 같은 decoder spectrum에서 DC·Nyquist 허수부만 제거했을 때 3,500장면 모두에서 배치 간 lag 차이가 사라졌다. 교정 후에도 신경망의 배치 연산에서 생긴 작은 waveform 차이는 남았다. 예를 들어 10채널 unmatched dITD는 원본 단독 6.238889 µs, 배치 6.777778 µs, 교정 후 양쪽 6.238889 µs였다. cuFFT는 짝수 길이의 C2R 입력에서 두 주파수 성분이 실수여야 한다고 명시한다. 저자 소스의 역변환을 보존했고 수정은 별도 패치로 제공한다. [전체 셋 집계](audit/resolution-20261207/spatex-inverse-scores.json) · [교정 패치](patches/spatex-hermitian-inverse.patch) · [cuFFT 입력 규약 §2.3](https://docs.nvidia.com/cuda/cufft/index.html#fourier-transform-types)

Dixtral의 두 마이크 교차실험에서 같은 Beth의 prompt 4,508개, attention mask 4,508개와 화자 활동 72,000개 값이 각각 정확히 같았다. 원래 2행 배치의 partner를 고정하고 Beth의 12개 음향 chunk만 바꾸었다. Meetup 행에 Plaza 음향을 넣자 첫 100개 token이 Plaza 원본과 모두 같아지고 47번부터의 반복이 나타났다. 역방향 교환에서는 100개 모두 Meetup 원본과 같아지며 반복이 사라졌다. 두 대조 모두 partner의 첫 100개 token은 그대로였다. 어떤 음향 입력에서 반복이 시작되는지 확인했고, 원래 Plaza 녹음 자체에서 반복을 고친 상태는 아니다. [입력별 차이 및 네 교차 결과](audit/resolution-20261207/dixtral-exchange.json)

SPATEX Adam 3,400에서 학습실·학습발화를 그대로 쓰면 ±9 dB에서 32/32 방향 전환을 복원했다. 방·RIR·목표 방향을 그대로 두고 개발 발화로 바꾸면 3/32, 학습 발화를 유지하고 개발 방·RIR·위치를 쓰면 4/32였다. 두 요소 모두 바꾸면 1/32다. 공개 epoch 85의 같은 네 패널은 각각 32/32, 32/32, 30/32, 30/32였다. 각 마이크 입력은 원래 RIR에 직접 재합성하고 기준 마이크의 두 source별 RMS를 고정했다. [교차한 실제 파형의 추출 결과](audit/resolution-20261207/spatex-crossed-scenes)

따라서 기존 levels 분기의 부모인 Adam 3,096으로 돌아가 고정된 16개 방에 매번 새로운 훈련 음성과 해당 화자의 enrollment를 공급하는 단일 목표 대조를 추가했다. Adam·scheduler·scaler·난수 상태와 원래 ±9/0 dB·방위·microbatch 순서를 유지한다. 기존 분기와 동일한 304회가 끝나면 Adam 3,400의 독립 개발 48개 방향 요청과 32개 quiet 요청으로 비교한다. 새로운 loss나 논문 학습 진행률로 집계하지 않는다. [실행 코드](audit/resolution-20261207/spatex_speech_resample.py)

DiCoW의 동일 prefix에서 첫 decoder layer의 self-attention과 cross-attention Q/K/V projection은 추적한 첫 beam의 입력·출력 hash가 모두 같았다. cross-attention의 out_proj에 들어오는 값에서 처음 hash가 달라졌다. 실제 두 speaker를 같은 batch에 유지하면서 decoder Linear만 각 화자의 5-beam 단위로 실행하면 문제 window의 85개 token이 단독 실행과 모두 같았다. 첫 두 timestamp의 raw logits는 이 개입 뒤에도 batched 값이어서 단일 logit 교체로 이 결과를 설명할 수 없다. 공식 전체 평가에서 이 변경을 적용한 조건은 없다. [단독](audit/resolution-20261207/dicow-decoder/native/single/forced-window.json) · [원래 배치](audit/resolution-20261207/dicow-decoder/native/pair/forced-window.json) · [배치 내 Linear 분할](audit/resolution-20261207/dicow-decoder/per_speaker/pair/forced-window.json)

SPATEX에서 훈련 화자와 훈련 방을 그대로 두고 같은 화자의 다른 발화만 쓰면 방향 전환 10/32, quiet-target 12/32였다. 원래 두 발화를 정반대 RIR 위치로 바꾸면 둘 다 0/32였다. 공개 모델은 두 실험 모두 두 지표가 32/32였다. 학습한 고정 배열 모델이 발화와 위치 간의 기존 대응에 의존한다는 대조다. [발화만 변경](audit/resolution-20261207/spatex-crossed-scenes/train_room-train_speech-new_utterance.json) · [위치 교환](audit/resolution-20261207/spatex-crossed-scenes/train_room-train_speech-swapped.json)

DiariZen 동일 PCM의 18번째 회의 M_R003S05C01을 마쳤다. 두 설치의 powerset 확률에는 미세한 차이가 있었지만, 모든 1,455개 chunk의 argmax와 최종 RTTM은 일치했다. 두 환경의 회의 DER는 모두 15.052971931144048%였다. 남은 두 회의는 등록한 순서에서 이어진다. [단계별 대조](audit/diarizen-v2-followup/full-meeting/M_R003S05C01/stages.json) · [점수](audit/diarizen-v2-followup/full-meeting/per-record.tsv)

## 원장의 실측 상태와 등록 판정

공개된 가중치와 평가 입력으로 실제 계산한 SPATEX variable 8조건·PhaseCoder 6M RAW 4조건은 현재 PROTOCOL_UNVERIFIED다. SPATEX는 당시 batch·precision 명세와 사후 공차, PhaseCoder는 frame 모집단·녹음 명단·평균 방식에 제약이 있다. DiCoW 전체 4조건 중 NOTSOFAR oracle은 MISMATCH, 나머지 3조건은 PROTOCOL_UNVERIFIED다. 이전 승인 범위와 동결 판정은 그대로 조회할 수 있다. 현재 상태는 PASS 35, MISMATCH 19, PROVISIONAL 11, PROTOCOL_UNVERIFIED 23, BLOCKED_ASSET 18, BLOCKED_ACCESS 20이다. [126조건 원장](FINAL_REPRODUCTION_LEDGER.csv)

Gemma 로컬 sampler의 `min(pool, requested)`가 Appendix C보다 작은 질문 모집단을 조용히 허용했다. 같은 training scene의 실제 좌표·발화·speaker dropout과 Appendix D 템플릿에서 T2 100개와 T4 2,000개 질문을 복원했다. T2 추가분의 yes/no는 50/50이며 2,500개 장면에 서로 다른 질문 2,500개를 연결했다. 마지막 단계의 T4는 서로 다른 두 발화를 배치한 녹음 3,924개에서 5,000개 질문을 쓴다. 한 녹음에 두 번째 질문을 만드는 경우 다른 공간 단서와 다른 정답을 요구한다. 다섯 단계 모두 원문의 task별 고유 QA 수와 일치하고 현재 checkpoint의 8,568개 호출 이력이 일치한다. 새 질문의 첫 학습은 update 3,505다. 수치 검증 범위는 학습 샘플 구성까지이며, 새 질문을 학습한 이후의 자유 생성 성능은 아직 측정하지 않았다. [수정 전](audit/resolution-20261207/gemma-curriculum-prior.json) · [수정 후](audit/resolution-20261207/gemma-curriculum.json)

SPATEX 공개 저장소에 장면별 저자 dITD가 있는 3개 셋 1,500장면을 마이크 쌍의 정수 lag 오차 합으로 대조했다. 교정한 GPU FP32는 batch 1·8에서 같은 결과를 냈고, 저자와 동일한 장면은 4채널 고정 500/500, 가변 matched 441/500, 가변 unmatched 439/500이었다. 원래 batch 8에서는 각각 486·487·494개였다. 이 대조로 batch 의존성 제거와 논문 당시 실행의 복원을 구분할 수 있다. [태그·원본 CSV hash·장면별 차이](audit/resolution-20261207/spatex-author-lags.json)

Gemma의 거리 단서를 시험하기 위해 훈련·개발에서 서로 다른 화자와 장면 16개씩을 골랐다. 같은 화자의 같은 발화를 같은 방·방향에서 원래 거리와 절반 거리로 렌더했다. 개발에서 공개 6M 거리 head가 올바른 순서를 낸 경우는 현재 source별 RMS 정규화 12/16, 원래 RIR gain 유지 13/16이었다. 강제 방향 검출과 별도로 거리 클래스의 조건 없는 출력 수도 기록했다. 이 결과만으로 로컬 SFT 입력을 바꿀 근거는 부족하다. [개발 및 훈련 집계](audit/resolution-20261207/gemma-distance-gain/summary.json)

PhaseCoder 1.5M의 과거 단축 훈련은 clean 99,000회 중 검증으로 선택한 84,000회 가중치를 noisy 단계에 전달했으나 해당 시점의 AdamW moments 파일을 이미 지운 상태였다. 103,433회로 끝난 기록의 stage2 시작 메모에도 초기화가 남아 있다. 커밋 `ae917d4cd`에서 후보별 optimizer를 보존하고 선택한 파라미터와 optimizer의 해시를 검증하도록 수정했다. 실제 JAX/Optax 훈련의 작은 독립 입력에서 clean 5회 후 중단하고 2회째 checkpoint를 선택해 재개했다. noisy 0회에서 파라미터, 1·2차 moment와 Adam count가 선택 시점과 모두 일치했다. 중단·재개와 저장 실패를 포함한 테스트 5개가 통과했다. 과거 moments는 복구되지 않았고, Adam 98,656에서 시작한 별도 회전 분기의 G4는 미달이다. [원래 학습 상태 및 해시](audit/resolution-20261207/phase-optimizer-handoff.json) · [검증 출력](audit/resolution-20261207/phase-restart-test.log)

Nemotron 두 수치 연산을 함께 교정한 16 GB 호환 경로에서 설치 A의 AMI SDM 16개 회의를 완주했다. 12,385 streaming update의 DER는 13.670679%였다. 0.32초의 목표는 12.95%다. [구성성분별 점수](audit/resolution-20261207/nemo-full/A/score.json) · [회의별 posterior SHA-256](audit/resolution-20261207/nemo-full/A/posterior.json)


이 시점까지 수정하고 해당 실패의 소실을 검증한 결함은 7종이다. SPATEX의 분석식 지연 부호·무음 활동 라벨·DC/Nyquist 역변환, PhaseCoder의 중심 마이크 임베딩·선택한 Adam 상태 소실, Gemma의 중복 T4 위치 질문·단계별 샘플 수 누락이다. 각 결함의 영향 범위는 위 개별 실험과 같다. 신규 Strict PASS는 0이다.

Nemotron 양쪽 설치에서 독립적으로 저장한 누적 posterior의 공통 4,096회(회의당 98,304프레임)를 대조했다. 첫 24프레임은 같았으나 16개 회의 모두 두 번째 update부터 달라졌고, 이 구간에서 0.5 threshold를 서로 다른 쪽으로 넘은 값은 2개였다. 각 회의의 첫 불일치와 실제 A/B 값을 보존했다. [프레임별 대조 요약](audit/resolution-20261207/nemo-full/prefix-04096.json)

PhaseCoder의 새 48개 회전 배열 장면에서 Adam 98,656의 원래 물리 채널 순서는 41/48을 10° 이내로 추정했다. 동일 음성과 좌표를 함께 역순으로 저장하자 2/48이 됐다. 배열 좌표로 반시계 순서를 복원하고 네 개의 시작 마이크에 대한 확률을 평균하면 46/48이었다. 같은 개입을 임의 배열에 적용한 결과는 1/48에서 2/48이었다. 붕괴한 Adam 122,656은 두 패널의 24가지 물리 순서 모두에서 같은 클래스를 출력했다. 같은 장면에서 공개 6M의 원래 순서 강제 방향 성공은 회전 47/48, 임의 38/48이고, 무출력을 포함한 실제 성공은 각각 10/48, 9/48이었다. 배선 순서에 대한 회전 모델의 민감성을 확인했다. 이 진단용 평균을 원본 모델이나 등록 평가에 적용한 조건은 없다. [모든 물리 순서와 프레임 판정](audit/resolution-20261207/phase-physical-orders.json)

PhaseCoder Adam 98,656의 물리 채널 역순 시험에서 두 위치 신호의 기여를 분리했다. 원래 순서에서 회전 배열의 방향 성공은 기존 개발 장면과 새 seed의 개발 장면에서 각각 41/48이었다. 역순에서는 2/48·3/48, geometry 위치만 복원하면 3/48·1/48, 절대 position만 복원하면 4/48·4/48이었다. 동일한 음향 패치에 두 신호를 함께 대응시키면 41/48·41/48로 돌아왔다. 두 임의 배열 패널도 원래 48개 결정을 모두 복원했지만 정확도는 각각 1/48이었다. 이 개입은 배선 순서의 영향을 인과적으로 설명하며 임의 geometry에서의 일반화를 회복시키지는 못했다. [독립 seed를 포함한 네 패널의 logits와 클래스](audit/resolution-20261207/phase-order-components.json)

Nemotron의 0.32초 AMI SDM 16개 회의에서 두 설치 모두 12,385회 업데이트를 끝냈다. 원본 DER는 A 13.39177998081325%, B 13.088690234109915%였다. FP64 GELU와 BF16 누산 교정 후 각각 13.670678877484699%, 13.670595302255705%였다. 최적의 녹음별 화자 이름 대응 후 A/B의 활동 차이는 원본 704.19초에서 0.03초가 됐다. RTTM은 13/16개가 바이트 단위로 같아졌고, 최종 posterior 해시는 0/16개가 같았다. 남은 세 곳은 모두 두 번째 업데이트의 speaker 0이다. EN2002d의 0.29초에는 0.5078125/0.498046875로 나뉘었다. IS1009d 0.28초는 B가 정확히 0.5여서 직전 무음을 유지했고, ES2004a 0.42초는 A가 정확히 0.5여서 직전 발화를 유지했다. NeMo 원본 binarization으로 각 회의 첫 2초의 모든 RTTM 활동을 복원했다. 진단용으로 B에서 그 세 값만 A값으로 바꾸면 A와 같은 활동이 나온다. 저자의 12.95%와 24 GB 이상의 원본 batch는 여전히 미재현이다. [전체 DER와 단계별 해시](audit/resolution-20261207/nemo-full-comparison.json) · [회의별 변경 시간](audit/resolution-20261207/nemo-full-rttm.json) · [실제 threshold 입력](audit/resolution-20261207/nemo-threshold.json)

DiCoW는 decoder cross-attention만 화자별로 실행하면 Plaza의 대상 창 첫 timestamp가 batched 값인 50378에 머물렀다. cross-attention과 Linear 모두 화자별 5-beam으로 계산하면 singleton의 첫 두 raw logits 11.25/11.125 및 85개 token 전체가 재현됐다. 전체 녹음과 다른 조건의 근거로 사용할 때는 별도 결과가 필요하다. [cross-attention 단독](audit/resolution-20261207/dicow-decoder/cross_attention/pair/forced-window.json) · [두 연산을 함께 적용](audit/resolution-20261207/dicow-decoder/cross_and_linear/pair/forced-window.json)

Dixtral의 Plaza/Beth와 동일 회의 Meetup/Beth 사이에서 12개 음향 chunk를 하나씩 양방향 교환했다. 두 배치의 다른 행, STNO mask 및 prompt는 고정했다. Plaza의 chunk 0·1·2·3·4 중 하나만 바꾸면 100개 생성 token 안에서 기존 11-token 반복이 세 번 연속 나타나는 현상이 모두 사라졌다. 원래 출력에서 최초로 달라진 token index는 각각 0·3·21·43·45였다. 뒤의 일곱 chunk 중 하나만 바꾸면 100개 token이 전부 원래 Plaza와 같았고 index 47에서 같은 반복이 시작됐다. 역방향으로는 Plaza의 단일 chunk만으로 Meetup에 같은 반복을 만들 수 없었다. 100개 토큰 범위에서 관찰한 인과 효과이며, 원음의 공식 전사 점수는 그대로다. [28개 원본·교차 결과](audit/resolution-20261207/dixtral-chunks.json)

SPATEX 원본 파일에 역변환 패치를 직접 적용한 모델을 CUDA에서 로드했다. 4채널 고정·10채널 unmatched에서 각각 8장면의 원본 모델과 독립적인 패치 로드 경로를 검증했고, 복원된 파형 16개의 SHA-256이 전수 평가의 projected 파형과 일치했다. 실행 당시 cuFFT 버전은 11303이었다. [패치·라이브러리·파형 해시](audit/resolution-20261207/spatex-inverse-patch-cuda.json)

DiCoW의 두 연산 교정을 Plaza 전체 녹음의 모든 창에서 적용했다. 260번 timestamp와 전체 segment 수(55개), 모든 segment의 시각 및 회의별 오류 성분(303/1,360단어, I/D/S=57/130/116)이 singleton과 같아졌다. 594개 token 중 572번 하나가 다르며 52번 segment에서 ‘looking’이 ‘doing’으로 바뀌었다. 원래 batch의 302개 오류와도 구분된다. 원본 논문의 batch 명세를 확보하기 전까지 이 수정 경로는 별도 진단이다. [녹음 전체 token·segment 대조](audit/resolution-20261207/dicow-full/comparison.json)

Nemotron 2번째 update에 두 설치의 같은 실제 입력을 넣었다. 첫 posterior는 같았다. 최초 기록의 streaming state는 추적기의 직렬화 오류로 비어 있었다. 크기 [16, 7, 2048]인 동일 BF16 활성화에서 첫 FFN의 마지막 Linear가 서로 다른 결과를 돌려줬고, 이후까지 총 463/477개 모듈 반환값이 달랐다. 이 shape에서는 BF16 reduced-precision reduction 비활성화만으로 두 커널을 일치시킬 수 없었다. [입력부터 posterior까지 독립 대조](audit/resolution-20261207/nemo-second/comparison.json)

Gemma T1-first Adam 1,021의 자유 생성 4쌍을 화자별로 다시 채점했다. 8명 모두 원래 답과 180° 교환 답을 각자 맞는 쪽에 더 가깝게 생성했다. 8명 중 예상한 180°만큼 정확히 이동한 화자는 6명, 절대 방위를 양쪽에서 정확히 생성한 화자는 4명이었다. 두 출력이 움직이는 현상, 실제 각도, 방위·고도·거리 여섯 필드의 일치를 각각 센다. 동일 채점기는 1,071의 전체 개발 32쌍에도 적용한다. [화자별 응답](audit/resolution-20261207/gemma-bearing-scores.json)

Nemotron의 두 번째 AMI streaming update에서 실제 BF16 피연산자와 bias를 FP64로 곱한 뒤 출력 dtype으로 되돌렸다. 첫 FFN Linear만 교체하면 양쪽 설치의 해당 출력은 같아지지만 차이는 다음 encoder layer의 Linear(호출 29)로 이동했다. 두 설치에서 다른 posterior 원소는 1,740개에서 1,867개가 됐다. 같은 update의 모든 Linear에 적용하면 16개 회의 모두 posterior가 비트 단위로 같았고, 477개 모듈 중 최종 출력이 다른 곳은 speaker head의 subpixel Conv1d 한 곳이었다. 이 대조에서 첫 update의 posterior도 원래 저장값과 일치했다. 원래 state 객체는 dataclass의 필드가 없는 형태여서 이후 추적기는 NeMo의 10개 실제 속성을 직접 기록한다. 이 연산 변경으로 논문의 24개 CUDA 조건을 채점한 건수는 0이다. [두 제어의 직접 비교](audit/resolution-20261207/nemo-second/projection-comparison.json)

SPATEX의 새 발화 single-target 분기는 Adam 3,224에서 독립 개발 방향 전환 3/48, quiet-target 0/32였다. 기존 훈련 장면에 매번 다른 발화·enrollment를 공급한 128회까지의 성능이다. 같은 304회 예산의 마지막 비교를 위해 해당 시점의 optimizer·RNG와 모델을 보관했다. [개발 48조건](audit/resolution-20261207/spatex-speech-resampling/dev-128.json) · [재개 hash](audit/resolution-20261207/spatex-speech-resampling/handoff-after-dev128.json)

DiariZen의 19번째 동일 PCM 회의 M_R003S01C01도 두 설치의 최종 RTTM이 바이트 단위로 일치했다. DER는 양쪽 10.696880646868783%다. [단계별 대조 및 PCM 해시](audit/diarizen-v2-followup/full-meeting/M_R003S01C01/stages.json)

PhaseCoder 1.5M의 지역 학습 데이터 생성기에서 8번째 결함을 수정했다. 4채널 개발 draw 183의 실제 마이크 파형은 전 채널 완전 무음이지만 세 head의 정답은 [27, 10, 11]이었다. 생성기가 speech dropout 추첨 결과만 보고 원래 발화의 인과적 입력 구간 전체가 0인 경우를 놓쳤다. 새 학습 계획은 이 경우에만 [37, 17, 12]를 배정한다. 같은 seed에서 수정 전후의 RIR·좌표·speech와 모든 정상 정답은 같았다. 다른 훈련 화자 254의 실제 무음·유성 발췌를 6채널 RIR에 넣은 64개 요청에서도 모순된 29개만 바로잡았다. 임의로 재추첨하지 않은 일반 표본에서는 개발 3,072개 중 1개, 훈련 3,072개 중 0개였다. 기존 계획과 등록 평가를 다시 채점할 때 원래 라벨을 유지한다. 이 빈도로 512개 전부의 단일 방위 붕괴를 설명할 근거는 없다. [생성기 수정](recipes/phasecoder_1p5m_retrain_20261202.py) · [전체 표본](audit/resolution-20261207/phase-silent-inputs.json) · [두 화자의 수정·복원 실험](audit/resolution-20261207/phase-silent-repair.json)

Gemma T1-first Adam 1,071의 기존 개발 32장면에서 dry mono·prompt를 고정하고 자유 생성했다. 원래 공간 입력, 160 ms 순서 교환, projector 출력 영점화에서 방위 64필드의 정확 일치는 각각 37·18·2개였다. 원래 네 쌍을 제외한 개발 28장면에서는 56개 중 각각 32·17·2개였다. 원래 입력의 고도는 22/64, 거리는 12/64, 여섯 필드 전부 일치는 1/32였다. 유일한 완전 정답은 두 화자 항목이 모두 none인 무음 녹음이어서 유성 장면은 0/31이었다. 물리적 180° 회전에서 활성 화자 61명 중 56명이 양쪽의 자기 방향을 반대 방향보다 가깝게 생성했고, 32명이 정확히 180° 이동했으며, 24명이 양쪽의 절대 방위를 모두 맞혔다. 두 명은 한쪽 이상의 수치 필드가 빠졌다. T1–T4의 기존 dry 대조에서는 자유 생성이 각각 4/4·0/4·3/4·1/4였다. T2 네 쌍은 정답이 바뀌어도 각 쌍의 생성 답변이 같았다. [공간 입력 제거·시간 순서 교환](audit/final-20261206/gemma/t1-controls-1071/summary.json) · [물리적 반대 방위](audit/final-20261206/gemma/t1-controls-1071/bearings-summary.json) · [task별 생성](audit/final-20261206/gemma/tasks-dry-1071)

커밋 `e510b19bc`의 무음 supervision 변경을 적용한 뒤 실제 JAX 훈련 중단·재개 테스트 5개가 통과했다. 유성 fixture에 대해 최종 파라미터와 optimizer SHA-256은 수정 전 검증과 동일했다. [학습 상태 회귀 검사](audit/resolution-20261207/phase-silent-resume-regression.log)

NeMo의 두 번째 update로 들어오는 실제 cache·FIFO 등 열 가지 필드를 수정한 추적기로 재실행했고, 두 설치 모두 같은 값을 받았다. 모든 Linear를 고정밀로 계산한 상태로 첫 cache 갱신까지 자연 전파하면, 최초 FIFO posterior 차이는 update 9, 최초 출력 posterior 차이는 37이었다. 89번째에서 실제 speaker cache가 처음 채워졌고 90번째까지 89/90회 출력이 일치했다. 37번째의 오차가 누적 출력에 남는다. [실제 캐시 10필드](audit/resolution-20261207/nemo-second/comparison.json) · [90회 시간순 대조](audit/resolution-20261207/nemo-linear-cache/comparison.json)

SPATEX에서 부모 Adam 3,096과 304회 공통 예산을 끝까지 맞췄다. Adam 3,400에서 원래 고정 발화 분기의 개발 방향 전환·quiet-target은 4/48·1/32, 매번 새 훈련 발화와 enrollment를 쓰는 분기는 5/48·0/32였다. 두 분기 모두 맞힌 방향 요청은 1개였다. 새 분기는 기존 실패 중 4개를 복구하고 기존 성공 중 3개를 잃었다. 훈련 발화를 다양화한 개입만으로 독립 장면의 음량 우위 문제가 해소되지 않았다. 기존 G3는 7/16이고 개방 전 독립 holdout은 사용하지 않았다. [양쪽 체크포인트와 장면별 전환](audit/resolution-20261207/spatex-speech-resampling/paired-development.json) · [최종 개발 출력](audit/resolution-20261207/spatex-speech-resampling/dev-304.json)

DiCoW는 세 번째 개입으로 decoder Linear·cross-attention에 이어 self-attention까지 같은 화자의 5개 beam 단위로 계산했다. 두 녹음 모두 직전 개입과 모든 token(Plaza 594개, Meetup 370개)과 최종 hypothesis SHA-256이 같았다. 따라서 self-attention의 추가 분할은 남은 572번 단어를 복구하지 못했다. [두 녹음 출력 비교](audit/resolution-20261207/dicow-full/self-attention-comparison.json) · [단독 실행과의 전체 대조](audit/resolution-20261207/dicow-full/all_decoder_attention_and_linear-comparison.json)

같은 AMI SDM 16회의 첫 90회 업데이트에서 BF16 Linear 통제에 speaker head의 subpixel Conv1d까지 추가로 통제했다. Conv1d만 원래 연산으로 되돌리면 FIFO 예측은 9회, 출력 posterior는 37회에서 갈라졌다. Conv1d를 고정밀로 계산해 원래 dtype으로 되돌리면 두 설치에서 매 업데이트의 입력·출력과 10개 상태 필드가 모두 같았다. 최초 speaker cache 갱신은 89회였다. 90회 누적 posterior의 바이트도 같았다. 이 실험의 두 설치는 같은 물리 GPU를 사용했다. 12,385회 전체에 대한 이 변경의 DER는 아직 측정하지 않았다. [Linear 통제](audit/resolution-20261207/nemo-linear-cache/comparison.json) · [동일 입력에서 Conv1d 추가 통제](audit/resolution-20261207/nemo-conv-cache/comparison.json)

PhaseCoder 무음 감독 수정 후, 마이크별 실제 RIR의 첫·마지막 비영 탭으로 250 ms 출력에 도달할 수 있는 dry 입력 구간을 다시 구했다. 기존 학습 입력 3,072개와 독립 개발 입력 3,072개 중 active로 남은 2,934개와 2,911개에 모두 해당 구간의 비영 음성이 있었다. 이 두 표본에서 RIR의 유한 길이로 추가 설명되는 무음 라벨은 0개였다. [마이크 개수별 실제 RIR 대조](audit/resolution-20261207/phase-rir-support.json)

DiCoW Plaza의 마지막 잔차를 341.16초의 실제 decoder 창에서 재현했다. Transformers의 `_retrieve_max_frames_and_seek`가 장문 배치에서는 attention mask의 합을 사용하고 같은 녹음의 단독 실행에서는 패딩된 전체 폭을 사용했다. 목표 화자의 유효 35,869프레임과 STNO mask는 양쪽에서 같았지만 마지막 창의 음향 특징과 encoder 출력은 달랐다. 동일한 beam prefix에서 “looking”과 “doing”의 raw logits는 단독 [9.625, 9.1875], 실제 배치 [9.125, 9.0]이었다. 단독 장문에도 제공된 유효 길이를 적용하자, 앞서 decoder Linear·cross-attention의 계산 단위를 고정한 조건에서 전체 594토큰과 55개 구간이 모두 같아졌다. 교정을 해제하면 token 572가 다시 달라진다. 독립 AMI dev 두 녹음의 실제 음성으로 만든 마지막 창에서는 패딩으로 달라졌던 238,464개·307,968개 특징 값이 각각 0개가 됐다. 공통 CLI에는 이 동작을 명시적으로 선택하는 `--respect-frame-mask`를 추가했다. 원본 배치의 최초 timestamp 차이와 논문 batch 구성의 provenance는 별도 문제다. [같은 prefix의 실측](audit/resolution-20261207/dicow-residual/comparison.json) · [Plaza 전체 출력 대조](audit/resolution-20261207/dicow-mask/comparison.json) · [독립 개발 음성](audit/resolution-20261207/dicow-mask-dev.json)

두 설치에서 decoder 연산을 원본으로 되돌리고 유효 길이 수정만 적용해 NOTSOFAR-1 추정 화자의 마지막 단독 행을 각각 재생성했다. 두 출력의 594토큰이 같았다. 각 설치에서 추정 화자의 777개 행 중 원래 388개 2행 배치는 같은 경로를 사용한다. Oracle 758개 행은 전부 2행 배치다. 보존한 다른 예측과 reference 해시를 검증한 뒤, 두 설치 × 두 조건의 매 회의에서 시간 제약 화자 대응·오류 수를 재계산했다. 160회의 추정 결과는 양쪽 62,578/235,740 단어, oracle은 양쪽 37,482/235,740 단어였다. Oracle의 16.0% 대비 오차는 0.100279969457877…%p로 유지된다. 운영체제·CUDA가 다른 물리 호스트를 사용한 실험은 없다. [설치별 640개 회의 점수](audit/resolution-20261207/dicow-mask-corpus.json)

| 검증한 코드 결함 | 수정 커밋 |
|---|---|
| SPATEX 분석식 지연 부호와 무음 activity 라벨, PhaseCoder 중심 마이크 임베딩 | `f7a00b913` |
| SPATEX 역변환 DC·Nyquist 허수부 | `256148401` |
| PhaseCoder 선택한 optimizer 이력, 완전 무음 감독 | `ae917d4cd`, `e510b19bc` |
| Gemma T4 중복 위치, SFT sampler 모집단 | `c86c1e791`, `ff0ca1e64` |
| DiCoW 장문 단독 입력의 실제 유효 길이 | `064cc9134` |

AMI 개발 녹음 IB4001의 7.81–39.06초 구간을 공통 DiCoW CLI와 실제 oracle RTTM으로 실행했다. 유효 프레임 길이를 적용한 31.25초 입력에서 FIE038의 마지막 timestamp는 31.24초였다. CPU 소요 시간은 39.36초, 최대 RSS는 4,422,612 KiB였다. [공통 CLI 실행 증빙](audit/resolution-20261207/dicow-mask-recording.json)

LS-EEND의 원래 장치 비교가 종료되지 않은 이유는 이전 부팅에서 사라진 선행 서비스 두 개가 마지막 대기 상태를 남겼기 때문이다. 저널의 invocation·부팅 ID와 현재 inactive 상태를 확인한 뒤 원래 checkpoint, 배열, reference 및 worker 해시를 모두 검증해 한 번의 등록 CUDA 실행을 마쳤다. AMI 개발 IB4001·IB4002의 3번째 encoder block에서 다섯 sublayer 모두 CPU와 CUDA의 활동 분류 혼동행렬이 같았다. 각 회의의 첫 1,000프레임 × 다섯 화자에서 decoder 판정 변화는 0/5,000씩이었고 최대 logit 차이는 각각 3.19e−6, 6.79e−6이었다. 이 구간의 연산 장치 차이는 관측된 화자 오류를 설명하지 않는다. 전체 길이 34회의 오류 건수에서 얻은 DER는 raw eval 20.9925935766%, dev 21.4512344476%, oracle eval 17.3064100010%, dev 17.8366945354%다. [CPU·CUDA 차이와 판정](audit/lseend-background-followup/block3-attribution/device-pair/result.json) · [분자와 분모](audit/resolution-20261207/lseend-oracle.json)

공개 variable-array GPU AMP에서도 7개 세트 × 500장면의 실제 저자 dITD 채점기와 독립 lag 계산을 모두 끝냈다. 96,606개 마이크 쌍 중 단독·배치 추론 간 lag 변경은 원본 1,169쌍(745장면), DC/Nyquist 교정 후 22쌍(22장면)이었다. 같은 절차의 FP32에서는 1,171쌍에서 0쌍으로 줄었다. 저자별 scene CSV가 공개된 3개 세트 1,500장면의 원본 배치 AMP lag 오차 합은 1,467장면에서 저자와 일치했고 교정 배치는 1,381장면에서 일치했다. 따라서 교정으로 배치 재현성이 좋아져도 논문 수치와 일치한다고 판정할 수 없다. [전체 7세트](audit/resolution-20261207/spatex-inverse-scores.json) · [저자 CSV가 있는 3세트](audit/resolution-20261207/spatex-author-amp.json)

AMP의 교정 후 lag가 달랐던 22장면에서 원래 단독·배치 파형의 SHA-256을 모두 재현했다. 한 장면씩 decoder의 복소 스펙트럼만 맞교환하고 역변환의 배치 크기를 유지한 결과 22/22쌍의 lag가 스펙트럼을 따라 바뀌었다. 역으로 스펙트럼을 고정하고 역변환 배치 크기만 바꾸면 이 22쌍의 lag는 모두 유지됐다. 이 결과는 남은 차이를 역변환 전까지 국한한다. 특정 encoder 연산이 전부를 발생시켰다는 근거는 아직 없다. [22장면 교차 개입](audit/resolution-20261207/spatex-amp-cross)
