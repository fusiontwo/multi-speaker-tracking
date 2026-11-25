# 16종 베이스라인의 조건별 재현성과 연구 사용 범위

논문 전체의 대표 조건을 모두 충족한 모델은 **0/16**이다. 현재 원 배포값과 직접 비교할 수 있는 가장 강한 조건은 Community-1의 AMI SDM·IHM이다. DOVER-Lap은 저자가 배포한 세 RTTM을 입력했을 때 결합 단계까지 검증됐다. 아래 표의 연구 용도는 각 행의 데이터·입력·화자 정보·채점 조건에 한한다. [조건별 CSV](../../results/audit_16/condition_review/conditions.csv) · [행별 증거의 SHA-256](../../results/audit_16/condition_review/condition_evidence.json) · [원 논문과 배포처](papers.json)

CSV에서 한 행은 모델·데이터·세부 조건·지표의 조합이다. 같은 공개값의 독립 반복도 각각 남겼으므로 행 수는 성공한 벤치마크 수와 다르다. 구현, 공식 프로토콜, 출력 결정성, 공개 정밀도 일치, 기능 검증 및 연구 용도 열에 해당 실험 근거를 연결했다. 원음 재추론·저장 출력 재채점·고정 출력의 수학적 하한을 구분했다. 비교 가능한 행의 차이는 실측−공개값이며 비율 지표에서는 %p다. 프로토콜 미확정 행의 숫자 일치는 산술적 일치만 뜻한다. 음원·최종 가중치·전체 결과 중 빠진 조건은 빈 실측과 사유를 남긴다. 같은 지표라도 화자 수 정답, 입력 RTTM 정답 또는 정답 출력 선택이 필요한 조건을 블라인드 시스템 순위에 포함하면 안 된다. [사전 수치 기준](protocol.json) · [정확한 실행 명령](audit_commands.md) · [이전 검증 원본](../../results/audit_16/confirm_20261125/measured_conditions.csv)

각 행의 `evidence_grade`는 실행의 성격을, `research_decision`은 우리 비교에서의 역할을 명시한다. 공식 가중치 또는 공식 결합기의 실행은 `OFFICIAL_INFERENCE`, 자체 가중치나 부분집합에서 확인한 기능은 `LOCAL_VALIDATED`, 일부 단계만 증거가 있는 주장은 `PARTIAL`이다. 직접 검증해 목표 기능이 무너진 조건은 `FAILED`, 필수 가중치·원음이 없어 시도할 수 없는 최종 조건은 `BLOCKED`다. 연구 역할은 해당 행 그대로 주 비교에 쓰는 `PRIMARY_IN_SCOPE`, 표에 적힌 제한을 밝혀 비교하는 `CONDITIONAL_COMPARATOR`, 구성요소 대조용 `ABLATION_ONLY`, 진단용 `DIAGNOSTIC_ONLY`, 순위에서 제외하는 `EXCLUDE`로 표시했다. 공식 버전으로 수치가 어긋난 행에도 실제 추론 등급과 수치 불일치가 함께 남는다.

| 모델 | 공개값과의 대조 | 우리 연구에서 근거가 있는 사용 범위 |
|---|---|---|
| Community-1 | AMI SDM 19.908608% / 19.9%, IHM 17.048544% / 17.0%. SDM 16회의 출력 일치, IHM 두 회의에서 각각 끝점 한 곳이 16.875 ms 달랐다. | 두 마이크 조건의 0-collar·중첩 포함 DER 주 비교기. AliMeeting·AISHELL-4는 검증한 로컬 주석 명시. [SDM](../../results/audit_16/confirm_20261125/community_sdm_condition/verified.json) · [IHM](../../results/audit_16/confirm_20261125/community_ihm_verified.json) |
| DiariZen | v1 batch 32 DER 10.39936% / 10.4%, v2 AMI 약 13.92% / 13.9%. v1 batch 변경 시 구간 변동. MC ChAtt의 최종 채널 융합 가중치 미확보. | AMI 단채널과 각 버전의 고유 주석에 한해 비교. MC 모델은 두 번의 학습 업데이트만 확인. [배치 비교](../../results/audit_16/diarizen_batches.json) · [MC 훈련](../../results/reproduction/track_a/diarizen_mc_training.json) |
| DiCoW | AMI EMMA 16회의 tcpWER 18.5780% / 18.6%. 마스크가 변한 두 회의의 새 전사 확인. 나머지 14회의 별도 음향 반복 미확정. | 추정 DiariZen 마스크·5초 collar·명시한 디코더에서 AMI 화자별 전사 비교. [마스크와 전사](../../results/audit_16/confirm_20261125/dicow_mask_correction.json) |
| Nemotron 3 | AliMeeting Near 1.04초에서 6.5934% / 6.59%. AMI headset mix 동일 지연에서 9.5415% / 9.48%. | 마이크, 배치, 지연을 고정한 스트리밍 DER·화자 수. 근접·원거리·헤드셋 결과를 따로 인용. [Near](../../results/audit_16/confirm_20261125/nemo_ali-near_1.04.json) · [AMI](../../results/audit_16/confirm_20261125/nemo_ami-mhm_1.04.json) |
| DOVER-Lap | AMI 16회의, 공개 VB·SC·RPN 결합 DER 20.5030% / 20.5%. 원 RPN 적응·upstream oracle 조건이 남는다. | 고정 RTTM 결합기의 주 비교기. 원음에서 화자 추정을 시작하는 비교에는 상류 모델을 따로 명시. [원 결합](../../results/reproduction/track_a/dover_paper.json) |
| Spatio-spectral | LibriCSS 60회의 refined DER 7.5351% / 7.17%, 기존 cpWER 9.0554% / 6.53%. | 4마이크 diarizer, 또는 설정을 고정한 로컬 7마이크 GSS/ASR 비교. 둘의 사용 범위가 다르다. [전체 오류 분해](../../results/audit_16/condition_review/gss_full_gap.json) |
| LS-EEND | AMI IHM 릴리스 시험 함수 DER 21.93074% / 20.76%. 런타임에 따라 소폭 변화. | 지정한 버전·8 kHz·무 oracle SAD의 단채널 스트리밍 비교. [시험 함수 재실행](../../results/audit_16/confirm_20261125/ls_paper_test.json) |
| MOSS-Transcribe-Diarize | AISHELL-4 20회의 저장 전사 cpCER 13.7282% / 15.83%. 원 모델의 입력과 일부 구간 배치 검증. | 8채널 평균·중국어·고정 텍스트 정규화의 로컬 전사 비교. 전체 새 디코딩의 결정성 미확정. [채점](../../results/audit_16/moss_score.json) · [배치 비교](../../results/audit_16/confirm_20261125/moss_audio_chunks.json) |
| SPATEX | 공식 epoch 85로 재생성 배열 3조건의 SI-SNRi 13.205 / 14.404 / 13.460 dB. 공개 12.90 / 14.23 / 13.82 dB. | 고정 로컬 혼합과 알려진 목표 방향의 추출 비교. 1,500개 장면 반복과 배치 변경 검증. [장면별 증거](../../results/audit_16/confirm_20261125/spatex_all_repeats.json) |
| Dixtral | NSF-QA 저장 요약 758개, Porter ROUGE-L 40.74 / 41.4. AMI ASR 전사 cpWER 19.5783% / 19.8%. | 알려진 목표 화자 활동을 쓰는 QA 또는 저장 전사 채점 대조. 최종 QA 판정기와 전체 대표 점수 미확정. [QA 채점](../../results/audit_16/dixtral_qa_score.json) · [ASR 채점](../../results/audit_16/dixtral_asr_score.json) |
| SpatialNet | 원 BLSTM/Kaldi로 로컬 Small 전체 54회의 OV40 WER 34.93% / 8.6%. 같은 저자 원음에서도 저자·로컬 출력 차이 확인. | 학습량·경계·출력 선택기를 명시한 분리기 비교. 저자 최종 Small·Large나 논문 성능을 전제로 한 순위에는 부적합. [원음 직접 비교](../../results/audit_16/condition_review/spatialnet_publisher_wer/score.json) |
| PhaseCoder | RSL2019 80녹음 원 진폭 Acc@10 74.5254% / 82.31%. LOCATA 평가 명단 하나를 제외한 모든 경우에서도 공개 정확도에 미달. | 마이크·진폭·VAD·기권 규칙을 고정한 방향 추정 비교. [RSL 전체](../../results/audit_16/confirm_20261125/phase_rsl_80.json) · [명단 민감도](../../results/audit_16/confirm_20261125/phase_roster_bounds.json) |
| ArrayDPS | 복원 데모 5개 × 5 trials에서 SI-SDR 14.4110 dB. 공개 15.0±1.3 dB는 다른 1,332혼합. | 원 EMA·알려진 2화자·3마이크의 소규모 분리 실험. 전체 SMS-WSJ 결과 미확정. [50개 출력 재채점](../../results/audit_16/condition_review/array_trials.json) |
| PATSE | 원 최종 LibriReplay-DOA WER 14.0%, TEIDAN WER 20.50%에 대응하는 최종 가중치 없음. | 로컬 TIGER 기반 알려진 DOA 추출의 개발 실험. 목표 위치가 추정된 경우에는 별도 보고. [동일 창 원음 추론](../../results/audit_16/condition_review/patse_cached_dev.json) |
| MCA-DCF-DS | 160개 원격 장치의 최종 tcpWER 17.86% 미검증. 같은 회의의 두 장치에서 RTM 효과 부호가 반대다. | 해당 기기의 teacher·RTM·학생 구성요소 실험. 자동 장치 선택 기준이나 최종 시스템 비교에는 부적합. [plaza](../../results/audit_16/condition_review/mca_plaza.json) · [rockfall](../../results/audit_16/condition_review/mca_rockfall.json) |
| Beyond DER | 목표 5–8명 pooled exact 41.6%, DER 16.67%. 로컬 모델은 6도메인 1 epoch 뒤 104/104개 개발 회의에 4명을 출력했다. | 사전학습·count loss 오류 분석용 음성 대조군. 연구의 화자 수 추정 주 비교기로 채택하기 어렵다. [동일 개발 명단](../../results/audit_16/condition_review/beyond_matched_initial.json) |

완료된 부분집합과 대응하는 논문 전체 조건도 각각 행으로 만들었다. DiariZen v2의 AMI 밖 6개 코퍼스 원음 965개와 참조를 다시 해시했다. 정렬 순서상 최초 AliMeeting 12/20과 MSDWild 24/490의 공개 형식 RTTM을 채점한 DER는 13.342698%와 15.090049%다. LibriWASN은 두 방의 120회의에서 600개 장치의 FLAC을 끝까지 복호화해 원 PCM 해시를 확인하고 120개 VAD의 ZIP CRC도 검산했다. 현재 가용한 200 compact 30/60과 distributed 14/60회의에서 DER는 6.673972%, 4.810809%였다. LS-EEND는 DIHARD III의 공개된 49.319초 발췌에서 후방확률 해시와 5,708프레임의 오류가 다시 일치했다. [DiariZen 원음](../../results/audit_16/condition_review/diarizen_source_check.json) · [AliMeeting 채점](../../results/audit_16/condition_review/diarizen_ali12/score.json) · [MSDWild 채점](../../results/audit_16/condition_review/diarizen_msd24/score.json) · [LibriWASN 원음과 주석](../../results/audit_16/condition_review/libriwasn_source_check.json) · [compact](../../results/audit_16/condition_review/wasn_200_compact_available/score.json) · [distributed](../../results/audit_16/condition_review/wasn_200_distributed_available/score.json) · [LS-EEND 재추론](../../results/audit_16/condition_review/ls_dihard_excerpt/score.json)

## SpatialNet과 Spatio-spectral의 차이가 생기는 지점

**SpatialNet.** 저자 Small/Large 구조에는 7채널 발화에서 두 출력을 추정하는 원 구현이 있다. 논문은 train-clean-100/360 음성, REVERB 잡음, gpuRIR 합성, source-aggregated SDR 손실을 쓰고 session0 WER가 가장 좋은 epoch를 기준으로 직전까지 10개 가중치를 평균한다. 로컬 Small에는 이 절차를 완료한 체크포인트가 없다. 추론은 4초 창을 2초씩 겹친다. 겹침 구간의 파형 제곱 오차로 스트림을 대응시키고 가운데에서 잇는 방법은 원 저자가 구체화하지 않은 로컬 선택이다. 10,000 및 10,110회 업데이트의 가중치 해시는 각각 `c8171efb…`, `72bd53de…`다. LibriCSS의 발화 경계, 추정 두 출력, 개발에서 고정한 BLSTM/Kaldi LM weight 15와 WIP 0.5를 사용했다. 표 VII에 대응하는 최소 오류 스트림은 정답을 보고 고르는 평가 규칙이다. 정답 없이 선택하는 에너지 기준별 점수도 보존했다. [원 논문 표 VII](https://arxiv.org/pdf/2307.16516) · [저자 코드](https://github.com/Audio-WestlakeU/NBSS) · [전체 기존 실측과 해시](../../results/audit_16/confirm_20261125/spatialnet_table_vii/score.json)

| 통제한 입력과 선택 | 10,000회 | 10,110회 | 해석 |
|---|---:|---:|---|
| 연속 896발화, 최소 오류 / 에너지 WER | 8.5515 / 9.6403% | 8.3975 / 8.8484% | 18,184단어 전체가 무중첩 |
| 0L 전체 547발화, 최소 오류 | 942 / 11,021 | 939 / 11,021 | 여전히 8.5201%, 논문 Small 5.5% |
| 저자 공개 시험 예시 9개, 최소 오류 | 87 / 295 | 88 / 295 | 같은 원음·인식기로 저자 Small 20, Large 23, raw 113오류 |
| OV40의 9개 시험 회의별 최초 실제 중첩 3발화, 총 538단어 | 최소 오류 194, 에너지 239 | 최소 오류 184, 에너지 225 | 27발화 고정. 108개 출력 스트림을 모두 새로 추론·채점 |
| 위 9개 예시, 에너지 선택 | 95 / 295 | 88 / 295 | 저자 Small 48, Large 23오류 |

분리 파형을 저자 Small 출력으로 교체하고 인식기를 그대로 두자 예시의 최소 오류가 크게 줄었다. 같은 예시에서 로컬 파형의 저자 출력에 대한 평균 절대 상관은 0.62686→0.64711이었지만 최소 오류는 한 단어 늘었다. 상관이나 일부 무중첩 결과만으로 OV40 WER를 예측할 수 없다. 원 체크포인트가 없으므로 학습 초기화·학습량·평균화 중 하나에 전체 격차를 귀속할 수 없다. [OV40 사전 등록](../../results/audit_16/condition_review/spatial_ov40_plan.json) · [OV40 원음 재실행](../../results/audit_16/condition_review/spatial_ov40/score.json) · [896발화의 두 스트림 재채점](../../results/audit_16/condition_review/spatialnet_paired_wer.json) · [저자 공개 원음·로컬 추론·90개 스트림 ASR](../../results/audit_16/condition_review/spatialnet_publisher_wer/score.json) · [파형 대조 재실행](../../results/audit_16/condition_review/spatialnet_author_cpu.json)

**Spatio-spectral.** 추정 activity를 만드는 4개 채널(0부터 1·3·4·6)과 GSS에 사용하는 7개 채널을 구분했다. 공간 활동→화자 임베딩 결합→refinement의 로컬 DER는 16.0823→10.2363→7.5351%, 논문은 15.8→9.89→7.17%다. 분리에서는 4채널 지연만으로 7채널용 초기 마스크를 만들 수 없어 단독 발화에서 필요한 지연을 추정한 비교군이 포함된다. ESPnet 가중치, CTC 0.3, LM 0.5, beam 20 및 pause 처리·영어 전사·회의별 cpWER 조건을 기록했다. 논문 표 1·3의 6.53%와 표 2의 6.52%는 모두 LibriCSS 전체 수치다. 비교 기준은 사전 지정한 표 1이다. [원 논문 표 1](https://arxiv.org/html/2506.16228v1) · [단계별 DER](../../results/audit_16/confirm_20261125/spatial_der.json)

- 전체 기존 60회의는 9,724/107,383단어 오류다. 단어와 구간을 그대로 두고 가능한 화자 재배정을 허용해도 최소 8,579오류다. 6.53%로 반올림되는 상한 7,017개까지 최소 **1,562오류**가 남는다. OV40 10회의만 보아도 2,596/21,332오류, 재배정 하한 2,351오류다. [회의·중첩률별 검산](../../results/audit_16/condition_review/gss_full_gap.json)
- 동일한 0S 8회의·13,428단어에서 시간 초기화+구간 빔포머 703오류, 시간 초기화+switching 683, 추정 TF 초기화+switching 693이었다. 첫 두 조건은 60회의 전체의 4,414개 화자·시작·길이가 같다. TF 조건은 총 4,404개이며 세 조건이 공유하는 튜플은 3,159개다. TF 결과에는 분절 효과도 섞인다. [8회의 동일 비교](../../results/audit_16/condition_review/gss_paired_three.json) · [파형·구간 검산](../../results/audit_16/condition_review/gss_full_gap.json)
- 원 라이브러리의 프레임 과반 활동 규칙을 복원한 두 0S 회의에서 같은 GPU ASR 오류가 85→81, 79→81이었다. 합계 164→162 / 3,530단어다. 별도로 OV40 마지막 회의의 시간순 첫 네 구간에 세 입력을 다시 디코딩해 실제 단어 변경과 빈 출력을 기록했다. 같은 OV40 회의의 기존 GSS 파형 71개 전체를 CPU에서 다시 ESPnet으로 전사했다. CUDA 전사와 71/71구간이 일치했고 양쪽 모두 241/2,144오류였다. 이 회의의 차이를 디코더 장치가 설명하지 못한다. [대응 파형·전사·독립 채점](../../results/audit_16/condition_review/gss_ov40_device_comparison.json) 수정한 전체 60회의 ASR 점수는 미확정이다. [프레임 규칙 전후](../../results/audit_16/condition_review/gss_frame_paired.json) · [OV40 새 ESPnet 출력](../../results/audit_16/condition_review/gss_ov40_espnet.json)

## 공식 최종 모델을 복원하기 위한 조건

- **PATSE.** LibriReplay-DOA 456녹음의 명단과 훈련 3,000방·개발 360방의 시뮬레이션 계획을 확보했다. 로컬 재구성 학습은 TIGER 초기화와 활동 변화가 있는 4초 창을 쓴다. 원 학습 50시간의 모든 활동 상태와 원 최종 가중치·TEIDAN 평가 녹음의 동일성이 필요하다. 71방 공통 부모에서 갈라진 77방과 95방 가중치의 22개 개발창 추론에서 평균 손실 −3.9014→−5.4526, SI-SDRi 7.1815→6.4726 dB였다. 한 방의 결과이며 방 수 증가만의 효과로 해석할 수 없다. 두 파이토치 환경에서 순서를 뒤집어 다시 추론한 44개 예측 파형이 모두 같은 해시였다. [독립 추론](../../results/audit_16/condition_review/patse_cached_reverse.json) 사전 등록된 다른 6개 방의 48창을 원음으로 다시 합성해 두 가중치를 GPU에서 실행했다. 손실은 −3.160675→−3.463346이며 5/6방에서 낮아졌다. 77방 가중치의 평균은 최초 개발 기록과 정확히 일치했다. 이 6개 방의 48창에서 실행 순서를 뒤집자 96개 손실이 모두 같았다. 평균 SI-SDRi는 6.5092→6.8009 dB였고 4/6방에서 높아졌다. 별도 dev_0000의 22창에서는 반대로 낮아졌다. 개발 방 선택과 가중치 분기가 달라 추가 훈련 횟수만의 효과를 분리할 수 없으며 무기한 학습은 중단했다. [48창 신호별 직접 추론](../../results/audit_16/condition_review/patse_six_signals.json) [6개 방·두 가중치의 96개 손실](../../results/audit_16/condition_review/patse_six_dev.json) [원 논문](https://www.isca-archive.org/interspeech_2026/wang26m_interspeech.html) · [옵티마이저 검산](../../results/audit_16/confirm_20261125/patse_95_optimizer_audit.json) · [중단 기록](../../results/audit_16/condition_review/patse_training_stop.json)
- **MCA-DCF-DS.** 공식 DCF-DS 선행모델, 지역 teacher의 반복 학습, device-specific adaptation, RTM 전후 타임스탬프를 구분했다. MTG_32000의 1,431단어를 CHiME-8 정규화와 MeetEval로 각각 다시 채점해 plaza 372→361, rockfall 535→549오류를 확인했다. 별도로 원 명단 최초 6개 장치(3회의)의 5-epoch 자체 적응 전후 추정 활동을 원 주석과 NIST로 다시 채점했다. 6/6장치에서 DER가 낮아졌고 pooled DER는 42.3974→34.6581%였다. [12개 native 채점과 업데이트 기록](../../results/audit_16/condition_review/mca_six_students/score.json) 저자의 700시간 사전학습 NSD, 최종 teacher·학생 가중치와 동등한 RTM, 160개 기기에서의 최종 추론이 남는다. [출판본](https://www.isca-archive.org/interspeech_2026/niu26b_interspeech.html) · [독립 teacher 학습 비교](../../results/audit_16/confirm_20261125/mca_teacher_determinism.json)
- **Beyond DER.** 같은 AMI Mix 18회의와 VoxConverse 41회의를 다시 집계했다. 2도메인 epoch 1·2와 3도메인 두 RAMC 주석 변형에서 pooled DER는 각각 133.657 / 97.778 / 80.489 / 100.476%다. 네 가중치 모두 59/59회의에서 4명으로 추정했고 실제 5–8명인 15회의의 exact는 전부 0/15다. AISHELL-4를 더한 4도메인 로컬 1 epoch는 771회의로 97회 갱신한 뒤 78개 개발 회의에서 DER 70.3452%였다. 동일 59회의에서는 75.0970%이며 추정 수는 4명 11회·5명 48회다. 실제 5–8명인 15개는 전부 5명이라고 예측해 6/15를 맞혔다. 59회의 전체 exact는 이전 22/59에서 14/59로 떨어졌다. 이 개발 결과에 따라 중간 5도메인 재학습은 생략하고 복원 가능한 6도메인에서 학습 1,114건과 140회 갱신을 완료했다. 104개 개발 회의에 모두 4명을 출력했다. 같은 59회의 DER는 75.0970→79.1404%, 그중 혼잡 15회의 exact는 6→0, DER는 70.6467→77.9324%였다. 추가 로컬 도메인 학습은 중단했다. 별도로 단일 VoxConverse 학습은 10개 epoch 동안 정확도가 매번 6/41 이하였고, 예정된 11번째가 GPU를 받기 전에 중단했다. [6도메인 대응 점수](../../results/audit_16/condition_review/beyond_matched_six.json) · [중단 기준](../../results/audit_16/condition_review/beyond_six_stop.json) · [단일 도메인 10회](../../results/audit_16/condition_review/beyond_single_domain_stop.json) [실제 가중치와 회의별 검증](../../results/audit_16/condition_review/beyond_matched_four.json) · [확장 판단 기록](../../results/audit_16/condition_review/beyond_expansion_decision.json) 논문은 80만 혼합·약 80,000시간의 사전학습, 8개 도메인의 150-epoch fine-tuning, 검증 DER 상위 10개 평균 및 최종 hybrid α 전환을 명시한다. CallHome·DIHARD III의 전체 원자료도 미확보다. 로컬 자원 추정에서 가정한 250만 업데이트·global batch 256은 1 GPU 약 8,840시간으로 선형 환산된다. 이는 원 실행의 실측 소요 시간이 아니다. [논문](https://arxiv.org/abs/2609.27315) · [59회의 입력·체크포인트](../../results/audit_16/condition_review/beyond_matched_initial.json) · [자원 추정의 가정](../../results/reproduction/track_a/beyond_compute.json)
- **ArrayDPS.** 원 EMA·400회 sampler·3개 마이크(0, 2, 4)·알려진 2화자로 실행한 25회 분리에서 참조 50개를 새로 대조했다. 데모 평균 14.4110 dB, 장면 내 trial 표준편차 평균 1.8878 dB(ddof=0)다. SMS-WSJ 1,332개 장면의 RIR와 생성 레시피가 있어도 test_eval92에 대응하는 서로 다른 WSJ0 원 발화 333개가 필요하다. 사용 가능한 원본을 확인하지 못했다. 원시 파일을 확보한 뒤 1,332×5회 추론·채점이 필요하다. [저자 배포](https://github.com/ArrayDPS/ArrayDPS) · [WSJ0 원음 배포와 라이선스](https://catalog.ldc.upenn.edu/LDC93S6A) · [공식 RIR 확인](../../results/audit_16/web/sms_wsj_rirs.json) · [원본 로컬 조사](../../results/audit_16/confirm_20261125/array_local_wsj_source_check.json)

공개 다채널 채널선택 실험은 별도 프로토콜에서 실행했다. Full-channel·Best Fixed Subset·Dynamic Oracle의 화자별 Recovery, Damage, WER와 실제 CPU·벽시계·RTF가 포함된다. [통합 평가기의 데이터, 실측과 재실행 절차](public_array.md)

## 새 검산을 반복하는 명령

이전 16종의 원음 실행, 환경·GPU·채점기 구성과 체크포인트 SHA-256 목록은 원본을 보존했다. 아래 명령은 해당 자산이 설치된 baseline 디렉터리에서 새 폴더에 추가 실험을 재생성한다. 소스 SHA에는 각 작업 당시의 버전이 들어 있다. [16종 실행 명령](audit_commands.md) · [환경 명세](environments) · [124개 가중치·부속 파일 SHA-256](../../results/audit_16/confirm_20261125/weights_with_ls_domains.json)

```bash
NEW=$(mktemp -d)
B=results/audit_16/confirm_20261125
A=results/audit_16/condition_review
PY=.venv/bin/python
GPU=.venv-gpu/bin/python
guard=(bash scripts/run_rebuild_guarded.sh)
"$PY" -m scripts.build_condition_review "$NEW/matrix"
for domain in diarizen libriwasn; do
    "${guard[@]}" "$PY" -m scripts.verify_condition_corpora "$domain" "$NEW/${domain}_sources.json"
done
"${guard[@]}" "$PY" -m scripts.score_diarizen_registered_prefix "$B/diarizen_table_viii/AliMeeting/roster.json" "$B/diarizen_table_viii/AliMeeting/gpu/predictions" "$NEW/ali12" --count 12
"${guard[@]}" "$PY" -m scripts.score_diarizen_registered_prefix "$B/diarizen_table_viii/MSDWild/roster.json" "$B/diarizen_table_viii/MSDWild/gpu/predictions" "$NEW/msd24" --count 24
"${guard[@]}" "$PY" -m scripts.compare_spatialnet_checkpoint_wer "$NEW/two-stream.json" --batches 8
"${guard[@]}" env PYTHONPATH=.runtime/spatialnet_dependencies "$PY" -m scripts.spatialnet_publisher_wer "$NEW/publisher"
"${guard[@]}" env PYTHONPATH=.runtime/spatialnet_dependencies "$PY" -m scripts.compare_spatialnet_overlap "$A/spatial_ov40_plan.json" --output "$NEW/overlap"
"${guard[@]}" "$PY" -m scripts.review_gss_gap "$NEW/gss-gap.json"
"${guard[@]}" "$PY" -m scripts.compare_gss_asr_conditions results/manifests/sessions.jsonl "$NEW/gss-paired.json" \
  --condition original .runtime/repro16_gss_corpus results/reproduction/track_a/gss_gpu_corpus \
  --condition switching .runtime/audit16_switching results/audit_16/switching_asr \
  --condition tf_switching .runtime/audit16_switching_tf results/audit_16/switching_tf_asr
"${guard[@]}" "$PY" -m scripts.compare_patse_cached_dev "$NEW/patse.json"
"${guard[@]}" env CUDA_VISIBLE_DEVICES= "$GPU" -c 'import sys,runpy; sys.path.append(".venv/lib/python3.11/site-packages"); runpy.run_module("scripts.compare_patse_cached_dev",run_name="__main__")' "$NEW/patse-reverse.json" --reverse
"${guard[@]}" "$PY" -m scripts.verify_mca_adaptation_panel "$NEW/mca-adaptation"
"${guard[@]}" "$PY" -m scripts.compare_mca_device results/metrics/baseline_qualification/mca_spatial_repair/MTG_32000 "$B/mca_rtm/mc_plaza_0" "$NEW/plaza.json"
"${guard[@]}" "$PY" -m scripts.compare_mca_device "$B/mca_unadapted/mc_rockfall_0" "$B/mca_rtm/mc_rockfall_0" "$NEW/rockfall.json"
"${guard[@]}" "$PY" -m scripts.verify_arraydps_trials results/audit_16/web/array_demo_render.json results/audit_16/array_demo_fresh "$NEW/array.json"
"${guard[@]}" "$PY" -m scripts.compare_beyond_matched_dev "$NEW/beyond.json" \
  --checkpoint two_e1 .runtime/audit16_beyond_joint_training/alpha1 1 \
  --checkpoint two_e2 .runtime/audit16_beyond_joint_training/alpha1 2 \
  --checkpoint three_event .runtime/audit16_beyond_joint_ramc 1 \
  --checkpoint three_people .runtime/audit16_beyond_joint_ramc_people 1
```

정상 진행 중인 코퍼스 디코딩과 분리하기 위해 원래 8회의 GSS 대응 비교에 사용한 ASR 파일은 비교 JSON의 녹음별 SHA로 식별한다. 위 명령은 실행 시점에 세 조건에 공통으로 존재하는 모든 회의를 사용하므로 나중에 녹음이 추가되면 결과의 분모도 바뀐다.
