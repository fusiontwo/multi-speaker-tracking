# 이전 원 논문 재현 범위와 미확보 자료

이 문서는 초기 원 실험표 검토의 기록이다. 현재 프로젝트 종료 기준 및 네 코퍼스의 평가 결과는 [로컬 평가 현황](../results/observations/reproduction_status_ko.md)에 있다.

현재 실험은 공개 체크포인트 평가와 실측 학습량이 확인된 비교를 우선한다. LibriCSS의 녹음별 5 epoch 적응은 첫 개발·시험 녹음의 시간을 확인해 전체 분할 실행을 등록했다. SpatialNet의 미확인 종료 epoch와 PATSE 전체 로컬 합성 코퍼스 재학습은 자동 큐에서 제외했다. [논문별 학습시간 검토 및 활성 범위](training_time_audit_ko.md)

**7개 논문의 완전 재현과 전체 A–E 실험은 아직 완료되지 않았다.**
코드 구현, 실제 구성요소 실행, 로컬 학습, 원 논문 학습·평가 재현을 구분한다.
2026-11-22의 동일 음원 평가·실제 감독 학습·공개 자료 조사는 [실측 후속 결과](measured_recovery_followup.md)에 있다. 이전 실행 증거는 `results/logs/existence_calibration_validation.json`, 전체 상태는
`results/observations/completion_audit.json`에 기록한다. 이 문서 자체는 실행 증거가 아니다.

## 모델별로 무엇을 끝내야 하는가

각 논문에서 요청한 방법의 결과 행마다 데이터 버전·분할·입력 채널, 가중치 또는 학습 설정, 추론·채점 설정을 고정한다. 원문 수치, 로컬 실측, 차이, 샘플 수와 실행 기록을 함께 남긴다. 논문의 결과표에 다른 연구에서 인용된 값은 인용 출처를 표시한다. 같은 조건에서 차이가 나면 그 차이도 결과로 보존한다. 원 자료를 확인할 수 없는 행에는 확보를 시도한 경로와 남은 의존성을 기록한다. 네 로컬 데이터셋에서 평가할 수 있는 조합은 별도로 마감한다.

| 작업순위 | 먼저 확인할 입력 또는 설정 | 원 실험에서 대조할 결과 |
|---|---|---|
| Beyond DER | 원 사전학습 상태 또는 검증 가능한 동일 레시피, downstream 학습·평가 코퍼스와 분할 | 전체 8명 이하 811녹음과 5~8명 부분집합에서 TA/EDA, gated, 두 hybrid reduction, α sweep을 대조한다. DER·JER, 정확한 인원 수·±1 정확도, bias, 조건별 누락을 산출한다. [원문 표 II–VI](papers/beyond_der.pdf) |
| MCA-DCF-DS | 원 MC·RTM·teacher, 시뮬레이션 구성과 장치별 초기 prior | NOTSOFAR 다채널 평가에서 IPD·MVDR 제거, 창 길이, 근접음원, 재군집화, 미세조정 및 KD를 같은 ASR로 비교한다. 예를 들어 저자 표 2의 Student 기준은 DER 13.83%, tcpWER 17.86%다. [원문 표 1–2](papers/mca_dcf_ds.pdf) |
| SpatialNet | 태스크별 Small/Large 최종 가중치 또는 학습·선택 조건, 원 데이터와 참조 채널 | LibriCSS 표 VII의 원 채널 및 두 모델 WER를 여섯 조건별로 비교하고, 분리·잡음제거·잔향제거 태스크 및 공식 ablation의 남은 행을 대조한다. 현재 시험 4,479발화 원 채널의 여섯 WER은 논문과 −0.45~+0.46%p 차이가 난다. 현재 CSV의 Small 실측은 1,000회 업데이트다. [원문](papers/spatialnet.pdf) · [조건별 대조표](../results/tables/spatialnet_libricss_paper_table_vii.csv) · [생성 코드](../scripts/spatialnet_libricss_paper_table.py) |
| PATSE | 원 50h/6h 음성·DOA 감독 장면 또는 최종 가중치, 원 시험 녹음과 좌표 | LibriReplay-DOA의 네 각도 × 네 중첩 구간에서 scratch와 PT+FT의 WER를 비교하고, TEIDAN 전체의 WER·DER를 원 VAD·ASR로 산출한다. [원문 표 2–3](papers/patse.pdf) |
| PhaseCoder | 공개 체크포인트 크기와 해당 논문 행을 매칭하고 RSL dev/test 및 LOCATA 포함 목록, gain·좌표·VAD·매칭 규칙을 확인 | 같은 오디오에서 방위 MAE와 Acc@10°를 구하고, 고도·거리 정답이 있는 곳에서 해당 헤드를 채점한다. 6M 모델의 RSL test 원문 기준은 11.63°와 82.31%다. [원문 표 1·부록](papers/phasecoder.pdf) |
| ArrayDPS | 라이선스 WSJ0/1로 구성한 원 혼합과 마이크별 source image, 논문·공개 코드의 설정 차이 | 공식 prior로 SMS-WSJ·Spatialized WSJ의 해당 채널 수와 400단계 반복을 실행하고 SDR·SI-SDR·PESQ·eSTOI를 집계한다. 5회 표본의 평균, 혼합음으로 선택한 ML, 정답으로 고른 Max를 각각 채점한다. [원문 표 1–2·부록](papers/arraydps.pdf) |
| RAISE | MMAR/MMAU 정확한 평가 버전, 라우터 접근, 원 프롬프트·검증 규칙과 백엔드 설정 | DIRECT, IMAGINE, EXTRACT의 경로 결정·도구 출력·최종 답을 보존하고, full-agent 및 ablation별 정확도와 경로별 비용을 대조한다. 유료 API 경로는 현재 보류 상태다. [원문 표 1–2](papers/raise.pdf) |

각 모델이 검증되는 즉시 A의 누락 목록과 E의 기존 정답 대조군을 같은 분할에서 확정한다. B의 채널 부분집합·IPD·SCM 비교에는 동기화된 실제 다채널 녹음을 사용하고 각도·거리별 평가는 기하 정답을 확인한 녹음에서 수행한다. C의 행동별 복구, D의 동일 예산 정책, E의 훼손률은 같은 발화 ID·채점 기준·비용 기록에서 계산한다. 각 결과의 적용 범위와 재사용된 시험 분할을 명시한다. 최종 보고서는 모든 결과 행을 재생성하고 Figure의 원자료·코드와 연결하며, 지원되지 않는 조합과 확보하지 못한 원 논문 결과를 각각 명시한다.

| Baseline | 아직 완료되지 않은 핵심 항목 |
|---|---|
| Beyond DER | 원 80,000시간 사전학습 또는 이에 해당하는 확인된 가중치, 원 EDA/TA 벤치마크 표 재현. 완료된 로컬 TA 3설정과 EDA 1설정은 원 사전학습을 대체하지 않는다. Frontend·padding·PIT·clipping·BatchNorm의 미공개 선택도 한계로 남는다. |
| MCA-DCF-DS | 독립 RTM과 정확한 MC 구성·가중치 및 noise-head 감독 규칙, 저자 simulation teacher와 원 5회 적응 조건, 원 학습 완료 모델의 NOTSOFAR 전체 평가. 재구현 교사로 실제 NOTSOFAR 녹음별 5회 학습을 수행했으며 초기화·원 Whisper·채널 융합 결과는 장치 단위로 기록했다. NSD→공간 처리와 채널 평균 융합의 실제 실행은 별도 구성요소 증거다. 기존 합성 데이터는 이전 경로에서 생성했으며 새 경로의 데이터로 바꾸어 부르지 않는다. |
| SpatialNet | 전체 감독 학습 및 태스크별 평가. 원본 FLAC 132,553개 전수 검증과 REVERB noise·gpuRIR·1/2/3화자 원 혼합 동일성을 확인했다. Small 1,000회 모델로 LibriCSS 4,479발화 전체 원 ASR, 8회 업데이트 Small/Large로 54개 녹음의 각 첫 발화 원 ASR, 원 NOTSOFAR 시뮬레이션의 초기 표현·SI-SDR도 측정했다. 저자 공개 완성 모델의 LibriCSS 시험 9예제와 REVERB 10예제도 재채점했다. 1,000회 가중치의 검증 9장면에서 IPD·ILD·대역별 residual 제거 실험을 수행했다. 원 전체 평가, normalization/kernel 및 미공개 RIR 조건 차이는 남는다. [실행 상태와 명령](spatialnet_full_source_training.md). |
| PATSE | 원 50시간/6시간의 정렬된 음성·DOA 감독 데이터, 전체 PT/FT 학습, 학습 완료 모델의 공식 TSE·VAD·ASR 평가. 두 방 감독 학습, LibriReplay 깨끗한 음성 285개와 분리된 65대화·260개 물리 녹음의 경험적 위상 조건 추출·ASR을 완료했다. 연결된 전체 모델의 실제 녹음 추론·gradient 검증과 해석적 소프트웨어 시험은 학습된 PATSE 성능이 아니다. 미공개 attention/차원 등 재구현 선택을 원문 확정 사항으로 취급하지 않는다. |
| PhaseCoder | 원 amplitude·물리 좌표·elevation 범위와 논문의 LOCATA 30녹음 선택·VAD·다중음원 매칭 및 RSL 채점 절차를 확정해야 한다. 공개 JAX 가중치로 LOCATA 31개, 원 배포본 체크섬을 확인한 RSL2019 시험 80개 전체, 같은 음성을 144개 실제 위치에서 재생한 별도 녹음을 처리했다. 원 시험 80개에서 두 gain 설정·공개 Colab 좌표·방해 조건별 방위·거리 점수를 기록했다. [원 시험 결과·남은 좌표 문제](phasecoder_locata.md) |
| ArrayDPS | 원 벤치마크와 검증된 clean reference 정렬, 원문·배포 코드 알고리즘 차이 해소, 전체 held-out 평가. 기존 짧은 구간 외에 LOCATA task 2 전체 15개 녹음을 처리했고 SMS-WSJ 저자 예제 5개를 재채점했다. |
| RAISE | 사용자가 보류한 유료 GPT-4o-mini 경로, 원 semantic router를 포함한 전체 경로·전체 MMAR/MMAU 평가, 원 prompt·energy·SAM 설정 확인. Stable Audio/SAM 접근은 승인되어 실제 구성요소 실행을 완료했지만, DIRECT 전체 평가와 실제 EXTRACT/4-reference IMAGINE 사례를 전체 RAISE 결과로 합치지 않는다. 전체2,000문항 실행·재개·채점 드라이버는 구현했지만 전체 추론은 실행하지 않았고 현재 사용자 지시로 유료 API 경로를 보류한다. |

## A–E에서 아직 남은 범위

NOTSOFAR의 한 마이크 연속 Kaldi 인식과 주최 측 채점은 시험 129회의 전체에서 완료했다. 이 원 단어열과 동일한 시각으로 네 diarizer를 대조하고, 25,186개 발화에 독립 화자 재매칭, 초기 화자 ID 유지, 미배정 단어의 화자 점수 제외 조건을 적용했다. 조건별 원 단어 삽입 시각과 복구·훼손 행렬을 보존했다. 이후의 모델별 음향 추출·Whisper 재인식은 별도 실행 단위다. [공식 scorer 수치](../results/metrics/notsofar_organizer_asr/test/summary.json) · [고정 화자 대조](../results/recovery_oracle/notsofar_fixed_word_identity/summary.json)

- **A:** 7개 원 학습 모델 전체의 화자·발화·중첩·ID·ASR 오류 분석. 현재 로컬 학습 모델, 선행 초기화/공간 구성요소, 원 raw-channel ASR의 범위를 각각 명시한다.
- **B:** 원 모델의 feature-removal 재학습 ablation 및 최종 가중치 검증, 원 논문 모델 전체의 feature/각도 조절 실험. LOCATA 동일 녹음에서 실측 각도와 두 시스템의 음원별 eSTOI 변화는 확보했다.
- **C:** 7개 학습 모델의 동일 발화·동일 ASR 조건 recovery matrix. 현재 활동 복구 행렬과 짧은 구간의 단어 복구 행렬은 서로 다른 분석이다.
- **D:** 실제 후보 탐지부터 검증까지 포함한 배포 가능한 end-to-end 선택적 처리, 통제된 장비 실행, 전체 FLOPs·latency 측정. LibriReplay의 260개 녹음별 예산 replay와 별도로, LibriCSS 54개 미사용 원 발화에서 실제 전처리·후보 검출·분리·ASR·선택 시간을 측정했다. 이 실시간 계측은 원 세그먼트 경계와 CPU 배치 실행 조건에 한정된다. NOTSOFAR에서는 원 세그먼트 경계 없이 연속 단일 마이크 ASR을 수행하고 동일 단어열에 화자를 배정하는 별도 실험을 등록했다. [실행과 채점 상태](../results/logs/notsofar_timed_workflow/state.json).
- **E:** 전체 코퍼스에서 허위·중복 발화, 잘못된 ID, 단어 훼손, 음향 artifact를 구분한 평가와 confidence calibration. 활동 coverage 손실이나 QA 오답만으로 생성 음향의 hallucination을 확정하지 않는다.

## 데이터 및 실행 조건

LibriCSS의 공식 dev/test는 녹음 세션이 분리되어도 원 발화 ID 430개·화자 31명이
겹친다. Test 4,479발화 중 946발화가 dev에 있는 원 발화 ID를 재사용한다.
원 분할의 결과와 post-hoc source 구분 결과를 보존하며, source-disjoint 일반화나
모든 parent group의 내용상 독립성을 주장하지 않는다. 전체 감사 자료:
`results/metrics/libricss_source_reuse.json`.

MCoRec의 로컬 test 정답, WOLF의 화자/시간 annotation·split·마이크 좌표,
주요 데이터의 검증된 DOA/위치·clean reference 정렬이 없는 조합은 임의로 채우지 않는다.
`results/figures/requested_figure_status.json`에 요청 Figure별 생성 여부와 한계를 남긴다.

사용 가능한 GPU는 RTX 5080 16GB 한 장이다. 새 ASR/SAM/Stable Audio 가중치 일부는
용량 제약으로 `/dev/shm`의 **휘발성 캐시**에 있다. 취득 스크립트와 SHA256은
보존되어 있으나 재부팅 뒤 가중치를 다시 내려받아야 한다. 사용자 원본 데이터는
삭제하거나 변경하지 않는다. 공개되지 않은 정보, API 인증, 학습 데이터 및 실제
완료된 학습·평가가 필요하다는 사실을 코드 파일이나 보고서 수로 대신하지 않는다.

사용자 지시에 따라 유료 API 라우터 및 이에 의존하는 RAISE 전체 평가는 보류한다.
이번 비API 보완은 [실행·검증 기록](non_api_followup.md)에 정리했다.

최근 실행·재검증: [RAISE 전체 실행 드라이버와 실제 IMAGINE 통합](raise_full_workflow.md). 이 보완은 위7종 및 A–E 전체의 완료를 뜻하지 않는다.

Dev-only count confidence 보정을 실행하고 Test 전이를 분석했다. 이 rank 확률은 false recovery의 정답이 아니므로 E 전체 완료로 취급하지 않는다. [수치와 한계](existence_calibration_followup.md).

2026-11-22에 기록한 커널 패닉과 메모리 제한하의 재개는 [복구 기록](host_recovery.md)에 있다. 휘발성 원음에 대한 과거 전수 해시와 현재 접근 가능 여부를 별도로 기록한다.

MCA에서는 7채널 원 시뮬레이션의 분리된 학습·검증 6장면씩에서 3초 MC와 NSD를 20 epoch, 240회 함께 최적화했다. 33개 검증 참조 음원에서 초기 가중치 대비 SI-SDR 차이는 +3.681 dB였다. 최종 가중치의 원 마이크 대비 평균 이득은 −0.009 dB였다. 두 효과의 기준이 다르다. 여전히 원 NSD 사전학습·1,000시간 및 약 700시간 혼합의 전체 학습·저자 가중치·전체 CHiME 표가 필요하다. [공동학습 및 미공개 선택](specs/mca_dcf_ds.md) · [원 이미지별 MVDR](../results/metrics/mca_joint_original_crops/source_evaluation.json)

## 11월 22일의 추가 검증

MCA의 3초와 12.8초 창을 각각 20 epoch 공동학습했다. 두 설정 모두 원 시뮬레이션의 학습 6장면과 별도 검증 6장면을 사용했다. 12.8초 입력을 동일하게 준 36개 활성 소스에서 긴 창 학습과 짧은 창 학습 간 SI-SDR 차이는 −0.00034 dB였으며, 장면 단위 95% 구간은 [−0.00078, +0.00004] dB였다. 이 제한된 학습에서 마스크 손실과 실제 파형 품질 차이는 별개였다. [실제 소스 대조](../results/metrics/mca_joint_long_context/source_evaluation.json)

공개된 추가 훈련 파이프라인의 근접 마이크 입력도 확인했다. 학습 분할 내에서 다른 화자와 겹치지 않는 완전한 발화 1,957개를 찾았고, 화자 12명의 실제 음성 1.298시간을 58,443개 방에 재배치하는 USTC 원 스케줄을 생성했다. 스케줄의 700.007시간은 동일한 소스를 다시 사용한 합성 시간이다. 파형 생성 완료량은 원 신호·조기 반사음의 검증 기록으로 따로 추적한다. 첫 51.02초 방에서 7채널 혼합음과 8명 각각의 7채널 early image를 보존했다. Niu 등의 실제 NF-Sim 매니페스트·방·잡음 설정 및 RTM 학습 가중치는 확보되지 않았다. [실제 렌더링](../results/metrics/mca_near_field/first_room.json) · [소스·오프셋 목록](../data_external/mca_near_field/schedule.json)

Beyond DER의 로컬 EDA는 원 AMI 시험 16개 회의의 두 마이크 조건을 모두 마쳤다. 원 논문 사전학습 가중치 및 저자 벤치마크의 미확인 항목은 표에 기록된 대로 남아 있다. [AMI 전수 채점](../results/metrics/beyond_der_ami_eda/all/summary.json)
