# Multi-speaker baselines on four local corpora

[6종 독립 구현 최종 감사](docs/final_audit/report.md)에는 모델별 판정, 공식 구현과의 수치 대조, 전체 LibriCSS 재실행, 수정 커밋 및 비교 가능한 조건이 있다.

[Fig. 1 · 여섯 베이스라인 핵심 지표](results/paper_observations/figures_main/01_six_baselines.pdf) · [메인 피규어 7장 PDF](results/paper_observations/observation_report/main_figures.pdf) · [비교표·보조 그림을 포함한 전체본](results/paper_observations/observation_report/figure_collection.pdf)

2026-11-23 재분석은 [6종 재현 평가 PDF](results/baseline_reanalysis/evaluation_report.pdf), [Research Observation Report와 Q1–Q7 PDF](results/baseline_reanalysis/research_observation_report.pdf), [원자료·재현 절차](results/baseline_reanalysis/reproduction.md)에 있다. SCOPE의 No-Go 기록은 보존 커밋 `9d803d44c`와 [별도 보고서](results/observations/scope_feasibility.md)에서 확인할 수 있다.

현행 비교 대상은 **Beyond DER, MCA-DCF-DS, SpatialNet, PATSE, PhaseCoder, ArrayDPS** 여섯 방법이다. LibriCSS, MCoRec, NOTSOFAR, WOLF에서 각 모델의 입력 조건과 정답이 맞는 경우를 평가한다. RAISE는 연구자의 결정으로 비교 대상에서 제외했다.

논문 비교에 사용할 태스크와 가중치, SpatialNet의 정답 없는 스트림 선택, MCA의 추가 독립 시험 기준은 [6종 최종 비교 기준](docs/paper_baseline_qualification.md)에 정리했다. [최종 평가 보고서](results/observations/paper_qualification_evaluation_report.pdf)와 [Observation 검증 보고서](results/observations/paper_qualification_research_observation_report.pdf)는 아래의 이전 판본과 별도로 보관한다.

- [현행 모델 목록과 실행 진입점](configs/active_baselines.json) · [학습·종단 추론·로컬 평가 지침](docs/active_baselines_ko.md)
- [모델별 평가표](results/tables/active_baseline_readiness.csv) · [6×4 데이터셋 조건표](results/tables/active_baseline_datasets.csv)
- [Evaluation Report](results/observations/active_evaluation_report.pdf) · [Research Observation Report](results/observations/active_research_observation_report.pdf)
- [MCA 동결 체크포인트와 독립 평가 규칙](results/metrics/baseline_qualification/mca_final/frozen.json) · [MCA 세 회의의 오류 비교](results/tables/mca_estimated_rttm_final.csv)
- [SpatialNet 첫 epoch와 원음·이전 가중치 비교](results/metrics/baseline_qualification/spatialnet/first_epoch/summary.json) · [최종 산출물 무결성](results/logs/active_qualification_delivery.json)
- [SpatialNet 학습 상태](results/metrics/spatialnet_full_source_recovery/status.json) · [실행 순서](configs/serial_experiments.json)
- [기존 A–E 발화 레코드와 평가 규칙](docs/local_evaluation.md) · [Figure와 원자료](results/observations/local_figure_index.json)

## 이전 연구 및 실행 기록

아래는 RAISE를 포함한 종전 7종 범위의 기록이다. 당시 체크포인트와 평가 결과는 [평가 보고서](results/observations/local_evaluation_report.pdf), [Observation 보고서](results/observations/local_research_observation_report.pdf), [당시의 검증표](docs/local_method_readiness_ko.md)에 보관했다.

- [2026-11-22 실측 결과와 미완료 항목](docs/measured_recovery_followup.md) · [7개 원 논문 재현에서 남은 조건](docs/remaining_reproduction_requirements.md) · [현재 장기 실행 상태](results/logs/serial_experiments/state.json)
- [Evaluation Report PDF](results/observations/evaluation_report.pdf)
- [Research Observation Report PDF](results/observations/research_observation_report.pdf)
- [웹·저자 저장소·Checkpoint 검색 근거](docs/asset_search.md)
- [실행 명령어](docs/commands.md), [데이터 조사](docs/datasets.md), [평가 규칙](docs/evaluation_protocol.md)
- [추가 Observation 4개: 질문·정량 근거·설계 가설·대안 설명](results/observations/transfer_nsd_observations.json)
- [자체 소스 Git 스냅샷](results/logs/own_source_snapshot.json), [전체 재현성 기록](results/logs/reproducibility.json), [최종 산출물 검증](results/logs/final_delivery_verification.json)
- [추가 수치 구현·원문과의 차이·Octave 검증](docs/reproduction_extensions.md)
- [SpatialNet 전체 원 코퍼스 취득·실제 학습 연결·현재 미완료 범위](docs/spatialnet_full_source_training.md)
- [SpatialNet/PATSE 감독 학습 코드 보완·실제 검증·남은 항목](docs/supervised_implementation_followup.md)
- [원 LibriCSS ASR·SpatialNet 검증 연결·NSD 공간 정제 후속 작업](docs/original_asr_followup.md)
- [RAISE 전체 실행 드라이버·실제 IMAGINE 통합·남은 인증 조건](docs/raise_full_workflow.md)
- [아직 완료되지 않은 원 재현 요구사항과 A–E 범위](docs/remaining_reproduction_requirements.md)
- [Baseline × Dataset 상태](results/tables/baseline_dataset_availability.csv), [A–E 상태](results/observations/experiment_status.json), [요청 Figure별 상태](results/figures/requested_figure_status.json)

| Baseline | 실제 확인된 범위 | 미완료 항목 |
|---|---|---|
| Beyond DER | 전체 크기 EEND-TA/EDA·loss·trainer; 로컬 128 Train/61 Dev에서 기본 손실·Hybrid α=1·α=2 각 단계 150 epoch 학습, 각 설정 NOTSOFAR 129/LibriCSS 54 전체 테스트 및 공식 채점기 549건 대조 완료 | 원 논문 80kh 사전학습·원 실험 ablation 부재; α=2는 α=1에서 시작하여 총 학습량이 더 큼; 비공개 세부 설정 |
| MCA-DCF-DS | 공개 SC checkpoint의 NSD 531개 텐서, 실제 Kaldi/i-vector 및 전체 LibriCSS 60녹음 NSD·후보 prior 평가, 저자 WPE/cACGMM·MATLAB VAD; 실제 추정 초기 군집화로 LibriCSS60녹음 및 전체60녹음 공간 정제·정답 화자 수 통제·고정 ID 훼손·녹음 단위 비용 분석; NSD→공간 Eq9–13 전체60녹음 및 실제7채널 융합 연결 검증 | 별도 RTM NSD 및 정확한 MC 설정/가중치, NOTSOFAR 초기 clustering, 독립 RTM/MC·teacher 및 원 adaptation/KD 학습 |
| SpatialNet | 공식 전체 Small/Large 감독 학습·원 ASR callback; 전체132,553발화 inventory·원 REVERB noise·gpuRIR·혼합 계산 동일성 검증; 전체 원 FLAC 취득→Small 학습 감독 프로세스 실행 | 원 FLAC 취득 진행 중; 전체 Small/Large 학습·평가 미완료; 미공개 task 설정 차이 |
| PATSE | 원 TIGER+MCFF+전체쌍 공간 attention+FiLM+타깃 디코더; 실제 녹음 forward/backward·전체 연결; Eq12–14 감독 학습·엄격한 입력 manifest·저장 모델 추론 코드 및 별도 해석적 소프트웨어 시험 | 원50h/6h 감독 학습 데이터·전체 학습·VAD/ASR 평가; 미공개 세부 설정은 명시적 재구현 선택 |
| PhaseCoder | 공식 JAX 가중치95개 복원; NOTSOFAR dev36/test129회의 식별 진단; 실제 좌표·정답이 있는 LOCATA31녹음771프레임·4개 원 설정 ablation·별도4조건 전이 추론3,084프레임 | 원 학습의 진폭·각도 label 정의 불확실성, elevation 범위, 논문30녹음 선택 규칙/RSL 평가; 원 논문 수치 재현 미완료 |
| ArrayDPS | 공식 prior·FCP·IVA·400-step 실제10구간 추론, 원 배포 설정·논문 파라미터·C.2 해석 조건 비교 및 별도 정규화 통제 실험; 배포 설정 5회씩 총50회 샘플링·혼합음 기반 선택 | 원 benchmark와 전체 연속 입력 평가, 원문 내 알고리즘 모순의 완전한 해소 |
| RAISE | 원본 Qwen2-Audio DIRECT의 MMAR1,000·MMAU 공개1,000문항; 승인된 원 Stable Audio의50-step/CFG7/5초 생성; 원 SAM-large EXTRACT 및 실제4개 생성 음향을 쓰는 IMAGINE 구성요소 실행; 전체2,000문항 실행 드라이버 | 사용자 지시로 유료 API 경로 보류; 원 prompt 확인 및 전체 RAISE benchmark |

공개 자원을 재검색하여 DCF-DS 가중치, NSD-MS2S, 저자 cACGMM refinement/JSALT 합성 코드, TIGER 가중치, LibriReplay-DOA test metadata, NOTSOFAR simulation 및 공식 마이크 좌표 함수를 추가 확보했습니다. 좌표 함수에는 미확정 TODO가 남아 있으므로 PhaseCoder 실험은 **공식 nominal geometry를 사용하는 별도 진단**입니다. 다른 데이터셋에 좌표/DOA를 임의 대입하지 않습니다.

현재 데이터·실험 결과는 다음과 같습니다.

- **추가 구현·실행:** MCA25,026개 합성 음성의 native Kaldi 특징86,455,081프레임을 전수 검증했고,203,704개 학습 윈도를 준비했습니다. 혼합물별 enrollment의 Dev400개 실패를 보존하고, 실제 source-session iVector를 쓰는 별도 프로파일과 구분했습니다. [전체 검증·한계](docs/mca_native_adaptation_features.md).
- **로컬 학습·평가 3설정 완료:** Beyond DER의 각 150 epoch 단계, Dev 상위 10개 평균, 각 설정 NOTSOFAR 129/LibriCSS 54 테스트와 독립 NIST/dscore 대조를 완료했습니다. 기본/α=1/α=2의 DER는 NOTSOFAR 95.35/72.23/70.42%, LibriCSS 91.34/80.06/81.67%입니다. 두 Hybrid의 분석용 활동 복구 union과 최상 고정 설정 간 차이는 각각 259/85발화이며 ASR·음원 복구가 아닙니다. [전체 수치·조건·한계](results/metrics/beyond_der_local/analysis_triple/summary.json), [실제 완료 상태](results/logs/beyond_der_local_workflow.json). 원 논문 사전학습 재현과 별도로 관리합니다.

<!-- completed_transfer_nsd_extension -->
- **NSD·수식10–13 전수 구성요소 평가 추가 완료:** LibriCSS60녹음·35,959신경망 윈도와 독립 NIST60채점을 완료했습니다. 테스트 DER는18.63%→26.23%, 초기 누락301발화 중0개 활동 복구·기존8개 훼손입니다.3채널 설정+NSD의301×4행렬 union은150, 최상 고정150입니다. **검증되지 않은 독립 RTM/MCA 가중치의 대체 재현으로 주장하지 않습니다.** [실험·실패 조건·제약](docs/nsd_full_cohort.md).

- **PhaseCoder 미실행 전이·채널 실험 추가:** 전체 LOCATA31녹음에 공통 gain·signed 각도 해석을 고정한4조건,3,084프레임 추론을 완료했습니다. 테스트8채널362/459정답,4채널347/459;4채널은58개를 보완하면서73개를 놓쳤습니다. 기존 실패한 원본 결과를 유지하며, 원 논문 입력 계약이 확인된 재현이나 미관찰 holdout으로 주장하지 않습니다. [결과·한계·실행 명령](docs/phasecoder_transfer.md).

- **전체 공간 처리 추가 완료:** LibriCSS60녹음·780윈도 실행과 독립 채점을 마쳤습니다. 테스트 DER18.63%→11.39%, 초기 누락 301발화 중 150개 복구, 이전 발화 7개 훼손입니다. 정답 입력 없이 실행했고 복구·훼손은 초기 ID를 고정했습니다. 9개 슬롯이 필요한11녹음은 원8슬롯과 분리 보고합니다. [전체 근거](docs/sc_initializer.md#full-cohort-spatial-refinement-and-controlled-count-follow-up).
- **정답 화자 수 통제 완료:** 60녹음의 원 NME에 화자 수8만 제공했습니다. 테스트 완전 누락9→3이지만, 초기9사례 중50%이상 회복은3사례이고 9→8축소에서2사례가 새로 완전 누락됐습니다. DER 차이의95%CI는0을 포함합니다. GT count를 쓰는 분석용 실험입니다.
- **추가 비용·훼손 분석:** 54테스트 녹음에서 실제 처리 비용을 사용한11개 예산,44정책 조건·550random 조건을 평가했습니다. 단일 공간 처리 행동의 녹음 선택 분석이며, 미측정 후보 탐지나 다중 모델 정책을 완료했다고 주장하지 않습니다. [실험 결과](results/metrics/estimated_spatial_budget/summary.json).

- **2·4·7채널 전수 비교:** 추가120녹음·1,560윈도와 채점 검증을 완료했습니다. 초기 누락301발화의3개 채널 설정 성공 행렬에서 union복구150, 최상 고정 설정150, Oracle gap0입니다. 같은 방법의 채널 ablation이며7개 모델 비교가 아닙니다. [채널·연산 분석](results/metrics/estimated_spatial_channels/summary.json).

- **누락 원인 추적:** 초기 군집화가 완전히 놓친 테스트 화자–녹음 9사례 모두 일부 단독 발화가 VAD와 최종 활동 출력에 남았습니다. 단독 발화 241.81초 중 191.09초(79.03%)입니다. 단순한 VAD 미검출만으로 이 화자 누락을 설명할 수 없으며, 임베딩·군집화·ID 매칭 중 원인 식별은 추가 통제 실험이 필요합니다. [480개 화자 사례 감사](results/metrics/sc_miss_mechanisms/summary.json).

- **MMAU 공개 test-mini 전체 평가 완료:** 같은 원본 Qwen DIRECT 설정으로 1,000문항 모두 평가했습니다. 사전 고정한 형식 규칙의 정확도 471/1,000=47.10%, 원저자 채점기 점수는 63.60%입니다. 별도 정답 비공개 9,000문항 및 전체 RAISE 결과와 구분합니다. [실행·채점 근거](results/metrics/mmau_direct_full/summary.json).

- **추가 5회 샘플링 완료:** ArrayDPS 10구간에서 총 50회 400-step 추론(40회 추가)을 평가했습니다. 혼합음만으로 선택한 결과의 cpWER는 81.14%, 새로 맞힌/훼손한 timed phrase는 0/5개입니다. 기존 1회·5회 평균·혼합음 선택·분석용 lexical oracle을 구분했습니다. [실행·분석 근거](results/metrics/arraydps_five_trials/summary.json).
- **MMAR DIRECT 전체 평가 완료:** 공식 1,000문항 모두 실제 추론하고 원저자 scorer로 채점했습니다. 사전 고정한 형식 규칙의 정확도 395/1,000=39.50%이며, 원저자 채점기 점수는 49.70%입니다. 엄격한 점수의 95% 원본 영상 단위 CI [36.26,42.63]입니다. 17개 긴 입력의 명시적 30초 제한, 재구성 프롬프트, 잘못된 답변을 모두 기록했습니다. 전체 RAISE가 아닌 DIRECT 구성요소 평가입니다. [질문별 기록·요약](results/metrics/mmar_direct_full/summary.json).

- **LOCATA 추가 검증:** 공식 배포본424개 파일의 CRC/SHA256을 확인하고, 31녹음771프레임을 원 PhaseCoder로 추론했습니다. 사전 고정한 공개 데모 기반 각도 해석에서는 정확도가0%였습니다. 개발셋 사후 진단에서 공통 진폭 이득과 signed-angle 해석으로66/81프레임이 맞았지만, 이를 원 논문 성능으로 대체하지 않았습니다. 원본·4개 채널/MPE ablation·사후 진단을 모두 보존했습니다. [좌표·수식 대응·디코딩 불확실성](docs/phasecoder_locata.md).

- **추가 완료:** 인용된 ESPnet 초기 군집화를 원래 Kaldi model0012로 실행했습니다. 정답 입력 없이 LibriCSS dev6/test54 전부 평가했으며, 테스트 DER18.63% (95%parent-bootstrap CI17.40–20.10), 실제 화자432사례 중9누락, 발화4,479개 중301누락입니다.60개 결과는 NIST와 독립 검산했습니다. [구현·수식/알고리즘 대응·차이·실행 근거](docs/sc_initializer.md).
- 추정 SC 초기값을 사용하는 원저자 공간 정제를 두 개발 녹음에 실행했습니다. OV40에서14개 누락 발화 중8개가50%activity recall을 넘었지만, false-alarm 화자 시간은2.60초→43.56초로 늘었습니다. 이 결과는 초기 화자 매핑을 고정한 구성요소 분석이며, ASR 복구나 완전한 MCA 성능이 아닙니다.

- 원본을 수정하지 않는4개 Dataset Adapter,90,922개 GT 발화 조건 기록. 수행하지 않은 모델 오류/복구 항목은 null입니다.
- 803개 개발셋 발화의 공간 특징·채널 subset 진단. 학습된 Baseline ablation과 구분합니다.
- 추가 PhaseCoder 진단:6개 NOTSOFAR dev meeting,539개 발화,3,886개 실제250ms snippet. 동일 입력에서 PhaseCoder52.69%,IPD56.96%; 위치 정확도가 아닌 GT enrollment 기반 식별 결과입니다.
- 고정 설정을 전체 NOTSOFAR 회의로 확장했습니다. 테스트 12,778발화에서 PhaseCoder 52.52%, IPD 53.21%, 차이 −0.689%p의 95% 회의 단위 신뢰구간은 [−1.518,+0.180]입니다. 초기 6개 개발 회의의 격차를 일반화할 수 없습니다. 등록 화자가 있는 9,555발화의 별도 분석도 보존했습니다.
- [MCA Eq.10–13 연결 검증](docs/mca_adaptation_prior.md): 추정 초기값 기반 NSD1195윈도와 실제 공간 마스크를 연결했습니다. OV40 적응학습 후보의 단일 화자 순도는68.00%→68.44%, 사용한 NSD 구성요소의 overlap recall은2.21%였습니다. 독립 RTM 가중치가 확인되지 않은 구성요소 진단이며,474개 발화 기록·3934개 후보 구간 감사 기록을 저장했습니다.
- 실제 Kaldi 원저자 extractor로 i-vector를 생성하고, 공개 SC 체크포인트의 NSD 구성요소를 실제 377.6초 MCoRec dev 세션에 실행했습니다. 알려진 화자 ID/activity를 제공한 검증이며 MCA 성능이나 화자 수 추정 결과가 아닙니다. NSD logits→sigmoid 누락을 수정하고, 독립 NSD 10 ms와 DCF 분리 16 ms 프레임을 구분했습니다.
- 원저자 MATLAB VAD와 Python 이식을 Octave에서 독립 비교했습니다. 1/2/3-window activity는 bitwise 일치하고 RTTM도 같습니다. 실제 603.794375초 LibriCSS 세션의 13개 WPE/cACGMM window와 55개 발화 기록도 보존했습니다. GT 화자 활동을 입력한 구성요소 검증이며, MCA Eq.10의 평균 posterior 방식과 다른 predecessor VAD입니다.
- 동일한 LibriCSS10개 중첩 구간에 ArrayDPS와 Oracle cACGMM–MVDR2/4/7채널을 실행했습니다.100개 발화×행동 기록과 실제 구간별 비용이 있습니다. MVDR에는 추가 GT activity가 제공되므로 공정한 학습 모델 순위로 해석하지 않습니다.
- ArrayDPS 세 조건의 cpWER는 배포 코드108.33%, 논문 파라미터125.00%, C.2 해석72.37%입니다. C.2는 raw74.56%보다 낮지만 ORC-WER는71.49%로 raw26.32%보다 높고, 새로 만족한 완전한 timed phrase는0개입니다. 배포 코드의 clipping 유무 등 동시 변경을 문서화하고, 정규화 식만 바꾸는 별도 통제 실험도 저장했습니다. 모든 조건은 같은 모델이며 별개 Baseline으로 세지 않습니다.
- 정규화만 바꾼 통제 실험에서는 cpWER가125.00%→134.21%로 높아졌습니다(2개 개선·7개 악화·1개 동일, 새 완전 발화 복구0개). 따라서 C.2의 개선을 정규화 하나로 설명할 수 없습니다. 총4조건×10구간의400-step 실제 실행을 보존했습니다. 개발 결과를 본 뒤 세운 가설이며 미사용 테스트 검증으로 취급하지 않습니다.
- 원문 전체와 시간 경계가 맞는 ASR phrase 기준으로, raw가 틀린15개 중 최상 고정4채널과 전체 행동 union이 각각10개를 복구했습니다. **무제한 Oracle gap은0**입니다.30초 추가 처리 예산에서 고정 prefix/고정 방법 Oracle 구간 선택/동적 Oracle은4/9/10개를 복구했습니다. 후보 탐지 비용이 없어 end-to-end scheduler 결과는 아닙니다.
- 확장된 분석은140개 발화×조건 기록,60개 구간별 행동,50개 고정 random seed를 사용합니다. 별도 정규화 통제 실험의40개 기록과 구분합니다. 추가 연산 비용에 실제 ASR을 포함하며, random percentile은 모집단 신뢰구간이 아닙니다.
- 실제 측정에 기반한 연구 Figure를 PDF/SVG 및 600 DPI PNG로 보존하고, 영문 Caption·원본 CSV·생성 코드를 함께 제공합니다. 로컬 학습·실패 조건·화자 수 confidence 및 SAM 추출 사례를 포함합니다.

LibriCSS clean stem의 화자 매핑은60세션에서 확인했지만,초기192개 개발 구간 및 추가1,103개 독립 calibration/validation 구간의 시간축 분석에서도 완전한 녹음 정렬은0/6건 통과했습니다. source-image target convention도 확정되지 않아 SI-SDR은 보고하지 않습니다. 기본 diarization scorer는 NIST/dscore와32개 fixture 비교를 통과했습니다. 전체 unit test와 실제 실행 증거는 `results/logs`에 있습니다.

## 실행

```bash
.venv/bin/python -m pytest -q tests
.venv-gpu/bin/python -m baselines.beyond_der.run smoke --device cuda --output results/logs/beyond_der_architecture_smoke.json
.venv-gpu/bin/python -m baselines.mca_dcf_ds.run smoke --output results/logs/mca_dcf_ds_architecture_smoke_v2.json
.venv-gpu/bin/python -m tests.integration_mca_author
.venv-gpu/bin/python -m baselines.patse.run
.venv-phasecoder/bin/python -m experiments.phasecoder_probe
.venv/bin/python -m experiments.phasecoder_analysis
.venv/bin/python -m experiments.recovery_pilot_analysis
.venv/bin/python -m experiments.arraydps_recipe_analysis
.venv/bin/python -m experiments.arraydps_guidance_analysis
.venv/bin/python scripts/reports.py
.venv/bin/python scripts/render_report_previews.py
.venv/bin/python scripts/validate_artifacts.py
```

환경 `.venv`, `.venv-gpu`, `.venv-phasecoder`, native Kaldi용 `.kaldi`, MATLAB 수치 비교용 `.octave`와 vendor별 commit, 모델 hash, seed 및 설정을 기록했습니다. dependency snapshot은 clean-machine 설치 검증을 마친 lockfile과 다릅니다. 원 논문의 대규모 학습을 소규모 업데이트로 대체하지 않았습니다. Full A 및7종 학습 모델에 대한 C–E는 여전히 남아 있으며, 현재 Observation의 적용 범위는 각 절에 명시한 구성요소 평가·개발 파일럿·고정된 별도 테스트 진단에 한정됩니다. 테스트 결과를 확인한 이후 이 집합을 새 정책 튜닝의 미사용 테스트셋으로 취급할 수 없습니다.


## Actual Eq.14 synthesis and KD-core extension
All60 LibriCSS recordings now have actual seven-channel synthesis and independent full waveform replay: 25,026 mixtures / 240.292h. The full original NSD architecture also completes one real-input KD optimizer contract; reusable five-epoch training code is present. **Original MCA teacher training and full five-epoch adaptation are still incomplete.** [Exact equations, configuration, commands, quality measurements and limits](docs/mca_adaptation_synthesis.md). The global requirement audit is `results/observations/completion_audit.json`; no incomplete target baseline is marked complete.

## 원 ASR 및 공간 처리 후속 실행 결과

- 원 LibriCSS BLSTM/Kaldi AM/LM으로 Dev544·Test4,479발화 추론·채점을 완료했습니다. Test raw-channel/oracle-boundary WER는 **26.45%**입니다. 5,023발화 모두 저자 token scorer와 일치하며, 접두어 ID 충돌 및 dev decoder 선택 누적 오류를 명시적으로 수정했습니다. 원 SpatialNet ASR 검증 callback도 실제 checkpoint–waveform–ASR 연결 시험을 완료했습니다.
- qualified NSD→원 공간 Eq9–13 경로는 전체60녹음을 실행하고 NIST와 대조했습니다. Test DER는 **35.49%**, 초기 누락301개 중 활동 복구51개·기존 coverage 훼손383개였습니다. 5행동 union은150개로 기존 최상 고정 행동과 같고, 무제한 Oracle gap은0입니다. 원 RTM/MC 학습이 완료된 MCA 결과가 아닙니다.
- 704개의 정책·예산·seed 조합을 실제 측정 비용으로 replay했습니다. 동적 행동 Oracle과 최상 고정 행동 Oracle의 최대 차이는8발화, full-budget 차이는0입니다. 일정 시간대의 동시 실행·후보 탐지 범위 등 비용 한계를 보존합니다.
- 공식 LibriCSS dev/test에는 원 발화 ID430개·화자31명이 겹칩니다. Test946발화가 dev 원 발화를 재사용합니다. 세션별 bootstrap을 source-disjoint 일반화 근거로 해석하지 않습니다. [데이터 감사](results/metrics/libricss_source_reuse.json).

이 ASR 후속 단계에서는 단위 테스트122개가 통과했습니다. RAISE 실행 보완 당시137개, 비API 구현 보완까지 포함한 당시 단위 테스트는150개가 통과했습니다. [검증 증거](results/logs/original_asr_followup_validation.json), [후속 Observation](results/observations/original_asr_spatial_observations.json), [남은 전체 요구사항](docs/remaining_reproduction_requirements.md). 원 논문7종과 A–E 전체의 완전 재현은 여전히 미완료입니다.

## RAISE execution follow-up

전체 실행 드라이버, 단계별 재개·실패 분리, 정답 없는2,000문항 계획 및 별도 채점을 추가했습니다. 공개된 선택지를 보존하는 구조화 출력 파서로 실제 IMAGINE1사례를 끝까지 실행했습니다(생성4개, Qwen음향입력5개, 최종답은오답). 이는 이전에 노출된 소프트웨어 검증 사례이며 새 Benchmark 성능이나 Observation이 아닙니다. 실제 재개에서22개 파일이 byte-identical임을 확인했습니다. 전체 라우팅은 API 인증 부재로 실행되지 않았습니다. [실행·환경·한계](docs/raise_full_workflow.md), [검증](results/logs/raise_workflow_validation.json).

API 비용으로 해당 RAISE 경로는 사용자 지시에 따라 보류합니다. 실제 mask 목적함수·공식 MVDR 검증, reference 정렬 재검증, 무손실 캐시 보관의 결과와 명령은 [비API 후속 작업](docs/non_api_followup.md)에 있습니다. 전체 재현 완료를 의미하지 않습니다.

## 개발 데이터 기반 신뢰도 보정 후속 검증

Dev61녹음×3모델 실제 추론 후 Dev에서만 temperature를 적합했습니다. NOTSOFAR129/LibriCSS54의 저장된 Test 확률로 전이를 검증했고, 기본 모델의 Brier 악화 및 Hybrid의 Brier/ECE 불일치를 그대로 보존했습니다. 전체 테스트154개 통과; 화자 수 판정 변화0건. 이는 rank confidence 분석이며 원 사전학습·복구 검증 전체 완료가 아닙니다. [실행·수치·한계](docs/existence_calibration_followup.md).
