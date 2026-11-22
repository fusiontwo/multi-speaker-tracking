# 동일 녹음에서의 음원 복구와 화자 ID 검증

공식 코퍼스에서 실제로 실행한 비교, 저자 공개 출력의 재채점, 독립적으로 학습한 모델의 결과를 각각 기록한다. 원 논문 전체 재현 상태는 [요구사항 감사](../results/observations/completion_audit.json)에서 확인할 수 있다.

## LibriCSS의 301개 누락 발화

공식 test 분할 54개 녹음에서 초기 화자 활동 재현율이 5% 미만인 301개 발화를 고정했다. 후속 방법이 같은 화자의 발화 시간 중 50% 이상을 덮으면 활동 복구로 채점했다. 평가는 원래 4,479개 발화 모두에 대해 저장했다. 같은 녹음 안에서 정답 화자와 일대일 최대중첩 매칭을 적용했다.

| 화자 연결 규칙 | 가장 많이 복구한 고정 방법 | 5개 방법의 합집합 | 추가 복구 발화 |
|---|---:|---:|---:|
| TA 모델별로 정답과 다시 매칭 | 150 | 159 | 9 |
| TA 예측을 초기 예측 ID에 연결한 뒤 같은 정답 매핑으로 평가 | 150 | 150 | 0 |

첫 조건의 차이는 301개 중 2.99%p이며, 9개 상위 세션을 단위로 한 bootstrap 95% 구간은 0.66–6.12%p다. 두 번째 연결은 녹음 전체의 예측 활동만 사용하므로 미래 음성을 본다. 한 번도 만들어지지 않은 화자 ID는 이 방식으로 추가할 수 없다. 3,906개 초기 양호 발화 중 SC 공간 처리 후 7개가 50% 기준 아래로 떨어졌다. 초기 누락 중 23개의 원음 ASR은 정답 경계에서 모든 단어를 올바르게 인식했다. 이 ASR 채점은 후속 방법별 재인식 결과와 다른 실험이다.

[5개 방법의 복구 행렬](../results/recovery_oracle/libricss_joint_activity_matrix.csv) · [예측 ID 연결 후 전체 발화 행렬](../results/recovery_oracle/libricss_estimated_alignment.csv) · [원 ASR과 활동 오류의 교차표](../results/tables/libricss_joint_error_attribution.csv)

## 실측 배열에서의 복구와 훼손

LOCATA task 2의 benchmark2 다화자 녹음 전체에서 원본 12채널 중 0–3번을 순서대로 사용했다. ArrayDPS는 실제 화자 수를 제공한 뒤 원 모델로 녹음당 한 번, 400 step을 실행했다. 제한 학습 PATSE는 같은 녹음과 실측 방향을 사용했다. 원음, 두 추출 결과, 재생 전 화자별 음성을 같은 평가에 연결했다. 두 활동 라벨의 대응 경계로 전파·재생 지연을 보정하고 8 kHz에서 녹음 전체 eSTOI를 측정했다. 개발 2개/5개 음원과 평가 13개/39개 음원을 분리했다.

| 평가 39개 음원 | 평균 eSTOI | 원음 대비 변화 | 녹음 단위 95% 구간 |
|---|---:|---:|---:|
| 원음 채널 0 | 0.1828 | — | — |
| ArrayDPS | 0.1013 | −0.0815 | −0.1023 ~ −0.0649 |
| PATSE, 두 방으로 학습·검증 | 0.1791 | −0.0037 | −0.0073 ~ −0.0005 |
| 정답을 보고 음원마다 원음 유지까지 선택 | 0.1872 | +0.0044 | +0.0025 ~ +0.0060 |

17개 타깃은 PATSE에서만 개선됐고 1개는 ArrayDPS에서만 개선됐다. 나머지 21개에는 원음을 유지하는 편이 가장 좋았다. PATSE의 평균 변화는 지연 보정에 민감하다. ±5 ms 수치는 원자료와 PDF에 함께 보존했다. 4화자 녹음은 ArrayDPS 원 평가의 화자 수 범위를 넘는다. 이 비교로 각도 자체의 인과 효과, 단어 복구 또는 원 논문 설정의 모델 우열을 단정할 수 없다.

저자 SMS-WSJ 공개 예제 5건에서는 공식 점수 함수와 별도 구현을 대조했다. 원음은 −0.04 dB, 저자가 ML로 고른 출력은 16.31 dB 평균 SI-SDR이었다. 공개 플레이어의 모노 혼합음으로 원 3채널 추론을 다시 실행할 수 없어 저자 출력 재채점으로 기록했다. [LOCATA](https://zenodo.org/records/3630471) · [ArrayDPS 공개 예제](https://arraydps.github.io/ArrayDPSDemo/) · [음원별 실측 표](../results/tables/locata_paired_extractors.csv)

## PATSE 감독 학습과 ASR

원 TIGER-Large에 MCFF, DOA encoder, conditioner와 타깃 복원기를 연결했다. 원본 LibriSpeech, 공식 DNS 잡음, gpuRIR로 60초 × 3,000/360개 가상 방을 정의했다. 검증 화자 25명과 학습 화자 226명이 겹치지 않으며 LibriReplay test의 이름이 공개된 40명도 제외했다. 각도·위치는 시뮬레이션에만 설정했다. 잡음·원 음성·방 크기·배열 순서·방향·발화 배치·SNR·시드를 저장했다. 원문이 지정하지 않은 가정은 설정 파일에 명시했다.

먼저 각 split의 첫 방을 렌더링하고, 28개 학습 창에서 감독 업데이트를 수행한 뒤 22개 검증 창에서 Eqs. 12–14 평균 손실 4.37923을 측정했다. 이 체크포인트로 위 LOCATA 녹음 전체를 처리했다. 별도로 전체 3,360개 방을 순회하는 학습을 시작했다. 전체 학습 완료 여부는 해당 실행의 completion.json으로만 판단한다.

공식 LibriReplay test의 서로 다른 재생 전 음성 285개에 동일한 Silero VAD와 Whisper Large-v3를 적용했다. 4개 각도 설정에 반복 사용한 원음은 한 번만 채점했다. 총 30,329단어에 대치 822개, 삽입 82개, 삭제 374개로 WER 4.21%였다. 114개 세션 bootstrap 95% 구간은 3.85–4.60%다. 원 활동 라벨에 대한 시간 기준 recall 96.76%, precision 99.59%였다. 저자가 공개한 TEIDAN 발췌의 추출 음성 세 개에도 같은 경로를 실행해 구간·단어를 저장했다. 공개 예제에는 대응 대본이 없어 WER은 비워뒀다.

[원 논문](https://arxiv.org/abs/2606.29497) · [공개 평가 코퍼스](https://huggingface.co/datasets/real-recordings/LibriReplay-DOA) · [DNS](https://github.com/microsoft/DNS-Challenge) · [재구현 설정](../configs/patse_simulation.json) · [학습 손실](../results/metrics/patse_paired_room_supervision/training.jsonl) · [전체 학습 진행 기록](../results/metrics/patse_full_dialogue_pass/state.json) · [ASR 교차 검증](../results/metrics/patse_original_asr/activity_and_WER.json)

## AMI, WOLF 및 원문 단어 검증

AMI 시험 회의 16개에 로컬 학습 EEND-TA 3종을 각각 원거리 마이크와 헤드셋 믹스로 실행했다. 96개 결과 모두 누락·오경보·혼동 시간과 분모를 NIST md-eval에서 독립 계산했다. 기본 모델의 원거리 DER은 209.40%였고 이 중 오경보가 187.39%p였다. 같은 입력에서 16회 중 11회는 첫 정지 기준 화자 수가 정확했다. 헤드셋 믹스의 기본 모델 DER은 167.99%였다. 입력별 정답 턴은 7,493개다. 네 개의 회의 시리즈만 있어 구간 추정의 폭이 넓고 원 사전학습이 빠져 있다. [AMI 결과](../results/metrics/beyond_der_ami/summary.json) · [조건별 그림](../results/figures/beyond_der_ami_microphones.pdf)

WOLF 원저자는 수집 신호의 동기화를 명시하고 중앙 배열을 별도로 설명한다. 동기화 근거가 없다고 기록했던 초기 판정을 수정했다. 14개 게임의 중앙 8채널, 총 112개의 원 PCM 파일은 48 kHz이며 게임 안에서 프레임 수가 일치한다. 어댑터의 각 열과 원본 파일의 정수 샘플을 대조했다. 1분마다 1초씩 총 532개 창과 14,896개 채널 쌍·창에서 위상 집중도, 채널 간 레벨 차이, GCC-PHAT 및 공간 공분산을 측정했다. 해당 녹음과 연결된 화자별 시간 정답·마이크 좌표·공식 분할을 확인할 수 없어 WOLF의 화자별 복구율은 산출하지 않았다. [WOLF 원저자](https://publications.idiap.ch/publications/show/1914) · [8채널 측정 원자료](../results/tables/wolf_array_phase_features.csv) · [갱신한 데이터 목록](../results/manifests_20261122/summary.json)

LOCATA에서는 VCTK 원 출판물의 문장 파일 44,583개를 대조하고, 서로 다른 원 음성 후보 834개와의 파형 비교 840건을 실행했다. 위치·길이·파형 유사성 기준을 모두 만족한 완전한 문장은 두 개, 12단어였다. 재생 전 음성의 ASR 오류는 0개였고 실제 배열 원음·ArrayDPS·감독 학습 PATSE 파일럿은 각각 12개였다. 두 사례에서 음향 품질 변화가 단어 복구로 이어졌다고 할 근거는 없다. [VCTK 원 출처](https://doi.org/10.7488/ds/2645) · [문장·조건별 오류](../results/tables/locata_verified_word_errors.csv)

## 원 논문 코퍼스에서 진행 중인 검증

LibriReplay에서는 깨끗한 재생 음성의 시간차를 독립적인 보정 대화 세 개에서 측정했다. 보정 화자 9명을 전부 제외한 65개 대화, 260개 실제 혼합 녹음, 616개 타깃의 시간차 조건부 추출과 Whisper Large-v3 평가를 등록했다. 12개 위치·타깃 조합의 지연이 장비 지름과 허용 오차 범위에 들어왔다. 이 조건은 원 Eq. 7의 물리 좌표를 개별 녹음에서 직접 알 수 없는 상황에서 수행하는 별도 실험이다. 최종 WER 및 cpWER는 전체 추론 영수증과 원 대본 채점 후에만 유효하다. [동결한 분할과 조건](../configs/patse_replay_transfer.json) · [실측 시간차](../results/metrics/patse_replay_transfer/calibration.json)

VoxConverse v0.3은 원 시험 오디오 232개와 같은 버전 RTTM을 사용한다. MagicData-RAMC는 저자 시험 명단 43개와 OpenSLR의 원본을 사용한다. 두 평가 모두 기존 TA 체크포인트를 고정했다. EEND-EDA는 동일한 로컬 128개 학습 및 61개 검증 녹음에서 별도 학습한다. 아래 실행의 출력을 완료 영수증과 구분한다. [VoxConverse 원본](https://github.com/joonson/voxconverse) · [MagicData-RAMC 원본](https://www.openslr.org/123/) · [EDA 평가 설정](../configs/beyond_der_eda_evaluation.json)

## RSL2019의 실제 6채널 시험 녹음

제조사 EAGLE 설계에서 마이크 부품 중심 좌표를 읽고, RSL 저자의 촬영 사진에서 보드 방향과 마이크 번호를 연결했다. 공개 일반 녹음 16개로 24가지 순서를 비교한 후 별도 20개로 검증했다. 채널 1·2·3·4의 순서가 모두에서 1위였고 검증 자료의 시간차 절대오차 중앙값은 48 kHz에서 0.38샘플이었다. 2위는 3.39샘플이었다. 압축 파일 내부에서 시험용으로 명시된 `RSL2019/test_data`를 발견했다. 이 녹음은 6채널이며 제조사가 확인한 0번 처리 출력, 1–4번 실제 마이크, 5번 재생 신호라는 구조를 따른다. 일반 파일의 4채널 처리와 구분했다.

공식 JAX 가중치로 처음 두 시험 파일의 전체 778개 250 ms 창을 처리했다. WebRTC VAD가 활성으로 판정한 323개 창에서 원 입력의 방위 Acc@10은 82.04%, 단일 공통 이득 적용 시 82.97%였다. 유효한 방위만 집계한 MAE는 각각 4.57°, 9.35°였고, 응답을 유보한 프레임은 44개, 15개였다. 이 두 파일의 결과를 전체 집단으로 일반화할 수 없다. 전체 아카이브의 파일 수·MD5·논문 시험 목록과의 대응은 별도 확인 사항이다. [RSL 저자 사진](https://bidishasharma.github.io/RSL2019/) · [제조사 펌웨어 설명](https://wiki.seeedstudio.com/ReSpeaker_Mic_Array_v2.0/) · [채널 검증](../results/metrics/respeaker_geometry/summary.json) · [시험 파일 채점](../results/metrics/phasecoder_rsl_test/first_two.json)

## 공개 자료 재탐색

저자 페이지, 원 저장소의 소스 트리·릴리스·관련 이슈, 공식 데이터 카드와 공개 모델·데이터셋 색인을 조회하고 응답을 별도로 보존했다. 검색 범위에서 Beyond DER 원 80,000시간 사전학습 가중치, MCA 전용 RTM/MC 및 확인 가능한 teacher, PATSE 학습 완료 가중치·저자 원 56시간 생성 파일·전체 WSJ 원음의 공개 재배포는 확인하지 못했다. MCoRec 배포자는 화자별 VTT 정답의 공개 범위를 train/dev로 명시한다. WOLF 로컬 입력의 채널이나 화자 수를 추측해 채우지 않았다.

[실제 조회 응답 색인](sources/original_assets_20261122/index.json) · [MCoRec 배포 설명](https://huggingface.co/datasets/MCoRecChallenge/MCoRec) · [RSL 원 출처 조사](source_search_followup.md)

## 실행 명령

프로젝트 루트에서 실행한다. 가중치·원 음원 SHA와 원 저장소 commit은 각 프로토콜 및 실행 receipt에 있다. 일부 러너는 완료된 결과를 보호하므로 재평가 시 별도 작업사본을 사용한다.

```bash
.venv/bin/python -m scripts.audit_original_assets
.venv/bin/python -m experiments.libricss_joint_failure
.venv/bin/python -m experiments.libricss_identity_recovery
.venv-gpu/bin/python -m experiments.locata_recovery
.venv/bin/python -m experiments.locata_recovery_analysis
.venv-gpu/bin/python -m experiments.arraydps_author_examples
.venv-gpu/bin/python -m baselines.patse.simulated_dialogues --plan --render-first-each-split 1
.venv-gpu/bin/python -m baselines.patse.training --manifest data_external/patse_simulation/first_1_each_split/manifest.json --output results/metrics/patse_paired_room_supervision --epochs 1 --batch-size 1 --samples 64000 --epsilon 1e-8 --optimizer Adam --clip-norm 5 --batch-reduction mean_per_example --seed 2026
.venv-gpu/bin/python -m baselines.patse.train_dialogues --epochs 1 --output results/metrics/patse_full_dialogue_pass
.venv-gpu/bin/python -m experiments.locata_patse
.venv/bin/python -m experiments.locata_paired_extraction_analysis
.venv/bin/python -m experiments.patse_asr_control
.venv/bin/python -m experiments.patse_asr_analysis
.venv-gpu/bin/python -m experiments.beyond_der_ami
.venv/bin/python -m experiments.beyond_der_ami_analysis
.venv/bin/python -m experiments.wolf_spatial
.venv/bin/python -m scripts.vctk_source_index
.venv/bin/python -m experiments.locata_acoustic_asr
.venv/bin/python -m experiments.locata_verify_sentences
.venv/bin/python -m experiments.locata_sentence_asr
.venv/bin/python -m experiments.replay_phase_calibration
.venv-gpu/bin/python -m experiments.replay_patse_transfer
.venv/bin/python -m experiments.replay_patse_scoring
.venv-gpu/bin/python -m experiments.voxconverse_transfer
.venv/bin/python -m experiments.voxconverse_analysis
.venv-gpu/bin/python -m experiments.ramc_transfer
.venv/bin/python -m experiments.ramc_analysis
.venv/bin/python -m scripts.rsl_release_inventory
.venv/bin/python -m experiments.respeaker_geometry
.venv/bin/python -m scripts.update_measured_recovery_status
.venv/bin/python -m scripts.refresh_completion_audit
.venv/bin/python -m scripts.reports
```

이 장비의 CTranslate2는 CUDA 12 cuBLAS를 필요로 한다. `LD_LIBRARY_PATH` 앞에 `/home/yereum/miniconda3/envs/dv/lib/python3.11/site-packages/nvidia/cublas/lib` 및 같은 환경의 `nvidia/cudnn/lib`를 지정해 실행했다. `PATSE_WHISPER_DIR`을 지정하면 공개 대용량 모델을 다시 받지 않고 LFS SHA256으로 확인한다. 추가 채점 패키지는 `pystoi==0.4.1`과 `jiwer==4.0.0`이다.

## 실험 저장 및 재실행

원 시험 대화 두 개에서 검증한 RSL2019 절차를 `experiments.rsl_test_localization --watch`로 전체 시험 디렉터리에 적용한다. 원 WAV 캐시는 계산 직후 여섯 채널 시료 모두를 무손실 압축하며 RIFF 헤더와 후행 바이트를 보존한다. 복원 SHA256이 원본과 일치한 경우만 중복 WAV 캐시를 회수한다. 복원은 `.venv/bin/python -m scripts.rsl_lossless_cache --restore`로 할 수 있다.

LibriReplay에서는 OpenSLR의 공식 test-clean 음성·대본 2,620쌍을 원 압축파일 MD5로 검증했다. 285개 타깃 중 135개의 전체 대본이 원 발화의 유일한 순서로 분할됐다. 독립 파형 등록·원 에너지 보존·순서 조건을 통과한 사례는 369번이며 서로 다른 원 발화는 332개다. 이 엄격한 필터는 인접 발화의 약한 음향이 포개지는 경우도 제외한다. 보정 화자를 제외한 추출 평가에 연결되는 원 발화 212개는 네 가지 배치에서 848번 등장한다. 인식기가 단어별 시간을 내지 않아 VAD 구간이 발화 경계에 걸치는 사례는 따로 표시한다. [원본 대조 결과](../results/metrics/replay_utterance_references/summary.json) · [발화 채점 규칙](../results/metrics/replay_verified_words/protocol.json)

장기 실험의 완료 파일과 활성 프로세스를 `scripts.finish_original_corpus_runs`가 점검한다. 독립 추론이 끝난 코퍼스에 한해 채점·보고서 갱신을 실행한다. 재부팅 뒤 SpatialNet과 PATSE의 휘발성 원음은 우선 복구해야 하며 MMAR는 원본 아카이브에서 오프라인으로 다시 마운트할 수 있다. 처음 지정된 네 로컬 데이터셋은 수정하지 않았다. [장기 실행 상태](../results/logs/original_corpus_workflow/state.json) · [MMAR 원본 보존 및 캐시 복구](../baselines/raise/README.md)

ReSpeaker 제조사 PCB와 LibriReplay의 서로 다른 보정 대화 3개로 배열 방향과 채널 대응을 추정했다. 보정 대화를 하나씩 제외했을 때 물리 도착시간차의 중앙 절대오차는 16 kHz에서 각각 0.140, 0.221, 0.369 샘플이다. 거의 대칭인 배열이므로 여러 내부 라벨과 회전 조합이 비슷한 예측을 만든다. 추정 좌표를 사용한 수식 7의 첫 실제 대화 평가는 4개 배치·3개 타깃으로 한정하며, 모든 배치 완료 후에만 점수를 산출한다. [좌표 적합 및 검증](../results/metrics/replay_array_pose/summary.json)

```bash
.venv/bin/python -m experiments.replay_array_pose
.venv-gpu/bin/python -m experiments.replay_geometric_patse --first-dialogue --device cpu
.venv/bin/python -m experiments.replay_geometric_scoring acoustic
.venv/bin/python -m experiments.replay_geometric_scoring lexical
```

## 동일한 마스크에서 마이크 수의 효과

MCA 원 학습에 사용된 NOTSOFAR v1.5의 원본 6개 shard에서 사전 지정한 3초 구간 12개를 직접 읽었다. 원 혼합음의 7채널을 화자별 초기 음상·후기 잔향·잡음의 합으로 복원해 12개 모두 PCM 양자화 오차 안에서 일치함을 확인했다. 세 장면의 6개 crop으로 6회 학습한 61,086,340개 파라미터 MC 모델을 다른 세 장면의 6개 crop에서 검증했다. 명확한 1,015프레임의 mask MAE는 0.4792에서 0.4115로 내려갔다. 발화가 있었던 14개 화자 슬롯 전체의 평균 SI-SDR는 원음 −6.50 dB, 동일 mask로 처리한 공식 7채널 MVDR −7.10 dB였다.

마스크를 고정하고 빔포머에서만 2·4·7개 마이크로 바꿨다. 7채널에서 일반화한 연산과 원 MVDR의 복소 출력은 완전히 일치했다. 원 참조음으로 만든 oracle 마스크의 7채널 평균 이득은 +12.07 dB로 14개 모두 개선됐다. 6회 학습 모델에서는 최상 고정 2채널 +0.020 dB, 타깃별 채널 oracle +0.106 dB였다. 원 3개 장면과 알려진 활동 조건에서 마스크 품질에 따라 채널 수의 효과가 바뀌었다. 실제 ASR 또는 학습 완료 MCA에 관한 결론은 낼 수 없다. [180개 후보 행동의 원자료](../results/metrics/mca_original_simulation/spatial_oracle/source_actions.jsonl) · [비교 Figure](../results/figures/mca_original_sim_spatial_masks.pdf)

### PhaseCoder 음량 변화에 따른 방향 복구와 훼손

RSL2019 원 시험 파일 중 아카이브 순서의 첫 12개에서 동일한 활성 프레임 1,866개를 비교했다. 모든 마이크에 같은 이득을 곱했을 때 73개 프레임은 처음으로 방위 오차 10도 이내에 들었고, 원래 맞았던 15개는 그 범위를 벗어났다. 판단 보류는 206개에서 61개로 바뀌었다. 순 정확도 변화는 +3.11%p였고 녹음 단위 paired bootstrap 95% 구간은 +2.12~+4.16%p였다. 고정 음원 자료이며 저자의 후보 bin 해석·정규화 원 설정은 아직 확인되지 않았다. [프레임별 원자료](../results/metrics/phasecoder_rsl_test/gain_first12/paired_frames.csv.gz) · [Figure](../results/figures/rsl_test_gain_transitions_first12.pdf)

### Beyond DER의 원 인용 생성기와 사전학습

원 EEND 생성기로 1~8화자 녹음 8개, 1.292시간, 실제 발화 배치 531개를 검증했다. 이 데이터로 220초 crop, 100,000스텝 Noam warmup, BF16을 적용한 3개 업데이트를 실행했다. 공개 실행 인터페이스에서 저장 파라미터가 모두 복원됐다. 이미 학습한 TA 세 설정으로 별도 추론한 24개 조건은 NIST와 대조했다. 80,000시간 사전학습의 수렴과 결과는 미확인이다. [코퍼스](../results/metrics/beyond_der_simulation_audit/complete.json) · [학습 기록](../results/metrics/beyond_der_pretraining_native_pilot/steps.jsonl) · [독립 채점](../results/metrics/beyond_der_simulation_audit/frozen_evaluation/summary.json)

### 발화 단위 단어 복구와 시간 경계

평가 화자를 보정 화자와 분리하고, 고정 목록에서 앞선 32개 대화의 물리 녹음 128개를 조사했다. 원 LibriSpeech 문장과 음향으로 확인한 352개 발화·배치 중 348개에 중첩이 있었다. 고정 30 ms 시계에서 원본과 추출 출력의 ASR 구간 경계가 모두 명료했던 중첩 사례는 10개였다. 이전 오답 9개 중 1개가 정확해졌고, 이전 정답 1개는 추출 후 틀렸다. 단어 시점이 없는 모든 중첩 사례에 대해 순서를 보존하는 가능한 단어 배치를 계산하면 복구 수 범위는 1~23개, 훼손은 1~27개였다. 이 범위는 시간 정보의 불확실성이며 모집단 신뢰구간과 용도가 다르다. 이 결과로 검증 모듈의 일반적인 성공률을 추정하기는 어렵다. [발화별 범위](../results/metrics/replay_matched_actions/first32/bounds/utterance_bounds.jsonl) · [관측된 전사 변화](../results/metrics/replay_matched_actions/first32/instances.jsonl)

### ArrayDPS의 시드와 수치 재현성

원본 입력·원 prior·시드 2026·400단계를 고정한 두 번의 기본 실행에서 소스 순열과 이득을 맞춘 참조 신호 상관은 0.819, 0.765였다. 같은 GPU에서 PyTorch 및 cuDNN 결정론 알고리즘과 cuBLAS 작업공간 설정을 적용한 별도 두 실행은 참조 출력 2개와 가상 출력 2개 모두 float32 샘플이 비트 단위로 일치했다. WAV 컨테이너의 전체 해시와 PCM 해시를 별도로 기록했다. [수치 증거](../results/metrics/native_compute/deterministic_backend/summary.json) · [계측 및 일반 실행 대조](../results/metrics/native_compute/arraydps_repeatability.json)

### SpatialNet 초기 학습 단계에서의 표현·음질·단어 오류

원 LibriSpeech 460시간 음원 풀에서 학습한 Small의 8번째 체크포인트를 고정했다. LibriCSS 시험 녹음 54개의 첫 발화 각 하나(상위 세션 9개, 1,128단어)에서 동일 원 BLSTM/Kaldi의 WER이 원 신호 24.91%에서 분리 출력 35.20%로 증가했다. 정답에 따라 두 스트림 중 더 좋은 쪽을 골라도 오류는 281개에서 397개였다. WER 증가의 상위 세션 bootstrap 95% 구간은 +6.47~+14.41%p였다. 원 모델의 전체 학습 후 성능과 최적 epoch는 미확인이다. [발화별 참조·예측](../results/metrics/spatialnet_eight_updates_libricss/paired_utterances.jsonl) · [연산 및 인식 실행 기록](../results/metrics/spatialnet_eight_updates_libricss/summary.json)

별도로 NOTSOFAR 공식 simulation 훈련 3장면으로 동시 화자 수 선형 판독기를 적합했다. 독립 검증 3장면 1,027프레임의 정확한 개수 예측은 원 채널 로그 스펙트럼 519개, 무학습 표현 365개, 원 믹서에서 1회 업데이트한 표현 381개였다. 두 출력 용량 안에 드는 타깃 5개에서 SI-SDR 변화는 SpatialNet −18.21 dB, 정답 화자 활동을 제공한 6회 업데이트 MCA −1.06 dB였다. 초기 학습량·보조 정답·표현 차원·표본 수가 다르므로 모델의 최종 우열을 해석할 수 없다. [타깃·프레임별 측정](../results/metrics/spatialnet_original_sim_transfer/summary.json) · [Figure](../results/figures/spatialnet_simulation_representation.pdf)

### 녹음별 이득과 훼손

LibriReplay 65대화·260개 녹음에서 28회 학습한 PATSE를 경험적 위상으로 조건화했다. 총 63,976단어에서 원 단일 출력 cpWER은 75.61%, 전체 재처리는 82.03%였다. 재처리로 오류가 줄어든 녹음은 120개, 늘어난 녹음은 135개, 동률은 5개였다. 정답을 알고 녹음별로 처리를 선택한 상한은 72.55%였다. 시간 경계까지 검증된 147개 발화·배치 중 기존 오답 69개에서 9개를 정확히 복구했고 기존 정답 78개에서 16개를 훼손했다. [예산과 행동 원자료](../results/metrics/replay_processing_budget/summary.json) · [발화 정렬·채점](../results/metrics/replay_verified_words/summary.json)

독립된 NOTSOFAR 원 시뮬레이션 6개 장면·33개 타깃에서 3초에서 12.8초로 추정 마스크 문맥만 늘렸을 때 평균 SI-SDR 변화는 +0.29 dB였다. 정답 마스크를 고정하고 공분산 시간 범위만 늘렸을 때는 −1.01 dB였다. 동일한 중심부 샘플, 일곱 마이크와 동일한 참조 이미지를 사용했다. 이 수치는 짧은 문맥으로 여섯 번 업데이트한 추정기를 사용한 범위에 한정된다. [다섯 행동의 동일 표본 비교](../results/metrics/mca_long_context/summary.json)

실제 조건부 ASR에서는 이전 평가 발화와 개발 발화의 원본 ID를 모두 제외했다. 개발 544발화에서 고정한 Kaldi 문장 신뢰도 하위 사분위 규칙이 새 시험 54발화 중 13개를 골랐다. 선택한 출력은 12개에서 단어 오류가 늘고 1개에서 줄었다. 빈 전사 2개 중 1개에는 단일 lattice 경로에 부여되는 큰 margin이 있었다. 1,208단어의 오류 수는 원 입력 345, 추정 신뢰도 선택 473, 실제 시도한 출력에 한한 정답 선택 상한 340이었다. 후보 검출과 전사 저장까지 CPU 배치 총 171.3초, RTF 0.410이었다. [실측](../results/metrics/spatialnet_selective_asr/summary.json) · [손상 사례 Figure](../results/figures/spatialnet_live_confidence_damage.pdf)

## 같은 녹음에서 물리 좌표와 실측 지연을 선택하는 비용

중첩률 75–100%인 13대화·52녹음 전체에서 17,520단어를 대조했다. 원 단일 출력 83.73%, 실측 지연 조건 82.71%, 수식 7 좌표 조건 83.37% cpWER였다. 대화 단위 bootstrap에서 좌표 조건과 실측 조건 차이의 95% 구간은 −0.07~+1.33%p였다. 재처리 생략을 허용한 정답 기반 선택에서 최대 예산의 단일 최선 방식은 548개, 두 방식 선택은 640개의 단어 오류를 줄였다. 원 발화·배치 188개 중 세 출력 모두에서 시간 경계가 명확한 사례는 4개뿐이었다. 녹음 단위의 단어 오류 대조와 이 작은 발화별 정확 복구 분모는 별도로 기록했다. 나머지 중첩 구간도 같은 등록 규칙으로 산출된다. [녹음·발화·비용 원자료](../results/metrics/replay_steering_choice/)


## 저자가 학습한 SpatialNet에서 화자 선택과 잔향 제거

저자가 공개한 110개 WAV의 헤더와 해시를 확인했다. 전체 시간축과 마이크 순서가 일치하는 원본 혼합음 10개를 찾고 개발 예제 1개를 분리했다. 나머지 시험 예제 9개·295단어를 같은 원 Kaldi로 채점했다. 목표 화자의 전사를 보고 정답 출력을 골랐을 때 WER은 Small 6.78%, Large 7.80%였다. 원 채널은 37.97%였다. ASR 문장 신뢰도로 출력을 선택하자 각각 40.00%, 41.69%가 됐다. 각 모델에서 선택이 달라진 4건 중 3건에는 다른 동시 화자에게만 있는 네 단어 구절이 적어도 하나 있었다. 목표 화자 확인 실패가 높은 신뢰도의 오답으로 이어진 구체적인 사례다. 저자가 선별한 중첩률 40% 조건이며 부분적으로 겹친 경쟁 발화에는 단어별 정답 시각이 없다. [발화 및 출력별 자료](../results/metrics/spatialnet_author_demos/) · [Figure](../results/figures/spatialnet_published_stream_recognition.pdf)

REVERB 실녹음 10개에서 원 채널, WPE 계열 세 방식, Small, Large를 SRMR 원 오픈소스로 측정했다. 근거리 5건의 평균 SRMR은 원 채널 3.66, Small 8.12, Large 7.70이었다. 원거리 5건은 각각 3.81, 7.74, 7.79였다. 두 모델 모두 10건에서 값이 올라갔다. 지표 저자의 자체 테스트 값과 오차는 1e-8 이내였다. 대회 제공 점수표 10건과의 최대 절대 차이는 0.07574였다. 참조 없는 잔향 지표와 목표 화자의 단어 인식은 분리해 해석했다. [개별 점수와 대회 대조표](../results/metrics/spatialnet_author_reverb/) · [Figure](../results/figures/spatialnet_published_reverb.pdf)
