# 16개 기준선 재실행

명령의 작업 디렉터리는 Git 루트 아래 `own/baseline`이다. `OUT`은 새 결과 디렉터리, `WORK`는 모델 작업용 디렉터리다. 아래 셸 변수와 명령은 같은 bash 세션에서 실행한다. 원 데이터의 경로, 다운로드 및 모델별 설치는 [데이터 접근 조건](data_rights.md), [환경별 패키지](environments), [원본 설치 절차](runbook.md)에 있다. 이번 실행에서 실제 로드 가능한 패키지와 장비도 기록했다. [실측 환경](../../results/audit_16/environments)

```bash
OUT=results/my_replay
WORK=.runtime/my_replay
AMI=.runtime/repro16_pristine_ami
REF=results/metrics/beyond_der_ami/references
PY=.venv/bin/python
GPU=.venv-gpu/bin/python
DZ=.runtime/repro16-diarizen/bin/python
HOST=(../acoustic-spatial-linguistic*/)
mkdir -p "$OUT" "$WORK"
stage() { bash -x scripts/replay_audit_16.sh "$1" "$OUT" >"$OUT/$1.log" 2>&1; }
python3 -m scripts.reproduction_assets verify "$OUT/weights.json" --include-auxiliary
python3 -m scripts.audit_hub_weights "$OUT/hub_weights.json"
python3 -m scripts.audit_reproduction_sources "$OUT/publishers.json"
python3 -m scripts.audit_ami_references "$REF" "$OUT/ami_references.json"
"$PY" -m scripts.acquire_reproduction_ami "$AMI" "$OUT/ami_audio.json"
```

| 모델 | 이 호스트에서 사용한 진입점과 채점 단위 |
|---|---|
| Community-1 | `stage community1`, `stage community-score`. AMI SDM 16개를 원 WAV에서 처리한다. 아래에 별도 설치와 역순 비교가 있다. |
| DiariZen | `stage diarizen-v1-batch4`는 과거 조건을 재생한다. `stage diarizen-v1`, `stage diarizen-v2`는 각각의 TOML을 로드한다. `stage diarizen-v1-score`, `stage diarizen-v2-score`는 서로 다른 저자 주석으로 평가한다. `stage diarizen-v1-release`는 두 번째 v1 결과 경로를 사용한다. |
| DiCoW | `stage dicow`, `stage dicow-score`. `diarizen-v1` 결과 전체와 원 WAV가 필요하다. `stage dicow-release`, `stage dicow-release-score`는 `diarizen-v1-release`에서 시작한다. AMI EMMA 5초 tcpWER를 산출한다. |
| Nemotron 3 | `stage nemo-ami`, `stage nemo-nsf`. 공식 NeMo 스트리밍, AMI 16개, NOTSOFAR SC 160개 장치. ASR forced alignment와 UEM은 채점 입력이다. |
| DOVER-Lap | `stage dover`. 논문 시점 Git 버전에서 저자 RTTM 3개를 두 번 결합하고 AMI 전체를 dscore로 채점한다. 상류 입력별 oracle 사용은 행렬에 표시했다. |
| Spatio-spectral | `stage spatial-der`, `stage gss-score`는 저장된 추정 RTTM과 종전 ASR 출력을 각각 다시 채점한다. 아래 명령은 7채널 분리부터 다시 계산한다. |
| LS-EEND | `stage ls`, `stage ls-score`. 16개 Mix-Headset 원본 FLAC, AMI 도메인 가중치, 8 kHz 변환, 프레임 스트리밍. 채점에는 보유한 DiariZen RTTM/UEM을 사용한다. |
| MOSS | `stage moss`. AISHELL-4 20개 회의의 원 8채널 평균, 공식 생성 함수, batch 1. 공개 TextGrid로 일반 채점과 SGLang 채점을 함께 기록한다. `stage moss-score`는 종전 출력 재채점이다. |
| SPATEX | `bash scripts/replay_spatex_paper.sh "$OUT/spatex_full" "$WORK/spatex"`. 저자 소스에서 3개 조건을 각각 500개 생성하고 epoch 85로 테스트한다. `stage spatex`는 별도로 공개 데모에서 추정 DOA를 시험한다. |
| Dixtral QA | `stage dixtral-score`는 ASR 전용 AMI 16개와 QA 758개 요약을 재채점한다. 새 ASR 추론은 아래에 있다. 공개 QA 7,861문항 중 표 4 유형은 6,056개다. 원 Gemini 판정은 별도다. |
| SpatialNet | `stage spatialnet-score`는 54개 세션, 4,479개 발화의 원 BLSTM/Kaldi 인식 결과를 다시 집계한다. `bash scripts/replay_audit_16.sh spatialnet-train "$OUT" "$WORK/spatialnet_train"`는 확인된 10,010번째 업데이트의 optimizer를 복원해 10,110번째까지 진행한다. |
| PhaseCoder | `stage phase`. 체크포인트가 복원된 JAX로 동결된 LOCATA eval/task3의 5개 benchmark2 녹음을 다시 처리한다. 같은 NAO 배열의 이동 화자 과제다. 정적 task1/2는 아래의 별도 명령에서 실행한다. |
| ArrayDPS | `stage array`, `"$PY" -m scripts.audit_array_separation "$OUT/array.json" --predictions "$OUT/array"`. 신규 합성 시험은 3개 혼합, 400단계, 단일 trial이다. `--recipe paper_c2_qualified`로 바꾸면 인쇄된 알고리즘의 재구성을 대조할 수 있다. 저자 배포 음원 재채점은 `"$PY" -m scripts.audit_array_separation "$OUT/array_demos.json"`. SMS-WSJ 원 실험은 [1,332개 × 5회 절차](runbook.md#libricss-7채널과-sms-wsj)에 있다. |
| PATSE | `stage patse`로 동결된 rooms_77 모델의 개발 22창을 처리한다. 아래 명령은 동일 모델에 실측 재생 녹음 전체와 논문 표의 대상 방향을 입력한다. |
| MCA-DCF-DS | `stage mca`. 녹음별로 5 epoch 적응한 추정 활동을 로컬 4출력 분리기에 넣고 실제 장치 2개에서 인식한다. 학습·시뮬레이션·적응·최종 인식은 [개별 진입점](runbook.md)에 있다. |
| Beyond DER | `stage beyond-pretrain`. 합성 8개 장면에서 128 optimizer update, batch 2. 아래 명령으로 사전에 정한 임계값 0.5에서 129개 회의 전체와 순서 민감도를 별도로 평가한다. |

## 독립 설치와 실행 순서

```bash
/home/yereum/miniconda3/envs/spatialnet/bin/python -m venv "$WORK/community"
"$WORK/community/bin/pip" install --no-deps -r docs/reproduction/environments/community1-linux-py310.txt
"$WORK/community/bin/pip" check
mapfile -t WAVS < <(ls "$AMI"/*.wav | LC_ALL=C sort -r)
bash scripts/run_rebuild_guarded.sh --gpu env PYTHONHASHSEED=23 HF_HUB_OFFLINE=1 \
  "$WORK/community/bin/python" -m baselines.pyannote_community1.run --write-rttm \
  "${HOST[0]}models/community1" "$OUT/community_clean" "${WAVS[@]}"
"$WORK/community/bin/python" -m evaluation.rebuild.pyannote_ami_metrics \
  "$OUT/community_clean" "$OUT/community_clean.json" --reference "$REF"/only_words/rttms/test/*.rttm --uem "$REF"/uems/test/*.uem
python3 -m scripts.compare_ami_replays "$OUT/community1" "$OUT/community_clean" "$AMI" "$OUT/community_comparison.json"
```

DiariZen의 별도 환경은 `../../motivation_exp/runs/20261105_adversarial/.venv/bin/python`이다. 디렉터리를 바꾸어 v1/v2에 동일한 인자와 역순 WAV를 주고 `scripts.compare_ami_replays`로 화자 구간을 비교한다. DiCoW는 같은 비교기에 `--asr`를 주면 시간표시 전사, 토큰 전사와 decoder 설정을 비교한다. 동일 GPU에서 프로세스와 Python 환경을 분리했다.

## 분리, 인식, 재채점

```bash
MF=results/manifests/sessions.jsonl
ACT=results/rebuild/spatial_paper_libricss
bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.runtime/spatiospectral SLURM_STEP_NUM_TASKS=1 \
  "$PY" -m scripts.reproduce_libricss_gss gss "$MF" "$ACT" "$WORK/switching" "$OUT/switching_asr" --workers 4 --beamformer switching
python3 -m scripts.replay_switching_asr "$WORK/switching" "$OUT"
```

4채널 파이프라인에서 주석 전달을 끊은 전체 실험은 `"$PY" -m scripts.replay_blind_libricss "$OUT" --workers 2`로 수행한다. 이 명령은 60개 입력 데이터베이스의 화자 ID·발화 시작·길이 배열이 모두 비었는지 검사하고 세 단계의 RTTM을 종전 결과와 비교한다. `--author-reference`는 논문 시점 드라이버의 주석 포함 조건을 재실행할 때만 사용한다.

60개 회의 각각에 대해 입력 WAV·추정 RTTM·분리 영수증·인식 모델·참조 전사의 해시를 검사한다. scorer는 MeetEval과 별도 Hungarian 최적 할당의 편집 수가 일치할 때 결과를 쓴다. `WORK/switching`에는 분리 WAV와 회의별 영수증이 남는다.

```bash
mkdir -p "$OUT/dixtral"
for wav in "$AMI"/*.wav; do
  sid=$(basename "$wav" .wav)
  bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.runtime/dixtral:.runtime/dicow_scoring \
    ../../motivation_exp/runs/20261105_adversarial/.venv/bin/python -m baselines.dixtral.asr \
    checkpoints/dixtral_asr "$wav" "$OUT/diarizen-v1/$sid.json" "$OUT/dixtral/$sid.json"
done
env PYTHONPATH=.runtime/dicow_wer_ref "$GPU" -c 'import runpy,sys;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("evaluation.rebuild.dixtral_asr_score",run_name="__main__")' \
  data_external/ami_sdm/ami-sdm_supervisions_test.jsonl.gz "$OUT/dixtral" "$OUT/dixtral_fresh.json"

bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.venv/lib/python3.11/site-packages "$GPU" -m experiments.replay_geometric_patse \
  --selection results/metrics/four_model_validation/patse/selected.json --output "$OUT/patse_recorded" --first-dialogue --device cpu
"$PY" -m experiments.replay_geometric_scoring acoustic --results "$OUT/patse_recorded"

for ck in "$OUT/pretrain/latest.pt" checkpoints/beyond_der_local_hybrid_alpha2/averaged.pt; do
  tag=$(basename "$(dirname "$ck")")
  bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.venv/lib/python3.11/site-packages "$GPU" -m scripts.audit_beyond_count "$ck" "$OUT/count_$tag"
done
bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.venv/lib/python3.11/site-packages "$GPU" -m scripts.beyond_validation_order "$OUT/beyond_after.json"
```

## 원 배포 파일 다운로드와 추가 학습

```bash
mkdir -p "$OUT/web"
LREV=3dbff9bef0a6b5466c050e79d661334c1a112ca7
WREV=edaa852ec7e145841d8ffdb056a99866b5f0a478
"$PY" -m scripts.fetch_reproduction_snapshot real-recordings/LibriReplay-DOA "$LREV" \
  "data_external/libri_replay_doa/$LREV" "$OUT/web/libri_replay_doa.json" --repo-type dataset
"$PY" -m scripts.fetch_reproduction_snapshot Systran/faster-whisper-large-v3 "$WREV" \
  "$WORK/whisper" "$OUT/web/whisper_large.json"
"$PY" -m scripts.acquire_mca_training_shard data_external/notsofar_simulation_ranges/train-000000.tar "$OUT/web/mca_training_shard.json"
python3 -m scripts.acquire_sms_wsj_test_rirs data_external/sms_wsj_rirs "$OUT/web/sms_wsj_rirs.json" --workers 16
```

LibriReplay 다운로드 기록에는 전체 파일별 해시가 들어 있다. MCA의 위 shard에는 57개 시뮬레이션 녹음, 0.822시간이 있다. 보존해 둔 crop의 원래 byte range 10개를 전체 파일에서 다시 읽어 대조한다. SMS-WSJ 명령은 원 배포 압축을 순서대로 읽어 시험용 5,328개 RIR만 저장한다. 원 발화 취득 조건은 [데이터 문서](data_rights.md)에 있다.

```bash
NVIDIA_LIB=/home/yereum/miniconda3/envs/dv/lib/python3.11/site-packages/nvidia
for part in {0..113}; do
  bash scripts/run_rebuild_guarded.sh --gpu env "LD_LIBRARY_PATH=$NVIDIA_LIB/cublas/lib:$NVIDIA_LIB/cudnn/lib:${LD_LIBRARY_PATH:-}" \
    PYTHONPATH=.venv/lib/python3.11/site-packages "$GPU" -m scripts.replay_patse_corpus infer \
    "$OUT/patse_full" --snapshot "$OUT/web/libri_replay_doa.json" --work "$WORK/patse_waves" --asr "$WORK/whisper" --parts 114 --part "$part"
done
"$PY" -m scripts.replay_patse_corpus score "$OUT/patse_full" --snapshot "$OUT/web/libri_replay_doa.json"
bash scripts/run_rebuild_guarded.sh env JAX_PLATFORMS=cpu .venv-phasecoder/bin/python -m scripts.replay_phasecoder_static \
  data_external/locata "$OUT/phase_static.json"
bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.venv/lib/python3.11/site-packages "$GPU" \
  -m experiments.mca_reconstructed_teacher --output "$WORK/mca_teacher"
```

SpatialNet의 추가 학습을 마친 후 다음 명령으로 4,479개 원 발화를 분리하고 두 출력에 각각 BLSTM/Kaldi를 실행한다. 채점기는 입력 명단 및 checkpoint milestone의 SHA-256을 다시 검사한다.

```bash
CK="$WORK/spatialnet_train/milestone_10110.json"
GRID=results/metrics/libricss_original_asr_test
for stage in separate decode; do
    bash scripts/replay_spatialnet_stages.sh "$stage" "$CK" "$WORK/spatialnet_waves" \
        "$OUT/spatialnet_10110" "$OUT/spatialnet_10110/score.json" &
done
wait
```

Spatio-spectral의 개발 6개 시간·주파수 마스크 초기화 조건에서는 위 7채널 명령의 활동 경로에 `$OUT/blind_diarization`을 주고 `--beamformer switching --initialization estimated-tf`로 실행한다. 독립적으로 얻은 실제 채널 간 지연을 회의별 영수증에 포함한다. [선행연구](https://arxiv.org/abs/2311.15597)

## 원음 복원 및 추가 대조 실험

```bash
env PYTHONPATH=.runtime/audit16_smstool:.runtime/repro16_sources/sms_wsj:.runtime/spatiospectral SLURM_STEP_NUM_TASKS=1 \
  "$PY" -m scripts.recover_arraydps_demo_inputs "$WORK/sms_demo" "$OUT/web/array_demo_render.json"
"$PY" -m scripts.replay_arraydps_demos "$OUT/web/array_demo_render.json" "$WORK/sms_demo/manifest.jsonl" "$OUT/array_demo_fresh"
bash scripts/replay_mca_adaptation.sh "$WORK/mca_teacher" "$WORK/mca_adapt"
"$PY" -m scripts.acquire_beyond_voxconverse data_external/beyond_voxconverse "$OUT/web/beyond_voxconverse.json"
bash scripts/replay_beyond_voxconverse.sh data_external/beyond_voxconverse/manifest.jsonl "$OUT/pretrain/latest.pt" "$WORK/beyond_vox" "$OUT"
```

ArrayDPS는 저자가 올린 무향 PCM 10개와 공개 `sms_wsj`의 ID 기반 난수·이득·잡음·6채널 RIR로 5개 입력을 생성한다. 원 혼합 및 원 화자별 기준 파형의 첫 채널은 생성 후 검증에 사용한다. 원 데모가 선택한 예제 전체에서 채널 0/2/4와 400 step, 5 trial을 고정했다. [저자 데모](https://arraydps.github.io/ArrayDPSDemo/) · [방향·파형 검증](../../results/audit_16/web/array_demo_render.json)

VoxConverse는 저자의 216개 개발 원음과 232개 테스트 원음을 재취득해 원 MD5와 주석 ID를 검증한다. 개발 자료의 80:20 분할 순서는 `SHA256(2026/<recording>)`이다. 학습기의 8인 한도 밖인 예제별 제외 사유도 남긴다. 이번 학습은 Beyond DER 원 설정 중 VoxConverse 한 도메인에 해당한다. 체크포인트는 개발 회의의 추정 화자 수 DER로 선택한다. [VoxConverse 공식 다운로드와 MD5](https://mm.kaist.ac.kr/datasets/voxconverse/)

LS-EEND는 저자의 batch forward와 10 ms frame-domain scorer도 실행한다. 모델은 음원만 입력받는다. 각각 DiariZen과 BUT only_words의 AMI 참조를 Kaldi 형식으로 만들어 후속 채점에 전달한다.

```bash
"$PY" -m pip install --no-deps --target "$WORK/lsdeps" pyannote.metrics==3.2.1 pyannote.core==5.0.0 pyannote.database==5.1.3 docopt==0.6.2
bash scripts/run_rebuild_guarded.sh env PYTHONPATH="$WORK/lsdeps:.runtime/ls_eend:.runtime/dicow_scoring:.venv/lib/python3.11/site-packages" \
  CUDA_VISIBLE_DEVICES= "$GPU" -m scripts.replay_ls_eend_native "$OUT/ls_native" "$WORK/ls_native"
```

### 추가 원자료 검증과 학습

```bash
env PYTHONPATH=.runtime/audit16_smstool:.runtime/repro16_sources/sms_wsj:.runtime/spatiospectral SLURM_STEP_NUM_TASKS=1 \
  "$PY" -m scripts.verify_arraydps_demo_rirs "$OUT/web/array_demo_render.json" data_external/sms_wsj_rirs "$OUT/web/array_six_channel_rirs.json"
"$PY" -m scripts.acquire_mca_training_shard data_external/notsofar_simulation_ranges/val-000000.tar "$OUT/web/mca_validation_shard.json" --split val
bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.venv/lib/python3.11/site-packages "$GPU" -m experiments.mca_native_shard_training \
  "$OUT/web/mca_training_shard.json" "$OUT/web/mca_validation_shard.json" "$WORK/mca_native_shard" "$OUT/mca_native_shard"
QA=(.runtime/repro16_nsf_qa/native3/*_qa.jsonl.gz)
for part in {0..9}; do
  bash scripts/run_rebuild_guarded.sh --gpu env HF_HUB_OFFLINE=1 PYTHONPATH=.runtime/dixtral:.runtime/dicow_scoring \
    ../../motivation_exp/runs/20261105_adversarial/.venv/bin/python -m scripts.replay_dixtral_questions generate \
    "${QA[0]}" "$OUT/dixtral_gender" --group gender --part "$part" --parts 10
done
"$PY" -m scripts.replay_dixtral_questions verify "${QA[0]}" "$OUT/dixtral_gender" --group gender
bash scripts/test_reproduction_checkout.sh HEAD "$WORK/checkout" "$OUT/clean_checkout.log"
```

Dixtral의 `--group all`은 평가 원표 7,861문항을 두 장치에서 생성한다. `gender`는 같은 원표에서 해당 유형 442개를 두 장치에서 생성한다. 판정 파일이 없는 항목은 공식 Gemini 정확도를 산출할 수 없다. MCA의 검증 샤드에는 학습 샤드와 공통인 원 녹음 ID가 없어야 한다. 3초 창에 쓰는 화자 활동 정답은 분리기 구성요소 학습·검증에만 적용한다. 테스트 녹음에 적용하는 KD 실험은 실제 추정 활동으로 진행한다.

### MCA 전체 평가 장치

```bash
"$PY" -m scripts.notsofar_challenge_roster --output "$OUT/mca_roster"
for stage in front adapt recognize; do
  bash scripts/replay_mca_whole_challenge.sh "$stage" "$OUT/mca_roster" "$WORK/mca_complete" "$OUT/mca_complete" "$WORK/mca_teacher"
done
```

원 배포에 등록된 80개 회의, 160개 장치, 1,120개 마이크 파일과 정답 전사를 대조한다. `front`는 저자의 채널 0 NSD 계통에서 출발해 실제 7채널에 공간 마스크를 계산하고, 추정 단일 화자 발화로 장치별 적응 자료를 합성한다. `adapt`는 해당 장치에서 만든 자료와 별도 train teacher로 NSD를 5 epoch 학습한다. `recognize`는 고정된 로컬 4출력 MC와 MVDR, 저자의 구간 작성기와 Whisper Large-v3를 한 장치씩 실행한다. 완전한 8초 합성 학습창을 만들 수 없는 장치는 전용 학생을 학습할 수 없으므로, 보조 평가에서는 원래의 로컬 결합 모델을 실행하고 장치 ID와 조건을 기록한다. 전체 채점은 160개 장치 파일이 모두 있어야 완료된다. 선행 논문이 정의한 RTM은 별도 NSD의 확률로 시간 마스크를 교체하는 연산이다. [DCF-DS 선행 논문](https://arxiv.org/abs/2411.06667) · [MCA 출판본](https://www.isca-archive.org/interspeech_2026/niu26b_interspeech.html)

### PATSE와 NeMo 비교 조건

PATSE의 동일 조건 비교는 위 456녹음 명령에서 `--model pilot28`과 별도의 파형·결과 폴더를 지정해 실행한다. 두 가중치에 같은 공장 좌표, 목표 DOA, Silero, Whisper Large-v3, 영어 정규화를 사용한다. 이전 260녹음의 82.84%는 별도로 캘리브레이션한 방향 조건을 사용했다. 이번 456녹음 평가의 일부 발화는 과거의 캘리브레이션·검증에 등장한 적이 있다. 새 학습은 LibriReplay의 화자를 제외한 원 시뮬레이션 계획에 따라 50시간 train, 6시간 dev의 첫 패스를 재개한다. CUDA의 TIGER pooling backward에는 비결정적 원자 연산이 남아 있다.

```bash
while [[ ! -s $WORK/patse_room_pass/completion.json ]]; do
  bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.runtime/spatialnet_dependencies \
    "$GPU" -c 'import sys,runpy;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("scripts.continue_patse_training",run_name="__main__")' \
    "$WORK/patse_room_pass" "$OUT/patse_room_pass" --rooms 3
done
"$PY" -m scripts.acquire_alimeeting_test data_external/alimeeting_test "$OUT/web/alimeeting_test.json"
"$PY" -m scripts.acquire_ami_headset_mix .runtime/audit16_ami_mhm_mirror docs/rebuild/ami_ihm.json
for profile in ami-sdm ami-mhm nsf-sc ali-far ali-near; do
  bash scripts/replay_nemo_latency.sh "$profile" "$OUT/nemo_latency" "$WORK/nemo_inputs"
done
```

NeMo의 입력 버퍼는 원 표의 30.4초, 1.04초, 0.64초, 0.32초다. AliMeeting은 저자의 forced alignment를 별도로 받아 원 시험 20회의와 ID를 대조했다. Far에서는 배열의 채널 0을, Near에서는 60개 원 헤드셋의 회의별 동일 이득 믹스를 사용한다. [NVIDIA 추론·채점 설명](https://huggingface.co/nvidia/Nemotron-3-Diarization/blob/main/diarization_evaluation.md) · [강제 정렬 배포처](https://github.com/nttcslab-sp/diar-forced-alignment)

## LS-EEND의 AMI 개발셋과 oracle SAD 별도 조건

개발 18회의의 Mix-Headset 원본과 개발·시험의 두 가지 RTTM 및 UEM(총 102파일)을 고정 버전으로 확보했다. 시험셋을 역순으로 재추론하는 별도 실험은 메모리 정리 시 중단됐다. 아래 진입점은 모든 녹음을 채점한 후에만 split 점수를 출력한다. oracle SAD 조건은 Horiguchi 등의 Algorithm 1에 따라 10 ms마다 참조 음성 유무를 사후 처리에 사용한다. [취득 기록](../../results/audit_16/web/ls_ami_development.json) · [SAD 알고리즘](https://arxiv.org/abs/2106.10654)

```bash
"$PY" -m scripts.acquire_ls_eend_ami data_external/ami_ihm_development "$OUT/web/ls_ami_development.json"
for split in test dev; do
    env CUDA_VISIBLE_DEVICES= PYTHONPATH="$WORK/lsdeps:.runtime/ls_eend:.runtime/dicow_scoring:.venv/lib/python3.11/site-packages" \
        "$GPU" -m scripts.replay_ls_eend_conditions "$split" data_external/ami_ihm_development \
        "$OUT/web/ls_ami_development.json" "$WORK/ls_$split" "$OUT/ls_$split"
done
```

## 저장 공간 정리와 복구

현재 baseline의 원 점수, 예측, 학습 체크포인트 및 버전별 로그를 보존했다. 예전 LibriCSS 로컬 MCA 특징 캐시는 각 녹음의 `mixtures.jsonl`에 파일별 SHA-256이 있다. 다음 명령은 지정한 녹음의 모든 특징을 새 경로에 계산해 기존 영수증의 해시와 대조한 뒤 캐시에 설치한다. 복구 과정에서 입력 파형, 등록 소스 또는 특징이 바뀌면 중단한다. CHiME-6 개발 아카이브와 일회용 Community-1 환경의 재설치도 가능하다. [삭제·해시 기록](../../results/audit_16/storage_cleanup.jsonl) · [실제 복구 검사](../../results/audit_16/storage_restore_check.log)

```bash
"$PY" -m scripts.restore_mca_legacy_features dev 000
"$PY" -m scripts.acquire_chime6_clips --full-dev data_external/chime6
```

## 워크스테이션 자원과 재개

GPU 추론과 학습은 동일한 잠금을 사용한다. GPU가 필요한 작업을 한 번에 한 개 실행하고 GPU 메모리 4 GiB, 호스트 가용 메모리 12 GiB, 루트 디스크 여유 80 GiB를 감시한다. PyTorch 모델은 시작할 때 NVML이 읽은 가용량에서 GPU 예약분과 512 MiB를 뺀 값을 allocator 상한으로 적용한다. NeMo는 모델을 실제로 읽는 자식 프로세스에 적용한다. 실행 중 250 ms 간격의 측정에서 여유가 부족해지면 해당 실험 프로세스 그룹에 종료 신호를 보낸다. 순간적인 외부 할당은 두 측정 사이에 발생할 수 있다. 각 실행 로그에 최저 여유량과 종료 이유가 남는다.

MOSS는 동일한 BF16, 전체 녹음과 원 decoder를 유지하며 녹음마다 Python을 종료한다. 완료한 20개 원 출력을 모아 CER와 cpCER를 채점한다. Beyond DER은 아래 명령으로 원본 232개 예측의 화자 수 편향과 독립 채점을 다시 계산할 수 있다. 보관된 압축 예측은 해제한 파일의 SHA-256이 첫 채점 결과의 `predictions_sha256`과 일치한다.

```bash
bash scripts/replay_moss_recordings.sh "$OUT"
bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.venv/lib/python3.11/site-packages "$GPU" \
    -m scripts.audit_beyond_count "$OUT/pretrain/latest.pt" "$OUT/vox_pretrain" \
    --dataset voxconverse --manifest data_external/beyond_voxconverse/manifest.jsonl --rescore-to "$OUT/vox_count_repeat.json"
```

PATSE의 전체 학습 패스는 train 3,000개 방과 dev 360개 방의 완료 기록을 검증한다. 완료 후 456녹음 명령에 `--model full-pass --training-directory "$WORK/patse_room_pass"`를 추가하고 별도 출력 디렉터리에서 실행하면 개발 점수로 선택한 체크포인트가 적용된다.

DiariZen v2의 원 배치 32에서는 첫 WavLM 합성곱 뒤의 채널 정규화가 3.12 GiB를 추가 요청했다. 메모리 상한에서 원본 실행이 멈춘 실제 예외를 보존했다. `stage diarizen-v2-tiled`는 같은 32개 입력에 동일 가중치와 정규화 함수를 적용한다. 첫 층의 행별 정규화만 두 행씩 계산하고, 출력 stride를 보존하며 실제 첫 입력에서 네 행의 원 연산과 원소별로 대조한다. 이 조건은 별도 디렉터리에 기록한다. [원본 실행 로그](../../results/audit_16/diarizen-v2.log) · [실제 배포 라이브러리를 사용한 CPU 연산 대조](../../results/audit_16/diarizen_norm_cpu.log)

### Beyond DER 도메인과 MCA teacher 재실행

VoxConverse 시험 232개는 공식 v0.3 전체다. AISHELL-4는 20개 원본 8채널 음원을 모델의 산술 평균 전처리로 읽는다. AMI SDM와 headset mix는 같은 16회의로 공개 only_words 레이블과 시험 UEM을 사용한다. AliMeeting near는 원 60개 헤드셋으로 만든 20개 믹스다. 논문에서 명시하지 않은 AliMeeting 마이크 선택 및 주석 버전은 입력 명세에 기록했다. 참조 화자 수는 추론이 끝난 뒤에만 평가군을 나누는 데 사용한다. 해당 군에 녹음이 없으면 지표는 null이다.

```bash
"$PY" -m scripts.prepare_beyond_domains "$OUT/beyond_domains" --inputs "$WORK/nemo_inputs"
for domain in aishell4 ami-sdm ami-mix alimeeting-near; do
  bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.venv/lib/python3.11/site-packages "$GPU" \
    -m scripts.audit_beyond_count "$OUT/pretrain/latest.pt" "$OUT/beyond_domains/$domain-flash" \
    --memory-efficient-attention --dataset "$domain" --manifest "$OUT/beyond_domains/public_test.jsonl"
done
"$PY" -m scripts.acquire_magicdata_ramc data_external/magicdata_ramc "$OUT/web/magicdata_ramc.json"
for i in 1 2; do
  bash scripts/run_rebuild_guarded.sh --gpu env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
      PYTHONPATH=.venv-gpu/lib/python3.11/site-packages:.venv/lib/python3.11/site-packages "$GPU" \
      -m scripts.repeat_mca_teacher train "$WORK/mca_teacher_det$i"
done
"$GPU" -m scripts.repeat_mca_teacher compare "$WORK/mca_teacher_det1" "$WORK/mca_teacher_det2" "$OUT/mca_teacher/deterministic_comparison.json"
```

같은 AMI EN2002a의 첫 120초에서 CPU attention 구현을 대조하려면 다음 명령을 사용한다. 108,000개 화자 활동 logit 중 비활성 슬롯에서 이진 판정 하나가 달랐고, 두 출력의 추정 화자 수와 실제 출력 구간은 같았다. 이 결과의 적용 범위는 측정한 120초다. [원 출력 비교](../../results/audit_16/beyond_domains/attention_120s.json)

```bash
bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.venv/lib/python3.11/site-packages "$GPU" \
    -m scripts.compare_beyond_attention "$OUT/beyond_domains/public_test.jsonl" "$OUT/pretrain/latest.pt" \
    "$OUT/beyond_domains/attention_120s.json"
```

DiCoW의 원 beam 5, 대상 화자 배치 2, CTC 가중치 0.2를 사용한 재실행은 RTX 5080의 VRAM 여유를 보존하는 상한에서 1.45 GiB의 CTC 상태를 할당하지 못했다. `stage dicow-release-compact`는 원래 선택한 토큰 수만큼 재귀 작업 배열을 할당하고 전체 어휘표를 복사하지 않고 선택한 토큰 위치를 갱신한다. 입력 마스크는 DiariZen v1의 원 batch 32 실행 결과다. `stage dicow-release-compact-score`는 16회의 결과가 모두 있을 때 실행한다. [원 예외](../../results/audit_16/dicow-release.log) · [CPU beam 상태 비교](../../scripts/check_dicow_ctc_storage.py)

MCA의 90초 공간 분석에서 메모리를 줄인 실험은 WPE의 매 반복에서 전체 주파수의 공통 전력 하한을 먼저 계산한다. 그다음 16개 주파수씩 원 시간 구간과 7개 채널을 사용해 같은 선형계와 cACGMM을 계산한다. 실행 명령은 위의 `scripts/replay_mca_whole_challenge.sh front`다. 이 계산의 동일성은 같은 입력의 마스크와 경계 결정을 비교해 확인한다. [원 90초 창의 자원 중단](../../results/audit_16/mca_full_front.log)

MagicData-RAMC의 공개 diarization recipe는 351개 녹음을 289개 학습, 19개 개발, 43개 시험으로 나눈다. 아래 명령은 보관된 원 아카이브의 목록으로 저자 분할 및 RTTM 생성 코드를 실행하고 시험 음원 43개를 추출한다. [저자 원 코드](https://github.com/MagicHub-io/MagicData-RAMC/blob/3f945d23f3707fd2a7972f6730ebc5053d5f15bb/sd/scripts/prepare_magicdata_180h.py)

```bash
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.prepare_magicdata_test data_external/magicdata_ramc \
  "$OUT/web/magicdata_ramc.json" "$OUT/web/magicdata_test.json"
bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.venv/lib/python3.11/site-packages "$GPU" \
  -m scripts.audit_beyond_count "$OUT/pretrain/latest.pt" "$OUT/beyond_domains/magicdata-flash" \
  --dataset magicdata-ramc --manifest data_external/magicdata_ramc/test_manifest.jsonl --memory-efficient-attention
```

## 11월 25일 추가 실행

아래 채점 환경은 시스템 site-packages를 상속하지 않는다. 고정된 60회의 ASR 출력을 읽고 전사 분자와 분모를 재계산한다. GPU 추론 자체의 재실행은 위의 GSS 및 ASR 단계에 있다.

```bash
/home/yereum/miniconda3/envs/own/bin/python -m venv "$WORK/score_env"
"$WORK/score_env/bin/python" -m pip install -r results/audit_16/confirm_20261125/score_env_requirements.txt
T=results/reproduction/track_a
env -u PYTHONPATH PYTHONNOUSERSITE=1 "$WORK/score_env/bin/python" -m scripts.reproduce_libricss_gss score \
    results/manifests/sessions.jsonl results/rebuild/spatial_paper_libricss "$T/gss_separation_receipts" \
    "$T/gss_gpu_corpus" --recognition-device cuda --output "$OUT/clean_gss.json"
"$PY" -m scripts.diagnose_libricss_attribution results/manifests/sessions.jsonl "$T/gss_gpu_corpus" \
    "$OUT/clean_gss.json" "$OUT/gss_attribution.json"
python3 -m scripts.verify_beyond_existence_order "$OUT/beyond_order.json" \
    results/audit_16/{beyond_pretrain,beyond_hybrid,vox_pretrain,vox_prior_hybrid,beyond_domains/aishell4-flash,beyond_domains/ami-sdm-flash,beyond_domains/ami-mix-flash}
python3 -m scripts.verify_spatex_samples results/audit_16/spatex_full/details \
    results/audit_16/spatex_gpu_repeat/details .runtime/audit16_spatex/audio "$OUT/spatex_samples.json"
```

MCA의 RTM 실험에서 분리기는 별도 학습된 NSD의 추정 확률을 사용한다. 아래 명령은 두 실장치의 기존 네 출력 분리기와 동일한 모델·수음·추정 등록 화자를 사용한다. `--adapted-device`를 추가하는 경우 기기별 KD 학생이 출력하는 diarization과 RTM 확률을 별도로 보관한다.

```bash
Q=results/metrics/baseline_qualification
for mic in mc_plaza_0 mc_rockfall_0; do
  dest="$OUT/mca_rtm/$mic"
  bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.venv-gpu/lib/python3.11/site-packages:.venv/lib/python3.11/site-packages \
    "$GPU" -m baselines.mca_dcf_ds.infer_four_stream --model-dir "$Q/mca_spatial_repair" --session MTG_32000 \
    --recording "$mic" --output "$dest" --acceptance "$Q/mca_acceptance/identity_stitched/transfer/summary.json" \
    --rtm-teacher .runtime/audit16_mca_teacher
  bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.venv-gpu/lib/python3.11/site-packages:.venv/lib/python3.11/site-packages \
    "$GPU" -m experiments.mca_rttm_words --inference-root "$dest" --checkpoint "$Q/mca_spatial_repair/selected.pt"
done
bash scripts/replay_nemo_latency.sh nsf-mhm "$OUT/nemo_latency" "$WORK/nemo_inputs"
```

NOTSOFAR MHM 재구성은 공식 240629 평가판의 80개 회의마다 제공된 모든 근접 마이크를 동일 이득으로 합성한다. 공식 MFA에는 160개 SC 장치 ID가 있다. 두 장치 주석이 회의 ID를 제외하고 모든 행에서 일치하고 근접 마이크들의 표본 수가 같은지 확인한 뒤 회의당 한 번만 채점한다. NVIDIA의 MHM 입력 목록과 혼합 이득은 미공개 조건으로 표시했다.

Beyond DER의 확장 실험은 1~8명당 8개씩 64개 장면을 원 EEND 생성기로 만들고 1,024회 로컬 사전학습을 수행한다. 입력 FLAC은 선택 순서를 고정한 뒤 필요할 때마다 원 OpenSLR 파일의 SHA-256과 대조한다. 아래 명령의 시험셋은 학습이나 체크포인트 선택에 사용하지 않는다.

```bash
bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.runtime/spatialnet_dependencies "$GPU" -u \
  -c 'import sys,runpy;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("baselines.beyond_der.simulated_pretraining",run_name="__main__")' \
  --scenes-per-count 8 --output "$WORK/beyond_64"
bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.venv/lib/python3.11/site-packages "$GPU" \
  -m baselines.beyond_der.pretrain_scenes --corpus "$WORK/beyond_64" --output "$WORK/beyond_64_pretrain" \
  --profile pilot --steps 1024 --global-batch 2 --save-every 64 --noam-scale 1 --seed 2026 --device cuda
bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.venv/lib/python3.11/site-packages "$GPU" \
  -m scripts.audit_beyond_count "$WORK/beyond_64_pretrain/latest.pt" "$OUT/beyond_64_vox" \
  --dataset voxconverse --manifest data_external/beyond_voxconverse/manifest.jsonl --memory-efficient-attention
```

## 별도 환경 검산과 두 가지 저자 추론 경로 대조

PhaseCoder는 시스템 site-packages 상속 없이 고정된 Flax/JAX 환경에서 31개 정적 녹음과 5개 이동 녹음을 각각 다시 실행한다. 아래 두 파일은 이전 실행과 바이트별로 비교할 수 있다.

```bash
python3.11 -m venv "$WORK/phase_clean"
"$WORK/phase_clean/bin/pip" install -r docs/reproduction/environments/phasecoder.txt
"$WORK/phase_clean/bin/pip" check
for route in scripts.replay_phasecoder_static evaluation.rebuild.phase_holdout; do
  bash scripts/run_rebuild_guarded.sh env JAX_PLATFORMS=cpu "$WORK/phase_clean/bin/python" \
    -m "$route" data_external/locata "$OUT/$route.json"
done
cmp "$OUT/scripts.replay_phasecoder_static.json" results/audit_16/confirm_20261125/phase_static.json
cmp "$OUT/evaluation.rebuild.phase_holdout.json" results/audit_16/phase.json
```

ArrayDPS 데모 5개×5회에는 원 샘플러가 반환한 기준 마이크 출력 50개가 있다. 출력 순열과 점수를 제곱 상관계수에서 독립적으로 계산한다. Beyond DER 확장 합성의 첫 반복에서는 원 샘플, 화자, 시각, 원음 선택 및 생성 계획을 대조한다.

```bash
OPENBLAS_NUM_THREADS=1 "$WORK/score_env/bin/python" -m scripts.verify_arraydps_trials \
  "$OUT/web/array_demo_render.json" "$OUT/array_demo_fresh" "$OUT/array_trials_independent.json"
python3 -m scripts.verify_beyond_synthesis_replay results/metrics/beyond_der_simulation_audit \
  "$WORK/beyond_64" "$OUT/beyond_generator_replay.json"
```

MCA의 7마이크 조건은 실제 기기에서 5 epoch 학습한 학생의 model.pt를 사용한다. 7개 채널에서 동일한 추정 화자와 시간 프레임이 대응하는지 검증한 후 활동 확률을 평균한다. 같은 분리기를 고정해 단일채널 확률을 썼을 때의 결과와 대조한다.

```bash
Q=results/metrics/baseline_qualification
MIC=mc_plaza_0
DST="$OUT/mca_student_fusion/$MIC"
bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.venv-gpu/lib/python3.11/site-packages:.venv/lib/python3.11/site-packages \
  "$GPU" -m baselines.mca_dcf_ds.infer_four_stream --model-dir "$Q/mca_spatial_repair" --session MTG_32000 \
  --recording "$MIC" --output "$DST" --acceptance "$Q/mca_acceptance/identity_stitched/transfer/summary.json" \
  --adapted-device "results/metrics/notsofar_device_adaptation/test/MTG_32000/$MIC/adapted" --fuse-adapted-channels
bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.venv-gpu/lib/python3.11/site-packages:.venv/lib/python3.11/site-packages \
  "$GPU" -m experiments.mca_rttm_words --inference-root "$DST" --checkpoint "$Q/mca_spatial_repair/selected.pt"
```

LS-EEND의 저자 코드에는 서로 다른 두 시험 경로가 있다. 실시간 예제는 첫 비음성 슬롯만 제거한다. 실제 데이터 학습 스크립트의 test_step은 종료 슬롯까지 제거하고 검증 데이터 로더의 프레임 경계를 사용한다. 이 두 변화를 분리해 같은 개발·시험 회의에서 추론과 DER 채점을 다시 실행한다. 기준 주석은 채점 단계에서만 읽는다.

```bash
for part in dev test; do
  bash scripts/run_rebuild_guarded.sh env CUDA_VISIBLE_DEVICES= \
    PYTHONPATH="$WORK/lsdeps:.runtime/ls_eend:.runtime/dicow_scoring:.venv/lib/python3.11/site-packages" \
    "$GPU" -u -m scripts.replay_ls_eend_paper_test "$part" "$WORK/ls_$part" "$OUT/ls_$part/scores.json" \
    "$WORK/ls_paper_$part" "$OUT/ls_paper_$part.json"
done
```

다음 명령은 두 빔포머의 전체 파형, SpatialNet 저자 발췌 10개, MCA의 단일 장치, PhaseCoder의 정적 평가 명단, PATSE의 전체 훈련창을 검산한다. 독립 결과 파일에는 새 경로를 지정한다.

```bash
"$PY" -m scripts.compare_libricss_beamformers "$MF" "$ACT" .runtime/repro16_gss_corpus "$WORK/switching" "$OUT/gss_beamformer_comparison.json"
PYTHONPATH=.runtime/spatialnet_dependencies "$GPU" -m scripts.compare_spatialnet_author_streams .runtime/audit16_spatial_train/milestone_10110.json "$OUT/spatialnet_published_streams.json"
"$PY" -m scripts.compare_mca_device "$Q/mca_spatial_repair/MTG_32000" "$OUT/mca_rtm/mc_plaza_0" "$OUT/mca_rtm_plaza_comparison.json"
JAX_PLATFORMS=cpu "$WORK/phase_clean/bin/python" -m scripts.replay_phasecoder_static data_external/locata "$OUT/phase_again.json" --roster-diagnostic-output "$OUT/phase_roster_bounds.json"
"$PY" -m scripts.check_patse_training_windows data_external/patse_simulation results/metrics/patse_full_dialogue_recovery/room_history.json "$OUT/patse_training_windows.json"
```

MOSS는 긴 AISHELL-4 녹음이 GPU 메모리 한도에서 실행되도록 Whisper의 독립 30초 입력 묶음 크기를 제한하는 별도 실행 조건을 제공한다. 음성 임베딩을 모두 연결한 뒤 저자 디코더에 회의 전체를 한 번에 전달한다. 아래 첫 명령이 원 경로와의 실제 텐서·생성 결과 차이를 기록한다.

```bash
bash scripts/run_rebuild_guarded.sh --gpu "$GPU" -m scripts.verify_moss_audio_chunks "$OUT/moss_audio_chunks.json"
bash scripts/run_rebuild_guarded.sh --gpu "$GPU" -m evaluation.rebuild.aishell_long data_external/aishell4 "$OUT/moss_chunked" --channel mean --author-inference --audio-chunk-batch 2
```

## DOVER-Lap 입력계와 학습 자료

원 2020년 Kaldi fork에서 x-vector 생성기를 먼저 실행한다. 3.8 wheel은 저자가 배포한 바이너리다. 아래에서 `FRONT`는 16회의의 `xvectors`와 `cossim`가 모두 있는 디렉터리다.

```bash
PAPER=.runtime/repro16_sources/dover_paper
FRONT=.runtime/audit16_dover_front
RPN=.runtime/repro16_sources/rpnsd
SCENV="$WORK/dover_overlap_env"
conda create -y -p "$SCENV" --override-channels -c conda-forge python=3.8 pip
"$SCENV/bin/python" -m pip install pip==24.0
"$SCENV/bin/python" -m pip install -r results/audit_16/confirm_20261125/dover_overlap_freeze.txt
"$SCENV/bin/python" -m pip check
PYTHONPATH=.runtime/ls_eend:.runtime/dicow_scoring:.venv/lib/python3.11/site-packages "$GPU" -m scripts.replay_dover_overlap masks "$OUT/ls_paper_test.json" "$WORK/ls_paper_test/paper_features" "$OUT/dover_overlap_estimates.rttm"
bash scripts/run_rebuild_guarded.sh "$SCENV/bin/python" -u -m scripts.replay_dover_overlap cluster "$FRONT" "$OUT/ls_paper_test.json" "$OUT/dover_overlap_estimates.rttm" "$OUT/dover_overlap"
for mode in single estimated; do
  env PYTHONHASHSEED=17 .runtime/repro16_dover_old/bin/python "$PAPER/run.py" -i "$PAPER/egs/ami/rttm_test_rpn" "$OUT/dover_overlap/$mode.rttm" "$PAPER/egs/ami/rttm_test_vb" -o "$OUT/dover_overlap/fusion_$mode.rttm" > "$OUT/dover_overlap/fusion_$mode.log"
  "$PY" vendor/dscore/score.py -r "$PAPER/egs/ami/ref_rttm_test" -s "$OUT/dover_overlap/$mode.rttm" --collar 0 --n_digits 5 > "$OUT/dover_overlap/$mode.log"
  "$PY" vendor/dscore/score.py -r "$PAPER/egs/ami/ref_rttm_test" -s "$OUT/dover_overlap/fusion_$mode.rttm" --collar 0 --n_digits 5 > "$OUT/dover_overlap/fusion_${mode}_score.log"
done
"$PY" vendor/dscore/score.py -r "$PAPER/egs/ami/ref_rttm_test" -s "$PAPER/egs/ami/rttm_test_sc" --collar 0 --n_digits 5 > "$OUT/dover_overlap/author_sc_score.log"
"$PY" -m scripts.replay_dover_overlap compare "$PAPER" .runtime/repro16_dover_old/perl5 "$OUT/dover_overlap"
"$GPU" -m scripts.acquire_dover_rpn_initialization "$RPN" checkpoints/rpnsd_pretrain/modelbest.pth.tar "$OUT/dover_rpn_weights.json"
git -C .runtime/repro16_sources/kaldi_overlap sparse-checkout add egs/ami/s5b/local egs/ami/s5/local
"$PY" -m scripts.prepare_dover_original_ami .runtime/repro16_sources/kaldi_overlap/egs/ami/s5c "$PAPER/egs/ami/ref_rttm_test" data_external/dover_ami_training "$OUT/dover_original_ami" --audio
```

PATSE의 전체 대화 손실 실험은 고정된 71방 체크포인트에서 시작한다. 재구성한 학습 발화 전체를 목표 화자별로 사용하고 개발 1방을 학습 전후에 측정한다. SpatialNet은 10,110 업데이트의 기존 optimizer와 검증 epoch 가중치를 복구한 후 최대 8분씩 GPU를 사용하고 원래 trainer의 종료 핸들러로 저장한다. 제시한 시간은 장치 공유를 위한 실행 단위다.

```bash
bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.runtime/spatialnet_dependencies "$GPU" -u -c 'import sys,runpy;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("scripts.train_patse_dialogue_loss",run_name="__main__")' results/metrics/patse_full_dialogue_recovery "$WORK/patse_dialogue/first_room.pt" "$OUT/patse_dialogue_loss.json"
bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.runtime/spatialnet_dependencies "$GPU" -u -c 'import sys,runpy;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("scripts.continue_spatialnet_full",run_name="__main__")' .runtime/audit16_spatial_train --minutes 8
```

16종 실측 CSV는 이번 감사에 고정한 증거 파일에서 수치를 읽는다. 현재 판정 원장을 다시 생성한 다음 CSV를 출력한다. 측정 지표나 코호트가 다르면 차이 열이 비어 있다. `independently_verified_condition`에는 동일한 공식 시험 조건을 두 설치에서 검증한 경우에만 사용 가능한 조건이 명시된다. 모델 전체의 등급은 `grade` 열에서 확인한다.

```bash
"$PY" -m scripts.verify_reproduction_release "$OUT/grades.json"
"$PY" -m scripts.export_reproduction_scores "$OUT/grades.json" "$OUT/measured_conditions.csv"
```

DOVER의 원 AMI WAV와 대조한 고정 미러에서 학습 음원을 받고, 각 회의의 40차 MFCC와 silence/single/overlap 목표를 생성한다. 원 Kaldi 학습의 8→12 작업은 GPU 하나에서 순차 실행하며 native iteration 경계에 체크포인트를 쓴다.

```bash
RECIPE=.runtime/repro16_sources/kaldi_overlap/egs/ami/s5c
DATA=data_external/dover_ami_training
ANN="$OUT/dover_original_ami"
DETECTOR=.runtime/audit16_dover_detector
"$PY" -m scripts.acquire_dover_ami_mirror "$DATA" "$ANN"
bash scripts/run_rebuild_guarded.sh "$PY" -u -m scripts.prepare_dover_overlap_training "$RECIPE" .kaldi/bin .runtime/audit16_dover_overlap_env/bin/python "$DATA/train_audio_mirror" "$ANN" "$DETECTOR" "$ANN/training_features.json"
conda create -y -p "$PWD/.runtime/audit16_kaldi_gpu" --override-channels -c conda-forge 'kaldi=5.5.1172=cuda129h1c2ad95_5'
bash scripts/train_dover_overlap_kaldi.sh "$RECIPE" "$DETECTOR" .runtime/audit16_kaldi_gpu .runtime/audit16_dover_overlap_env "$ANN/training_features.json"
```

SPATEX의 원 1,500개 장면 검산과 추가 9·10채널 평가를 실행한다. 2초 PCM16 음원, 기준 마이크, 알려진 방향 및 원 신경망을 사용한다. 독립적인 9·10채널 파형 비교에는 먼저 두 공개 CLI 출력을 저장한다.

```bash
python3 -m scripts.verify_spatex_samples results/audit_16/spatex_full/details results/audit_16/spatex_gpu_repeat/details .runtime/audit16_spatex/audio "$OUT/spatex_all_repeats.json"
AUDIO=.runtime/audit16_spatex_extrapolation
EX="$OUT/spatex_extrapolation"
bash scripts/replay_spatex_extrapolation.sh .runtime/audit16_spatex/source ../acoustic*/data/LibriSpeech "$AUDIO" "$EX"
for n in 9 10; do
  d="$AUDIO/seg_2s/matched_${n}mic"
  az=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["azim_deg"])' "$d/meta/000000.json")
  bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.runtime/spatex .venv-gpu/bin/python -m baselines.spatex.run --mixture "$d/mixture/000000.wav" --geometry "$d/meta/000000.json" --azimuth "$az" --output "$AUDIO/cli_${n}.wav"
done
bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.runtime/spatex .venv-gpu/bin/python -m scripts.check_spatex_extrapolation_cli vendor/spatex "$AUDIO" "$EX/cli_comparison.json"
```

1.6.2 전사자 구간의 출처를 시험 전체에서 검증한 뒤 해당 규칙을 훈련에 적용한다. 아래 절차는 앞선 1.6.1 후보와 원음을 공유해 MFCC를 재사용한다. 원 주석 ZIP의 SHA-256은 `b56e5babb2496b8795deeeda7e71178d7fbc9963f94276cf2a3f4b56ebbc9f9d`이다.

```bash
curl -fL --retry 3 https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip -o "$DATA/ami_manual_1.6.2.zip"
"$PY" -m scripts.compare_dover_transcriber_times "$DATA/ami_manual_1.6.2.zip" "$ANN/dataset.json" "$PAPER/egs/ami/ref_rttm_test" "$OUT/dover_nxt"
NEW=.runtime/audit16_dover_nxt_detector
bash scripts/run_rebuild_guarded.sh "$PY" -u -m scripts.prepare_dover_overlap_training "$RECIPE" .kaldi/bin .runtime/audit16_dover_overlap_env/bin/python "$DATA/train_audio_mirror" "$ANN" "$NEW" "$OUT/dover_nxt/training_features.json" --nxt-reference "$OUT/dover_nxt" --reuse-feature-work "$DETECTOR"
bash scripts/train_dover_overlap_kaldi.sh "$RECIPE" "$NEW" .runtime/audit16_kaldi_gpu .runtime/audit16_dover_overlap_env "$OUT/dover_nxt/training_features.json"
```

LibriWASN v2에서 저자가 사용한 4마이크 asnupb7, 4개 전화기, 녹음별 원 주석만 가져온다. 각 멤버의 ZIP CRC와 PCM을 검사한다. 두 방·두 배열 구성에 대해 60개씩 원 평가기를 실행하며 주석은 추론 종료 후 채점에만 읽는다. GSS는 완료된 원음·마스크·ASR 설정이 같은 녹음끼리 비교한다.

```bash
bash scripts/run_rebuild_guarded.sh "$PY" -u -m scripts.acquire_spatiospectral_libriwasn data_external/spatiospectral_libriwasn "$OUT/libriwasn"
python3 -u -m scripts.replay_libriwasn_conditions data_external/spatiospectral_libriwasn "$OUT/libriwasn_inference"
"$PY" -m scripts.compare_gss_asr_conditions results/manifests/sessions.jsonl "$OUT/gss_paired.json" --condition original .runtime/repro16_gss_corpus results/reproduction/track_a/gss_gpu_corpus --condition switching .runtime/audit16_switching results/audit_16/switching_asr --condition tf_switching .runtime/audit16_switching_tf results/audit_16/switching_tf_asr
```

동일 장치의 적응 학생, 훈련 예제 전체, GSS 집계를 각각 독립적으로 검산한다.

```bash
"$PY" -m scripts.compare_mca_device .runtime/repro16_mca_adapt/mc_plaza_0/MTG_32000 "$OUT/mca_student_fusion/mc_plaza_0" /tmp/mca_student_plaza_score.json
python3 -m scripts.verify_dover_training_examples .runtime/audit16_dover_nxt_detector "$OUT/dover_nxt/training_features.json" "$OUT/dover_nxt/egs.json"
python3 -m scripts.check_gss_aggregation "$OUT/clean_gss.json" "$OUT/gss_aggregation.json"
```

LibriWASN의 4채널 원음과 추정 RTTM으로 switching GSS를 실행한다. distributed 조건에서는 저자 코드와 같은 순서·마이크 극성·SRO 추정/보상을 적용한다. ASR은 배포 ESPnet 모델, 원 LibriCSS 전사를 공유하는 자료 제공자의 cpWER 규약을 사용한다. 다음 두 명령은 각각 완료된 입력부터 소비한다.

```bash
for stage in gss asr; do
    python3 -u -m scripts.replay_libriwasn_transcription "$stage" data_external/spatiospectral_libriwasn "$OUT/libriwasn_inference" .runtime/audit16_libriwasn_gss "$OUT/libriwasn_asr" >"$OUT/libriwasn_${stage}_runner.log" 2>&1 &
done
wait
python3 -m scripts.replay_libriwasn_transcription score data_external/spatiospectral_libriwasn "$OUT/libriwasn_inference" .runtime/audit16_libriwasn_gss "$OUT/libriwasn_asr"
```

SPATEX의 추가 2,000장면 전체에 대해 CPU 독립 재실행은 생성 때 고정한 8,000개 파일 해시를 먼저 확인한다.

```bash
for geometry in matched unmatched; do
    for channels in 9 10; do
        bash scripts/run_rebuild_guarded.sh env MPLBACKEND=Agg PYTHONPATH=.runtime/audit16_spatex/source:.runtime/spatex .venv-gpu/bin/python -m scripts.replay_spatex_extrapolation score .runtime/audit16_spatex/source ../acoustic*/data/LibriSpeech .runtime/audit16_spatex_extrapolation "$OUT/spatex_cpu_extrapolation" --geometry "$geometry" --channels "$channels" --device cpu --batch 2 --input-manifests "$OUT/spatex_extrapolation"
    done
done
```

LibriWASN의 실제 겹침 구간 채점은 WAV 길이를 명시하고, 동일한 세 파일에 짧은 회의 ID를 할당한다. 개별 회의의 부분 실행은 전체 평가를 의미하지 않는다.

```bash
"$PY" -m scripts.score_libriwasn_diarization data_external/spatiospectral_libriwasn "$OUT/libriwasn_inference/200/compact" "$OUT/libriwasn_200_compact" --complete
```

DOVER RPN에 사용하는 AMI 원 강제 정렬 단어, RPNSD 10초 구간, 전방·역전파 연산을 다음과 같이 준비한다. RPNSD 커밋은 `031377388cb498c0dee080a76bd588a9ee8b39e0`, 원 Faster R-CNN 커밋은 `f9d984d27b48a067b29792932bcb5321a39c1f09`다. 배포 체크포인트는 SHA-256 `568522bb9663f86a847516e5bcf3f133b63f236bedac6bd0edea690f1c849dc4`로 검사한다. 소스 코드의 단일 화자 축 Tensor.index 호출을 현재 PyTorch의 같은 유형 인덱싱으로 옮겼다. 원 ROIAlign C 커널은 CC로 직접 빌드한다.

```bash
RPN=.runtime/repro16_sources/rpnsd
RCNN=.runtime/repro16_sources/faster_rcnn_rpn
WORK=.runtime/audit16_dover_rpn_ami
PROOF="$OUT/dover_rpn_train"
PRETRAIN=checkpoints/rpnsd_pretrain/modelbest.pth.tar
git clone https://github.com/HuangZiliAndy/RPNSD "$RPN"
git -C "$RPN" checkout 031377388cb498c0dee080a76bd588a9ee8b39e0
git clone https://github.com/jwyang/faster-rcnn.pytorch "$RCNN"
git -C "$RCNN" checkout f9d984d27b48a067b29792932bcb5321a39c1f09
.venv-gpu/bin/python -m pip install --no-deps --target .runtime/audit16_rpnsd_deps opencv-python-headless==4.11.0.86
SOXBIN="$PWD/.runtime/eend_sox/usr/bin"
SOXLIB="$PWD/.runtime/eend_sox/usr/lib/x86_64-linux-gnu"
RUN=(env PYTHONPATH=.runtime/audit16_rpnsd_deps PATH="$SOXBIN:$PATH" LD_LIBRARY_PATH="$SOXLIB")
bash scripts/run_rebuild_guarded.sh "${RUN[@]}" "$PY" -m scripts.prepare_dover_rpn_training "$RPN" data_external/dover_ami_training/ami_manual_1.6.2.zip "$OUT/dover_original_ami/dataset.json" data_external/dover_ami_training/train_audio_mirror "$WORK" "$PROOF"
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.verify_dover_rpn_chunks "$WORK" "$PROOF"
TRAIN=(-m scripts.train_dover_rpn_adaptation "$RPN" "$RCNN" "$PRETRAIN" "$WORK/chunks" "$PROOF")
for i in 1 2; do
    bash scripts/run_rebuild_guarded.sh "${RUN[@]}" .venv-gpu/bin/python "${TRAIN[@]}" "$WORK/split2" --device cpu --batch 1 --steps 2 --updates-per-run 1
done
bash scripts/run_rebuild_guarded.sh "${RUN[@]}" .venv-gpu/bin/python "${TRAIN[@]}" "$WORK/whole2" --device cpu --batch 1 --steps 2
bash scripts/run_rebuild_guarded.sh .venv-gpu/bin/python -m scripts.check_dover_rpn_resume "$WORK/whole2" "$WORK/split2" "$PROOF/resume.json"
while [[ ! -f "$WORK/paper_batch/updates_36620_36630.json" ]]; do
    bash scripts/run_rebuild_guarded.sh --gpu "${RUN[@]}" .venv-gpu/bin/python scripts/capped_torch.py "${TRAIN[@]}" "$WORK/paper_batch" --device cuda --batch 8 --steps 36630 --updates-per-run 10 || break
done
EVAL=(-m scripts.replay_dover_rpn_ami "$RPN" "$RCNN" "$WORK/whole2/adapted.pth" data_external/ami_ihm .runtime/repro16_sources/dover_paper/egs/ami/ref_rttm_test)
bash scripts/run_rebuild_guarded.sh "${RUN[@]}" .venv-gpu/bin/python "${EVAL[@]}" "$WORK/tiles_native" --verify-tiles
bash scripts/run_rebuild_guarded.sh "${RUN[@]}" .venv-gpu/bin/python "${EVAL[@]}" "$WORK/ami16_native"
```

37,000회에 가까운 적응 일정은 RPNSD가 CALLHOME에 공개한 10 epoch를 AMI에 적용한 로컬 복원 조건이다. 첫 전체 시험은 두 번의 업데이트로 고정한 모델에서 실행한다. K-means 화자 수와 SAD의 합집합은 DOVER 논문에 명시된 oracle이며, 모델의 영역 제안이 끝난 뒤에만 사용한다.

SpatialNet 표 VII의 두 ASR 출력은 LibriCSS가 지정한 발화별 최소 오류 방식으로 채점한다. 아래 정렬은 양쪽의 문자열을 독립적으로 Kaldi에 넣고 전체 오류 수와 로컬 에너지 선택 결과를 따로 기록한다. Large 학습은 보존한 8-update 모델·Adam 상태의 별도 디렉터리에서 8분씩 진행한다.

```bash
B=results/metrics/final_implementation_audit
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.verify_spatialnet_table_vii results/metrics/libricss_original_asr_test/inputs.jsonl "$B/spatialnet" "$B/spatial_test.json" "$OUT/spatialnet.json" .runtime/audit16_kaldi_gpu/bin/align-text "$OUT/spatialnet_table_vii"
bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.runtime/spatialnet_dependencies "$GPU" -u -c 'import sys,runpy;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("scripts.continue_spatialnet_full",run_name="__main__")' .runtime/audit16_spatial_large --size large --initialize-from results/metrics/spatialnet_large_full_source --minutes 8
```

PATSE의 별도 전체 대화 학습은 71방 역사적 체크포인트에서 시작해 훈련 3,000방을 원 명단 순서대로 한 번씩 사용한다. 한 번의 명령은 두 방을 처리한다. 같은 명령을 반복하면 저장된 Adam·난수 상태에서 재개한다. 첫 개발 방을 고정해 전후 손실을 측정한다. 테스트 발화는 이 경로에 없다.

```bash
bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.runtime/spatialnet_dependencies "$GPU" -u -c 'import sys,runpy;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("scripts.train_patse_dialogue_loss",run_name="__main__")' results/metrics/patse_full_dialogue_recovery .runtime/audit16_patse_dialogue_pass/latest.pt "$OUT/patse_dialogue_pass" --strict-determinism --resumable-pass --train-rooms 2
```

SPATEX는 9채널만 완료한 상태에서 공개값 차이를 출력하지 않는다. 동일 배치의 10채널 결과가 있으면 1,000개 장면의 평가로 확장한다. `--repeat "$OUT/spatex_cpu_extrapolation"`을 추가하면 CPU 재실행과 원음별로 비교한다.

```bash
EX="$OUT/spatex_extrapolation"
python3 -m scripts.score_spatex_extrapolation "$EX" "$EX" "$EX/matched_9mic_verified.json" --geometry matched --channels 9
for geometry in matched unmatched; do
    python3 -m scripts.score_spatex_extrapolation "$EX" "$EX" "$EX/${geometry}_balanced.json" --geometry "$geometry"
done
```

LibriCSS 원음에서 회의별 고주파 대역 에너지가 가장 낮은 화자를 식별하고, 이미 확정한 ASR 전사에서 이 화자에게 귀속되는 오류 수를 구한다. 각 회의에서 가능한 모든 최소비용 화자 순열에 대해 해당 오류 수의 최솟값과 최댓값을 계산한다. 참조 화자 ID는 이 사후 분석에만 사용한다.

```bash
bash scripts/run_rebuild_guarded.sh "$PY" -m evaluation.rebuild.libricss_bandwidth results/manifests/sessions.jsonl results/rebuild/spatial_paper_libricss "$OUT/libricss_bandwidth_full.json" --complete
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.attribute_libricss_word_errors results/manifests/sessions.jsonl "$OUT/libricss_bandwidth_full.json" results/reproduction/track_a/gss_gpu_corpus "$OUT/clean_gss.json" "$OUT/libricss_bandwidth_cpwer.json"
```

Dixtral의 공개 커밋별 원 주석과 ISCA 표 1을 대조한다. 이 명령은 전체 공개 명단을 사용하며 구버전 파일의 Git blob과 다운로드한 내용의 SHA-256을 검증한다.

```bash
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.check_dixtral_annotation_history .runtime/audit16_dixtral_annotation data_external/nsf_qa/eval_qa_flat.json "$OUT/dixtral_annotation_history.json"
```

AMI에서 저자 VB·SC 입력을 고정하고 로컬 RPN으로 교체한 뒤 논문 당시 DOVER로 다시 결합한다. 네 회의 진단은 아래 첫 명령으로 실행한다. `--meetings`를 생략하면 입력과 출력에 16회의를 모두 요구한다.

```bash
W=.runtime/audit16_dover_rpn_ami
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.compare_dover_rpn_systems .runtime/repro16_sources/dover_paper .runtime/repro16_dover_old/bin/python "$W/ami16_native" "$W/whole2/adapted.pth" "$OUT/dover_rpn_first4" --meetings EN2002a EN2002b EN2002c EN2002d
bash scripts/repeat_dicow_release.sh "$OUT/dicow_release_alt" ../../motivation_exp/runs/20261105_adversarial/.venv/bin/python
```

DiCoW의 두 번째 환경은 마스크가 바뀐 두 회의를 먼저 디코딩한 뒤, 나머지 14개를 역순으로 처리한다. 전체 점수는 동일한 EMMA 참조와 5초 tcpWER로 계산한다.

Beyond DER 1,024회 사전학습을 마친 뒤 원 WAV, 실제 구간, 매 업데이트의 입력 추첨과 화자 ID를 다시 계산한다. 완성 체크포인트 안의 모든 Adam 상태에서 마지막 step을 확인한다.

```bash
bash scripts/run_rebuild_guarded.sh "$GPU" -m scripts.verify_beyond_crop_schedule .runtime/audit16_beyond_64 .runtime/audit16_beyond_64_pretrain "$OUT/beyond_1024_crops.json"
```

MCA의 160기기 추론을 메모리 절약 로더로 재개하려면 먼저 기존과 동일한 공식 Whisper에서 12구간의 단어·시각을 다시 비교한다. 원 코드가 저장한 기존 구간은 WAV와 코드 해시를 대조한다. 예시의 첫 경로는 기존 12구간이 있는 실행 경로다. 별도 디렉터리에 단일채널 학생 및 7채널 결합 학생 결과를 저장한다.

```bash
bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.venv-gpu/lib/python3.11/site-packages:.venv/lib/python3.11/site-packages "$GPU" -u -m scripts.mca_whisper_loader .runtime/audit16_mca_complete/recognition_fused/MTG_32000/mc_plaza_0 "$OUT/mca_loader"
bash scripts/replay_mca_whole_challenge.sh recognize results/audit_16/mca_roster .runtime/audit16_mca_complete "$OUT/mca_complete" .runtime/audit16_mca_teacher --loader-proof "$OUT/mca_loader/verified.json"
bash scripts/replay_mca_whole_challenge.sh recognize results/audit_16/mca_roster .runtime/audit16_mca_complete "$OUT/mca_complete_fused" .runtime/audit16_mca_teacher --loader-proof "$OUT/mca_loader/verified.json" --fuse-adapted-channels
```

PhaseCoder는 80개 공식 RSL 시험 WAV 원 바이트를 각 SHA-256으로 확인한다. 별도 Flax 환경에서 매 녹음의 세 헤드와 임베딩을 선행 결과와 대조하고, 두 이득 조건과 같은 VAD에서 프레임별 결과를 다시 생성한다.

```bash
bash scripts/run_rebuild_guarded.sh env JAX_PLATFORMS=cpu .runtime/audit16_phase_clean_20261125/bin/python -u -m scripts.repeat_phasecoder_rsl .runtime/fresh_phase_rsl_80 "$OUT/phase_rsl_80.json"
```

동일한 RSL 추론 출력에서 사전 등록한 두 프레임 판정과 두 집계를 독립 구현으로 계산한다. 기존 방식은 저장한 전체 점수를 1e−12 이내로 복원해야 한다.

```bash
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.rescore_phasecoder_rsl .runtime/fresh_phase_rsl_80 "$OUT/phase_rsl_80.json" "$OUT/phase_rsl_reducers.json"
```

DiCoW의 최종 BF16 입력을 마스크별 16 kHz 점유 샘플에서 독립적으로 계산한다. 공개 preprocessor의 30초 padding과 네 채널의 20ms 격자를 그대로 쓴다.

```bash
bash scripts/run_rebuild_guarded.sh ../../motivation_exp/runs/20261105_adversarial/.venv/bin/python -m scripts.compare_dicow_conditioning docs/rebuild/ami_sdm.json results/audit_16/diarizen-v1 results/audit_16/diarizen-v1-release checkpoints/dicow_v3_3_turbo "$OUT/dicow_conditioning.json"
```

PATSE 영어 TEIDAN 01–05에 해당하는 후보 파일을 코퍼스 원 논문의 표 2와 PATSE 출판본에서 검산한다. IPU는 발화 간 쉼을 기준으로 정의한 주석 단위다.

```bash
curl -fsSL 'https://arxiv.org/html/2609.00802v1' -o "$WORK/teidan.html"
curl -fsSL 'https://sap.ist.i.kyoto-u.ac.jp/lab/bib/intl/WAN-INTERSP26.pdf' -o "$WORK/patse.pdf"
"$PY" -m scripts.check_patse_teidan_roster "$WORK/teidan.html" "$WORK/patse.pdf" "$OUT/patse_teidan_roster.json"
```

Beyond DER는 3 GiB 서비스 상한 안에서 NOTSOFAR 등록 녹음 129개(최대 480초)를 역순으로 추론할 수 있다. 8개씩 처리한 뒤 원 입력·가중치·난수·출력을 검증하고, 전수 완료 후 원래 순서로 정렬해 NIST md-eval과 독립 채점을 대조한다. 이 코호트의 성능은 논문의 pooled 5–8인 점수와 단위가 다르다.

```bash
bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.venv/lib/python3.11/site-packages "$GPU" -u -m scripts.replay_beyond_short .runtime/audit16_beyond_64_pretrain/latest.pt "$OUT/beyond_64_nsf_reverse"
```

아래는 별도로 설치한 CPU PyTorch에서 NOTSOFAR 전수를 검증하고, 원 논문 표와 원 입력의 집계를 확인하는 명령이다. 출력 디렉터리는 새 경로를 사용한다.

```bash
CLEAN="$WORK/beyond_cpu_clean"
"$PY" -m venv "$CLEAN"
"$CLEAN/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.5.1+cpu' 'torchaudio==2.5.1+cpu'
"$CLEAN/bin/python" -m pip install -r results/audit_16/confirm_20261125/beyond_cpu_requirements.txt
"$CLEAN/bin/python" -m pip check
bash scripts/run_rebuild_guarded.sh "$CLEAN/bin/python" -u -m scripts.replay_beyond_short .runtime/audit16_beyond_64_pretrain/latest.pt "$OUT/beyond_clean"
"$CLEAN/bin/python" -m scripts.compare_beyond_environments "$OUT/beyond_64_nsf_reverse" "$OUT/beyond_clean" "$OUT/beyond_environment_comparison.json"
"$PY" -m scripts.prepare_beyond_joint_domains .runtime/repro16_sources/ami_diarization_history "$OUT/beyond_ami_vox"
"$PY" -m scripts.check_beyond_split_audio "$OUT/beyond_ami_vox/train_dev.jsonl" "$OUT/beyond_ami_vox/audio_identity.json"
bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.venv/lib/python3.11/site-packages "$GPU" -u -m baselines.beyond_der.train_cached --manifest "$OUT/beyond_ami_vox/train_dev.jsonl" --datasets ami-mix voxconverse --config baselines/beyond_der/train_config.json --output "$WORK/joint_alpha1" --initialize .runtime/audit16_beyond_64_pretrain/latest.pt --seed 2026 --threads 1 --stop-after-epoch 1
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.replay_dover_table1 .runtime/repro16_sources/dover_paper "$OUT/dover_table1_author" --perl-lib .runtime/repro16_dover_old/perl5
"$PY" -m scripts.check_patse_table2 results/audit_16/web/libri_replay_doa.json .runtime/audit16_web/patse_final.pdf "$OUT/patse_table2_weighting.json"
```

혼합 학습에서 등록한 단계는 α=1에서 150 epoch, 개발 DER 상위 10개 가중치 산술평균, 그 결과로 초기화한 α=2에서 150 epoch다. 이후 각 epoch는 같은 학습 출력에 `--resume --stop-after-epoch EPOCH`를 사용한다. 이 실험은 두 도메인, 로컬 사전학습, 녹음별 batch normalization을 사용한다.

NeMo의 AMI headset mix 세 지연 실험과 DOVER-Lap 원음 RPN 교체 후의 추가 채점에 사용한 명령은 다음과 같다. NeMo의 첫 실행은 배치 1이다. 별도의 배치 32 실행은 원 모델의 계산 배치를 유지하면서 특징 추출 시 `max_batch_dur=2500`을 주며, 전체 가중치·설정·출력과 성공 로그가 있어야 정량 비교가 가능하다.

```bash
"$PY" -m scripts.verify_nemotron_headset_latencies .runtime/audit16_nemo_inputs/ami-mhm results/audit_16/nemo_latency .runtime/audit16_web/nemo.pdf "$OUT/nemo_headset_3latencies.json"
bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.runtime/nemotron_nemo HF_HUB_OFFLINE=1 "${HOST[0]}.venv-nemo/bin/python" -m baselines.nemotron3_diarization.evaluate_nemo vendor/nemo_speech checkpoints/nemotron3_diarization/Nemotron-3-Diarization.nemo .runtime/audit16_nemo_inputs/ami-mhm/manifest.jsonl "$OUT/nemo_headset_batch32" --batch-size 32 --buffer 30.4 --max-batch-duration 2500
"$PY" -m evaluation.rebuild.nemo_native_score .runtime/audit16_nemo_inputs/ami-mhm/manifest.jsonl "$OUT/nemo_headset_batch32" "$OUT/nemo_headset_batch32/score.json" --expected 16 --input-roster .runtime/audit16_nemo_inputs/ami-mhm/input_receipt.json
```
DOVER의 두 번 갱신 가중치와 같은 SC·VB를 두고 AMI 시험 16개 회의를 전수 비교한 명령이다. 결과 경로는 새 디렉터리를 사용한다.

```bash
W=.runtime/audit16_dover_rpn_ami
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.compare_dover_rpn_systems .runtime/repro16_sources/dover_paper .runtime/repro16_dover_old/bin/python "$W/ami16_native" "$W/whole2/adapted.pth" "$OUT/dover_rpn_full16"
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.replay_dover_table1 .runtime/repro16_sources/dover_paper "$OUT/dover_table1_local" --local "$OUT/dover_rpn_full16" --perl-lib .runtime/repro16_dover_old/perl5
```

LS-EEND 2025년 논문 시점의 PyTorch·디코더와 2026년 스트리밍 릴리스를 같은 파형에서 대조한 명령이다. 첫 릴리스는 원 체크포인트 텐서 키를 그대로 사용한다. 별도의 2026년 결과에는 디코더 키 이름 변환이 필요하다.

```bash
H=.runtime/audit16_ls_history
E=.runtime/audit16_ls_paper_env
git clone --filter=blob:none --no-checkout https://github.com/Audio-WestlakeU/FS-EEND.git "$H"
git -C "$H" sparse-checkout set LS-EEND
git -C "$H" checkout --detach bd71ab5197eb584552ea05c99d2a3e4fc902f079
"$PY" -m venv "$E"
"$E/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==1.13.0+cpu'
"$E/bin/python" -m pip install -r results/audit_16/confirm_20261125/ls_paper_requirements.txt
for part in test dev; do
  bash scripts/run_rebuild_guarded.sh env PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg CUDA_VISIBLE_DEVICES= "$E/bin/python" -u -m scripts.replay_ls_eend_paper_test "$part" ".runtime/audit16_ls_$part" "results/audit_16/ls_$part/scores.json" "$WORK/ls_2025_$part" "$OUT/ls_2025_$part.json" --paper-repo "$H" --compare-run "results/audit_16/confirm_20261125/ls_paper_$part.json" --compare-hyp ".runtime/audit16_ls_paper_$part/paper_features"
done
bash scripts/run_rebuild_guarded.sh env PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg "$E/bin/python" -m scripts.replay_ls_eend_domains "$H" data_external/dihard_ldc_samples "$OUT/ls_2025_domains"
```

MagicData-RAMC 시험 전용 재배포본의 전송 해시와 원본 멤버별 해시를 따로 검증한다. 원본 전체 아카이브를 사용하는 위 명령과 다른 경로에 기록한다. 시험 전사에는 출판자의 이벤트 라벨도 그대로 포함한다.

```bash
D=data_external/magicdata_ramc/test_transport
mkdir -p "$D"
curl -fL --retry 4 --continue-at - -o "$D/test.tar.gz" 'https://huggingface.co/datasets/EaseZh/magicdata_ramc/resolve/79d508c3c3de40a0db55135f78113a7dfe6066d2/test.tar.gz?download=true'
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.prepare_ramc_test_transport "$D/test.tar.gz" results/metrics/ramc_official_member_identity/complete.json "$D/paper_test" "$OUT/ramc_test_transport.json"
bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.venv/lib/python3.11/site-packages "$GPU" -u -m scripts.audit_beyond_count .runtime/audit16_beyond_64_pretrain/latest.pt "$OUT/beyond_ramc_1024" --dataset magicdata-ramc --manifest "$D/paper_test/test_manifest.jsonl" --memory-efficient-attention
```

DOVER 제안과 후처리의 환경 영향을 분리할 때는 각 독립 추론 결과의 전체 회의 명단과 파일 해시를 확인한 뒤 같은 두 입력을 각 설치에서 처리한다. 두 회의 진단을 재현하려면 `replay` 호출에 `--meetings EN2002a EN2002b`를 추가한다.

```bash
R=.runtime/repro16_sources
W=.runtime/audit16_dover_rpn_ami
for label in native clean; do
  if [[ $label == native ]]; then py=.venv-gpu/bin/python; rpndeps=.runtime/audit16_rpnsd_deps; else py=.runtime/audit16_rpn_cpu_clean/bin/python; rpndeps=; fi
  bash scripts/run_rebuild_guarded.sh env PYTHONPATH="$rpndeps" "$py" -m scripts.cross_dover_rpn_postprocess replay "$R/rpnsd" "$R/faster_rcnn_rpn" "$R/dover_paper/egs/ami/ref_rttm_test" "$W/ami16_native" "$W/ami16_clean" "$OUT/dover_cross_$label" --environment "$label"
done
bash scripts/run_rebuild_guarded.sh .runtime/audit16_rpn_cpu_clean/bin/python -m scripts.cross_dover_rpn_postprocess compare "$OUT/dover_cross_native" "$OUT/dover_cross_clean" "$OUT/dover_cross.json"
```

PATSE는 동일한 첫 대화의 4개 배치에서 방향 조건과 분리기 가중치를 개별 추적한다. 첫 명령은 보존한 36개 파형의 해시·ASR 입력·개발 선택을 확인하고 다시 채점한다. 이어지는 두 명령은 77방 가중치로 경험 위상 파형 12개를 새로 생성하고 같은 77방 기하 위상 파형 12개까지 합쳐 동일 CPU float32 Whisper로 인식한다. 실험 전사와 논문 전체 시험 WER의 분모는 다르다.

```bash
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.replay_patse_steering_control score "$OUT/patse_steering_original"
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.replay_patse_steering_control extract .runtime/audit16_patse_77_empirical
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.replay_patse_steering_control score "$OUT/patse_steering_77" --controlled-waves .runtime/audit16_patse_77_empirical
```

AMI 시험의 16개 headset mix를 별도의 원 WAV 배포판에서 확보해 로컬 FLAC의 모든 PCM 샘플과 비교한다. RAMC의 두 환경에서는 공식 시험 입력을 반대 순서로 적용해 각각 NIST와 대조한다. CPU 설치에 들어간 정확한 패키지는 `beyond_cpu_requirements.txt`에 있다.

```bash
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.verify_ami_headset_transport docs/rebuild/ami_ihm.json "$OUT/ami_headset_pcm.json"
M=data_external/magicdata_ramc/test_transport/paper_test/test_manifest.jsonl
E=.runtime/audit16_beyond_cpu_clean/bin/python
bash scripts/run_rebuild_guarded.sh env PYTHONHASHSEED=23 MALLOC_ARENA_MAX=2 "$E" -m scripts.audit_beyond_count .runtime/audit16_beyond_64_pretrain/latest.pt "$OUT/beyond_ramc_clean_isolated" --dataset magicdata-ramc --manifest "$M" --memory-efficient-attention --reverse --isolate-recordings
bash scripts/run_rebuild_guarded.sh "$E" -m scripts.verify_beyond_native "$M" "$OUT/beyond_ramc_clean_isolated" --dataset magicdata-ramc
bash scripts/run_rebuild_guarded.sh "$E" -m scripts.compare_beyond_environments "$OUT/beyond_ramc_1024" "$OUT/beyond_ramc_clean_isolated" "$OUT/beyond_ramc_environments.json" --ramc-transport "$OUT/ramc_test_transport.json"
```

OpenSLR 123 원 전체 압축 파일은 15,470,673,657바이트와 등록 SHA-256을 검사한다. 출판자 디렉터리의 모든 TXT를 원 RTTM 생성기에 전달하며, 시험 43 WAV는 이미 검증한 사본을 재사용한다. 학습·개발 WAV는 원본에서 int16 샘플을 하나씩 대조한 FLAC으로 저장한다. 이어지는 명령은 세 도메인의 전체 원음이 학습·개발·시험 사이에 중복되는지 확인한다.

```bash
D=data_external/magicdata_ramc
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.acquire_magicdata_ramc "$D" "$OUT/ramc_original_archive.json" --workers 4
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.prepare_magicdata_test "$D" "$OUT/ramc_original_archive.json" "$OUT/ramc_all_partitions.json" --train-dev "$D/train_dev" --test-wavs "$D/test_transport/paper_test/wav"
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.prepare_beyond_joint_domains .runtime/repro16_sources/ami_diarization_history "$OUT/beyond_ami_vox_ramc" --ramc "$D/train_dev" --ramc-receipt "$OUT/ramc_all_partitions.json"
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.check_beyond_split_audio "$OUT/beyond_ami_vox_ramc/train_dev.jsonl" "$OUT/beyond_ami_vox_ramc/audio_identity.json" --ramc-test "$D/test_transport/paper_test/test_manifest.jsonl"
```

소스 클린 테스트는 Git에 기록된 LFS 포인터를 사용한다. 별도로 검증한 모델 가중치와 데이터 경로는 기존과 같이 연결한다. 완료한 16개 checkout에서 같은 613,056,028바이트 배포 묶음이 반복 저장된 것을 원본 SHA-256 및 각 Git revision의 포인터와 대조하고 9.135 GiB의 복사본을 회수했다. [파일별 기록](../../results/audit_16/confirm_20261125/clean_checkout_lfs_reclamation.json)

Spatio-spectral의 무음 분할 예외는 전사 결과와 상관없이 원 파형의 길이와 에너지 창으로 찾는다. 이 구간들을 생략한 경우까지 동일한 60개 회의와 단어 분모에서 재채점한다.

```bash
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.check_gss_pause_impact results/manifests/sessions.jsonl "$OUT/clean_gss.json" .runtime/repro16_gss_corpus results/reproduction/track_a/gss_gpu_corpus "$OUT/gss_pause_impact.json"
```

Community-1은 공식 파이프라인이 다채널 평균과 리샘플링을 처리한다. 로컬 명령과 원 파이프라인의 구간 출력을 같은 AISHELL-4 녹음에서 비교했다. 별도 전체 시험 명령은 AliMeeting의 원 첫 채널 또는 AISHELL-4의 원 8채널을 입력한다. AliMeeting의 주 참조는 원 TextGrid이며 AISHELL-4는 원 RTTM이다. 두 참조 해석을 모두 고정해 저장한다.

```bash
C=.runtime/repro16-community/bin/python
bash scripts/run_rebuild_guarded.sh env HF_HUB_OFFLINE=1 PYTHONHASHSEED=23 "$C" -m scripts.check_community_audio_input "${HOST[0]}models/community1" data_external/aishell4/test/wav/L_R003S01C02.flac "$OUT/community_multichannel.json"
bash scripts/run_rebuild_guarded.sh --gpu env HF_HUB_OFFLINE=1 PYTHONHASHSEED=23 "$C" -m baselines.pyannote_community1.run --write-rttm "${HOST[0]}models/community1" "$OUT/community_ali_far" .runtime/audit16_nemo_inputs/ali-far/*.flac
bash scripts/run_rebuild_guarded.sh "$C" -m scripts.score_community_corpora ali "$OUT/community_ali_far" "$OUT/community_ali_score.json"
bash scripts/run_rebuild_guarded.sh --gpu env HF_HUB_OFFLINE=1 PYTHONHASHSEED=23 "$C" -m baselines.pyannote_community1.run --write-rttm "${HOST[0]}models/community1" "$OUT/community_aishell" data_external/aishell4/test/wav/*.flac
bash scripts/run_rebuild_guarded.sh "$C" -m scripts.score_community_corpora aishell "$OUT/community_aishell" "$OUT/community_aishell_score.json"
```

RAMC 원 배포의 화자 명부와 세 TSV를 대조하고, 동일한 추정 구간을 원 참조 및 등록된 두 참가자의 참조로 각각 채점한다. 원 주석 3종 도메인의 학습은 누출 검사를 마친 뒤에만 실행한다.

```bash
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.check_ramc_participants "$D" "$OUT/ramc_original_archive.json" "$OUT/beyond_ramc_1024" "$OUT/ramc_participant_effect.json"
bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.venv/lib/python3.11/site-packages "$GPU" -u -m baselines.beyond_der.train_cached --manifest "$OUT/beyond_ami_vox_ramc/train_dev.jsonl" --datasets ami-mix voxconverse magicdata-ramc --config baselines/beyond_der/train_config.json --output "$WORK/joint_ramc_alpha1" --initialize .runtime/audit16_beyond_64_pretrain/latest.pt --seed 2026 --threads 1 --stop-after-epoch 1
```

AISHELL-4는 같은 출판자의 고정 파일 명단과 원본 대·중·소 회의실 묶음을 대조한다. 훈련 파일은 8채널 평균을 저장한 후 모든 표본을 다시 읽어 검사한다. 전체 묶음을 끝까지 읽은 실행에서만 학습 manifest를 발행한다.

```bash
D=data_external/aishell4_training
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.acquire_aishell4_training "$D" "$OUT/aishell4_training_roster.json" --references-only
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.verify_aishell4_downmix data_external/aishell4 "$OUT/aishell4_downmix.json"
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.acquire_aishell4_training "$D" "$OUT/aishell4_training_audio.json" --archives-at-once 2
```


PATSE의 첫 학습 방에서 결정적 CUDA 설정으로 두 학습 프로세스를 실행해 모델과 옵티마이저의 직렬화된 내용까지 대조한다.

```bash
for repeat in 1 2; do
  bash scripts/run_rebuild_guarded.sh --gpu env CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=.runtime/spatialnet_dependencies "$GPU" -u -c 'import sys,runpy;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("scripts.train_patse_dialogue_loss",run_name="__main__")' results/metrics/patse_full_dialogue_recovery ".runtime/audit16_patse_dialogue_loss/strict_${repeat}.pt" "$OUT/patse_strict_${repeat}.json" --strict-determinism
done
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.compare_patse_strict_checkpoints "$OUT/patse_strict_comparison.json" --checkpoints .runtime/audit16_patse_dialogue_loss/strict_{1,2}.pt --receipts "$OUT"/patse_strict_{1,2}.json
```

AISHELL-4 학습 녹음 191개의 원본 확인이 끝나면 네 도메인의 분할·입력 검사를 실행한다. AISHELL-4의 시험 20개에 대해서는 8채널 원음과 그 모노 평균을 모두 훈련 녹음과 대조한다. AISHELL-4에는 별도의 공개 개발 분할이 없어 학습에는 원 훈련 분할만 넣는다.

```bash
A=data_external/aishell4_training
D=data_external/magicdata_ramc
J="$OUT/beyond_ami_vox_ramc_aishell"
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.prepare_beyond_joint_domains .runtime/repro16_sources/ami_diarization_history "$J" --ramc "$D/train_dev" --ramc-receipt "$OUT/ramc_all_partitions.json" --aishell "$A/train.jsonl" --aishell-receipt "$OUT/aishell4_training_audio.json"
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.check_beyond_split_audio "$J/train_dev.jsonl" "$J/audio_identity.json" --ramc-test "$D/test_transport/paper_test/test_manifest.jsonl" --aishell-test "$OUT/aishell4_downmix.json"
```

VoxConverse 개발 41개는 원 저자 개발 자료에서 사전에 고정한 80:20 분할의 일부다. 같은 첫 epoch에서 두 사전학습 초기값을 대조하고, 별도 설치에서는 원음부터 다시 추론한다. 또 다른 훈련 실행은 같은 1,024-update 사전학습값으로 8개 녹음의 배치 통계를 동시에 계산한다. 별도 설치 추론 및 배치 통계 실험은 각 완료 로그와 점수가 있어야 결과가 된다.

```bash
D=data_external/beyond_voxconverse/manifest.jsonl
V=.runtime/audit16_beyond_64_vox_training
E=.runtime/audit16_beyond_cpu_clean/bin/python
Q="$OUT/beyond_vox_batch8"
bash scripts/run_rebuild_guarded.sh "$PY" -m scripts.compare_beyond_finetune_dev "$Q/serial_comparison.json" --folders .runtime/audit16_beyond_vox/alpha1 "$V/alpha1" --completions results/audit_16/pretrain/completion.json .runtime/audit16_beyond_64_pretrain/completion.json
for updates in 1024 128; do
  if [[ $updates = 1024 ]]; then weights="$V/alpha1/epoch_001.pt"; else weights=.runtime/audit16_beyond_vox/alpha1/epoch_001.pt; fi
  bash scripts/run_rebuild_guarded.sh env PYTHONHASHSEED=23 "$E" -m scripts.audit_beyond_count "$weights" "$Q/dev_$updates" --dataset voxconverse --split dev --manifest "$D" --reverse --memory-efficient-attention
  bash scripts/run_rebuild_guarded.sh "$E" -m scripts.verify_beyond_native "$D" "$Q/dev_$updates" --dataset voxconverse
done
bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.venv/lib/python3.11/site-packages "$GPU" -u -m baselines.beyond_der.train --manifest "$D" --datasets voxconverse --config "$Q/config.json" --output "$V/physical_alpha1" --initialize .runtime/audit16_beyond_64_pretrain/latest.pt --profile local_supplemental --batch-statistics simultaneous --seed 2026
```

네 도메인에서 훈련할 때 첫 epoch의 음성 특징은 녹음별로 계산한다. 이 실행은 두·세 도메인 로컬 대조군과 같이 녹음별 BN과 batch 8의 평균 손실을 사용한다.

```bash
bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.venv/lib/python3.11/site-packages "$GPU" -u -m baselines.beyond_der.train --manifest "$OUT/beyond_ami_vox_ramc_aishell/train_dev.jsonl" --datasets ami-mix voxconverse magicdata-ramc aishell4 --config "$OUT/beyond_joint_four_one_epoch.json" --output .runtime/audit16_beyond_joint_training/four_domain_alpha1 --initialize .runtime/audit16_beyond_64_pretrain/latest.pt --profile local_supplemental --batch-statistics per_recording --seed 2026
```

### DiariZen v2의 8개 데이터셋 평가

아래 명령은 6개 추가 평가셋의 원음별 SHA-256과 논문 표 I의 화자 수 범위·시간을 검사한다. 각 데이터셋의 원음 추론과 채점이 끝나면 해당 폴더에 `complete.json`이 생긴다. RAMC는 2인 참가자 주석과 미귀속 이벤트를 포함한 배포 주석 양쪽의 채점 로그를 보존한다. DIHARD III의 전체 평가셋은 라이선스 사본이 필요하다.

```bash
B=results/audit_16/confirm_20261125
T="$B/diarizen_table_viii"
R=../../motivation_exp/runs/20261105_adversarial/third_party/DiariZen
E=.runtime/repro16-diarizen/bin/python
V=.venv/bin/python
bash scripts/run_rebuild_guarded.sh "$V" -m scripts.acquire_msdwild_few_val data_external/msdwild_few_val "$T/msdwild_source.json"
for c in AliMeeting AISHELL4 RAMC VoxConverse NOTSOFAR1 MSDWild; do
  bash scripts/run_rebuild_guarded.sh "$V" -m scripts.prepare_diarizen_table_viii "$c" "$R" ".runtime/audit16_diarizen_table_viii/$c" "$T/$c"
done
"$V" -m scripts.check_diarizen_populations "$T" "$T/population_six.json" AliMeeting AISHELL4 RAMC VoxConverse NOTSOFAR1 MSDWild
for c in AliMeeting AISHELL4 RAMC VoxConverse NOTSOFAR1 MSDWild; do
  "$V" -m scripts.replay_diarizen_table_viii "$T/$c/roster.json" "$T/$c/gpu" --device cuda --python "$E" --seed 7 --order lexical --group 4
  "$V" -m scripts.replay_diarizen_table_viii "$T/$c/roster.json" "$T/$c/cpu" --device cpu --python ../../motivation_exp/runs/20261105_adversarial/.venv/bin/python --seed 23 --order reverse --group 1
done
AM="$R/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AMI"
for pair in 'results/audit_16/diarizen-v2-tiled-storage AMI_native_scorer' 'results/reproduction/track_a/clean_diarizen_v2 AMI_stored_repeat'; do
  read -r predictions folder <<< "$pair"
  bash scripts/run_rebuild_guarded.sh "$E" -m scripts.score_diarizen_release_rttm configs/ami_test_roster.json "$predictions" "$AM/rttm" "$AM/all.uem" "$T/$folder"
done
```

AISHELL-4 훈련 원음의 전체 아카이브 다운로드에서 TLS 재시도가 소진됐다. 배포자의 고정 모델 허브에서 183개, 별도 미러에서 나머지 8개를 받고 중간 크기 방 원본 아카이브 전체의 CRC와 108개 압축 멤버 SHA를 대조하는 경로를 추가했다. 아래 최종화 명령은 원음 191개의 신원이 모두 확인된 뒤 훈련 명단을 생성한다.

```bash
A=data_external/aishell4_training
bash scripts/run_rebuild_guarded.sh "$V" -m scripts.acquire_aishell4_individual "$A" "$B/aishell4_training_roster.json" "$B/aishell4_individual.json"
bash scripts/run_rebuild_guarded.sh "$V" -m scripts.acquire_aishell4_individual "$A" "$B/aishell4_training_roster.json" "$B/aishell4_medium.json" --medium-archive
bash scripts/run_rebuild_guarded.sh "$V" -m scripts.finalize_aishell4_individual "$A" "$B/aishell4_training_roster.json" "$B/aishell4_individual.json" "$B/aishell4_medium.json" "$B/aishell4_training_audio.json"
"$V" -m scripts.score_beyond_joint_dev .runtime/audit16_beyond_joint_training/alpha1 "$B/beyond_joint_two_dev/score.json"
```

LibriCSS 전체에서 전사와 구간 경계를 고정하고 구간의 화자만 변경하는 진단을 실행한다. 원 입력·체크포인트·인식 조건에는 정답을 전달하지 않는다. 각 화자에 할당할 구간을 독립적으로 선택해 허용 범위를 넓힌 뒤, 구간별 정수 비용을 합산해 모든 실제 할당에 적용되는 하한을 구한다. 별도 환경에서 단어 순서를 역전한 독립 점화식으로 각 인증 값을 검증하고, 상한이 실제 할당의 편집거리와 같은지 확인한다.

```bash
B=results/audit_16/confirm_20261125
M=results/manifests/sessions.jsonl
H=results/reproduction/track_a/gss_gpu_corpus
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.bound_libricss_reassignment "$M" "$H" "$B/gss_attribution.json" "$B/gss_reassignment_bound.json"
bash scripts/run_rebuild_guarded.sh .runtime/audit16_score_env_20261125/bin/python -I scripts/verify_libricss_reassignment.py "$M" "$H" "$B/gss_attribution.json" "$B/gss_reassignment_bound.json" "$B/gss_reassignment_verified.json"
```

PATSE의 원래 CPU 인식 서비스가 8개 전사를 저장한 뒤 메모리 압력으로 중단됐다. 같은 24개 고정 파형, float32 Whisper, 동일한 설정에서 각 파일을 새 프로세스로 처리해 메모리를 돌려준다. 전체 채점 전에 저장된 앞선 8개의 입력·가중치·설정도 다시 확인한다.

```bash
.venv/bin/python -u -m scripts.replay_patse_control_isolated "$B/patse_steering_77" .runtime/audit16_patse_77_empirical
```

LibriCSS의 7채널 분리에서 저자 배포 함수로 1,024표본 창의 과반 활동을 구한다. 과거 9.0554% 실행은 창의 중앙 표본으로 같은 창을 판정했다. 동일 음원, 추정 RTTM, 빔포머, 시간 초기화, 인식기에서 이 처리만 바꿨다. 전체 60개를 채점할 때는 모든 출력과 원음을 다시 확인한다.

```bash
B=results/audit_16/confirm_20261125
M=results/manifests/sessions.jsonl
A=results/rebuild/spatial_paper_libricss
W=.runtime/audit16_gss_majority
O="$B/gss_framing_rerun"
V=.venv/bin/python
bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.runtime/spatiospectral "$V" -m scripts.check_gss_activity_framing "$M" "$A" "$B/gss_activity_framing.json"
bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.runtime/spatiospectral "$V" -m scripts.replay_gss_framing_excerpt "$M" "$A" "$B/gss_extractor_regression.json" .runtime/audit16_gss_framing_aligned_clock "$B/gss_framing_aligned_clock.json" --full-clock
mkdir -p "$O"
bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.runtime/spatiospectral "$V" -m scripts.reproduce_libricss_gss gss "$M" "$A" "$W" "$O/segment_majority_asr" --activity-framing upstream-majority
"$V" -m scripts.replay_switching_asr "$W" "$O" --beamformer segment --activity-framing upstream-majority
```

실제 분리 실행에서는 자원 확인을 매 회의 사이에 수행하도록 위 GSS 명령에 `--session`과 고정 명단의 회의 ID를 하나씩 전달했다. CPU/GPU 인식기 관계 및 논문 비교에 적용되는 가정은 원래의 9.0554% 실험과 같다.

Community-1 AMI SDM 원 시험 16개에 한정해 공개 카드 행을 검증한다. 두 음향 추론 명령은 위의 서로 다른 설치에서 실행된 순방향·역방향 실행이다. 아래 검산은 양쪽 원 출력의 모든 구간, 두 채점의 회의별 오류항, 원 Git 주석, 고정 Hub 리비전의 Git blob 및 LFS 해시 및 점수 반올림을 확인한다.

```bash
B=results/audit_16/confirm_20261125/community_sdm_condition
R=results/metrics/beyond_der_ami/references
REPO=.runtime/repro16_sources/ami_diarization_history
mkdir -p "$B"
git -C "$REPO" fetch https://github.com/pyannote/AMI-diarization-setup 67c2d539286e89f68952d5dcf83912bd9f01dfae
for pair in 'community1 native_first' 'community_clean native_repeat'; do
  read -r run label <<< "$pair"
  bash scripts/run_rebuild_guarded.sh .runtime/repro16-community/bin/python -m evaluation.rebuild.pyannote_ami_metrics "results/audit_16/$run" "$B/$label.json" --reference "$R"/only_words/rttms/test/*.rttm --uem "$R"/uems/test/*.uem
done
.venv/bin/python -m scripts.compare_ami_replays results/audit_16/community1 results/audit_16/community_clean .runtime/repro16_pristine_ami "$B/waveform_and_segments.json"
.venv/bin/python -m scripts.verify_community_sdm_condition "$B" "$R" "$REPO"
```

LibriCSS의 원·변경 GSS 결과에 대해 동일 시작 시각과 길이의 float32 PCM을 대조한다. 전체 60회는 마지막 세션 옵션을 생략한다.

```bash
B=results/audit_16/confirm_20261125
SID=overlap_ratio_0.0_sil0.1_0.5_session0_actual0.0
.venv/bin/python -m scripts.compare_gss_activity_waveforms .runtime/repro16_gss_corpus .runtime/audit16_gss_majority "$B/gss_activity_framing.json" /tmp/gss-first-meeting.json --session "$SID"
cmp /tmp/gss-first-meeting.json "$B/gss_framing_rerun/first_meeting.json"
```

AliMeeting 시험 20회의 원 TextGrid를 별도 파서로 읽어 NIST로 채점한다. 저장된 파일에는 회의별 오류 시간, 입력과 로그의 SHA-256이 들어 있다.

```bash
B=results/audit_16/confirm_20261125
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.verify_community_ali_metrics "$B/community_ali_far" "$B/community_ali_score.json" "$OUT/community_ali_nist.json"
```

AISHELL-4 학습용 원음 8개의 원 tar 헤더와 FLAC STREAMINFO를 OpenSLR 두 서버에서 독립적으로 복원한다. 각 원음의 전 채널 int16 PCM을 디코딩해 원 FLAC가 기록한 MD5에 대조하고 훈련 파일의 lossless 평균과 SHA-256을 검증한다. 입력 파일 목록은 고정된 저자·보조 배포 리비전을 따른다.

```bash
B=results/audit_16/confirm_20261125
A=data_external/aishell4_training
for host in trmal magicdata; do
  bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.verify_aishell4_archive_members "$B/aishell4_individual_catalog.json" "$WORK/aishell4_ranges" "$OUT/headers_$host.json" --mirror "$host"
done
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.verify_aishell4_multichannel_pcm "$B/aishell4_individual_catalog.json" "$A" "$OUT/decoded_pcm.json"
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.finalize_aishell4_individual "$A" "$B/aishell4_training_roster.json" "$B/aishell4_individual.json" "$OUT/headers_magicdata.json" "$OUT/verified_train.json" --other-headers "$OUT/headers_trmal.json" --native-pcm "$OUT/decoded_pcm.json"
```

동일한 MCA 원 장치에서 RTM 전후의 인식 결과를 다시 채점한다.

```bash
B=results/audit_16/confirm_20261125
.venv/bin/python -m scripts.compare_mca_device "$B/mca_unadapted/mc_rockfall_0" "$B/mca_rtm/mc_rockfall_0" "$OUT/mca_rtm_rockfall_comparison.json"
cmp "$OUT/mca_rtm_rockfall_comparison.json" "$B/mca_rtm_rockfall_comparison.json"
```

첫 LibriCSS 회의에서 같은 CPU 인식 조건으로 두 GSS 입력을 채점하고 단어 편집 거리를 검산한다.

```bash
B=results/audit_16/confirm_20261125
S=overlap_ratio_0.0_sil0.1_0.5_session0_actual0.0
.venv/bin/python -m scripts.compare_gss_framing_asr results/manifests/sessions.jsonl "$B/gss_framing_rerun/first_meeting.json" results/reproduction/track_a/gss_cpu_gpu_comparison.json "results/reproduction/track_a/gss_corpus/$S.json" "$B/gss_framing_rerun/first_cpu_upstream-majority.json" "$OUT/first_cpu_score.json"
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.acquire_beyond_ami_sdm .runtime/repro16_sources/ami_diarization_history data_external/ami_sdm_train_dev "$OUT/beyond_ami_sdm_train_dev.json"
```

3개 도메인 학습 결과와 라벨 최적화를 다음 명령으로 재검증한다. 라벨 비교에는 실제로 학습할 때 기록한 프레임 수, 시작 시각, 화자 순서와 SHA-256을 사용한다.

```bash
B=results/audit_16/confirm_20261125
bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.venv/lib/python3.11/site-packages .venv-gpu/bin/python -m scripts.verify_beyond_frame_targets "$B/beyond_ami_vox_ramc/train_dev.jsonl" "$B/beyond_joint_three_dev/feature_evidence.json" /tmp/beyond-three-domains-labels.json
.venv/bin/python -m scripts.score_beyond_joint_dev .runtime/audit16_beyond_joint_ramc /tmp/beyond-three-domains-score.json
bash scripts/replay_beyond_four_domains.sh "$B" "$B/beyond_ami_vox_ramc_aishell_sdm" .runtime/audit16_beyond_joint_training/five_domain_alpha1 --with-ami-sdm
bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.runtime/spatiospectral .venv/bin/python -m scripts.verify_gss_speaker_resume results/manifests/sessions.jsonl results/rebuild/spatial_paper_libricss /tmp/gss-speaker-resume /tmp/gss-speaker-resume.json
```

AMI SDM의 직접 원본 대조는 OpenSLR의 Array1-01 압축 파일을 스트리밍하며 회의별 WAV 바이트의 SHA-256을 계산한다. 마지막 gzip CRC 및 전체 바이트 수를 검사한 뒤 복원한 학습 134개, 개발 18개, 시험 16개와 비교한다. [OpenSLR SLR16](https://openslr.org/16/)

```bash
bash scripts/run_rebuild_guarded.sh .venv/bin/python -u -m scripts.verify_ami_sdm_originals "$B/beyond_ami_sdm_original_members" "$B/beyond_ami_sdm_train_dev.json" results/audit_16/ami_audio.json "$B/beyond_ami_sdm_openslr.json"
```

RAMC 등록 참가자 조건도 배포 RTTM 조건과 같은 녹음 순서, 초기 가중치, 씨드, 스레드 수, batch 8, 73 업데이트에서 비교한다. 두 가중치의 성능 차이와 동일한 출력에서 참조만 바꾼 차이는 각각 계산한다.

```bash
B=results/audit_16/confirm_20261125
P="$B/beyond_joint_three_participants"
.venv/bin/python -m scripts.prepare_ramc_participant_supervision "$B/beyond_ami_vox_ramc/train_dev.jsonl" "$B/ramc_original_archive.json" "$P"
bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.venv/lib/python3.11/site-packages .venv-gpu/bin/python -u -m baselines.beyond_der.train_cached --manifest "$P/train_dev.jsonl" --datasets ami-mix voxconverse magicdata-ramc --config baselines/beyond_der/train_config.json --output .runtime/audit16_beyond_joint_ramc_people --initialize .runtime/audit16_beyond_64_pretrain/latest.pt --device cuda --threads 1 --seed 2026 --stop-after-epoch 1
.venv/bin/python -m scripts.score_beyond_joint_dev .runtime/audit16_beyond_joint_ramc_people "$P/score.json"
bash scripts/run_rebuild_guarded.sh env PYTHONHASHSEED=23 MALLOC_ARENA_MAX=2 .runtime/audit16_beyond_cpu_clean/bin/python -u -m scripts.audit_beyond_count .runtime/audit16_beyond_joint_ramc/epoch_001.pt "$B/beyond_ramc_three_dev_replay" --dataset magicdata-ramc --split dev --manifest data_external/magicdata_ramc/train_dev/dev.jsonl --memory-efficient-attention --isolate-recordings --reverse --resume
.venv/bin/python -m scripts.score_ramc_dev_supervision "$B/beyond_ramc_three_dev_replay" "$B/beyond_joint_three_dev" "$P" "$B/beyond_ramc_three_dev_reference_comparison.json"
```

AliMeeting 공식 시험 20개의 마이크 입력 조건을 대조하기 위해 기존 첫 채널 조건과 별도로 8개 원 채널의 산술평균을 사용한다. 테스트 점수를 확인하기 전에 산술평균, 원 TextGrid, 전체 회의 UEM, 같은 모델 설정과 NIST 교차 채점을 지정했다. 개별 WAV는 앞서 전체 OpenSLR 배포에서 얻은 멤버 SHA-256과 일치해야 한다. 저자가 모델 카드를 평가할 때 사용한 AliMeeting 주석·UEM은 별도 검증 대상이다.

```bash
HOST=(../acoustic-spatial-linguistic*/)
bash scripts/run_rebuild_guarded.sh .venv/bin/python -u -m scripts.acquire_alimeeting_far_mean results/audit_16/web/alimeeting_test.json data_external/alimeeting_test/far_mean "$B/ali_original_far_mean.json"
bash scripts/replay_community_ali_mean.sh "$B" "${HOST[0]}models/community1"
```

LibriCSS 첫 회의의 교정 전후 직접 비교에는 두 번의 신규 CPU 인식 출력을 사용한다.

```bash
G="$B/gss_framing_rerun"
.venv/bin/python -m scripts.compare_gss_framing_asr results/manifests/sessions.jsonl "$G/first_meeting.json" results/reproduction/track_a/gss_cpu_gpu_comparison.json "$G/first_cpu_center.json" "$G/first_cpu_upstream-majority.json" /tmp/first-cpu-both-fresh.json
```

Beyond DER의 화자 수 구간별 집계는 개발셋에서 화자 수가 1~8명인 녹음 및 그중 5~8명인 녹음의 정확도·편향, DER와 JER를 계산한다.

```bash
.venv/bin/python -m scripts.score_beyond_joint_dev .runtime/audit16_beyond_joint_training/alpha1 /tmp/beyond-two-groups.json --count-groups
.venv/bin/python -m scripts.score_beyond_joint_dev .runtime/audit16_beyond_joint_ramc /tmp/beyond-three-groups.json --count-groups
```

SpatialNet-Large의 고정 88·105 업데이트와 저자 예제의 출력 파형은 다음 명령으로 대조한다. 모델 크기, 일곱 채널 원음 및 저자가 공개한 두 Large 추정 파형의 SHA-256을 검사한다. 수치는 두 출력의 순열을 맞춘 뒤 활성 기준 파형의 절대 Pearson 상관을 평균한 값이다.

```bash
W=.runtime/audit16_spatial_large
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from evaluation.io import digest
b=Path('results/audit_16/confirm_20261125')
w=Path('.runtime/audit16_spatial_large')
for n in (88,105):
    p=json.loads((b/f'spatial_large_{n}.json').read_text())
    assert digest(p['checkpoint'])==p['checkpoint_sha256'] and digest(w/'protocol.json')==p['protocol_sha256']
    record={k:p[k] for k in ('updates','checkpoint','checkpoint_sha256','protocol_sha256')}
    out=w/f'milestone_{n}.json'
    if out.exists():
        assert json.loads(out.read_text())==record
    else:
        out.write_text(json.dumps(record,indent=2)+'\n')
PY
bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.runtime/spatialnet_dependencies .venv-gpu/bin/python -u -c 'import sys,runpy;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("scripts.compare_spatialnet_author_streams",run_name="__main__")' "$W/milestone_105.json" /tmp/spatialnet-large-88-105.json --previous-milestone "$W/milestone_88.json" --size large
```

두 번째 AMI SDM 음향 실행의 RTTM을 별도로 설치한 pyannote.metrics 4.1로 재채점하는 명령이다. 설치별 패키지 위치는 `community_sdm_condition/separate_scorer_environment.json`에 기록했다.

```bash
B=results/audit_16/confirm_20261125
R=results/metrics/beyond_der_ami/references
scorers=(../acoustic-spatial-linguistic*/.venv-community/bin/python)
bash scripts/run_rebuild_guarded.sh "${scorers[0]}" -m evaluation.rebuild.pyannote_ami_metrics results/audit_16/community_clean /tmp/ami-sdm-rerun-scorer.json --reference "$R"/only_words/rttms/test/*.rttm --uem "$R"/uems/test/*.uem
```

기존 Beyond DER 체크포인트에서 재개할 때에는 최초 학습이 기록한 다섯 소스 파일의 SHA-256을 사용한다. 한 Git 리비전에서 다섯 파일이 모두 확인되면 해당 프로세스에만 읽기 전용으로 마운트한다. 과거의 두 도메인 학습은 전처리 최적화 후 원 검증기에서 재개가 거부됐다. 다음 명령은 최초 코드로 재개하며 원래의 설정·입력·특징·상태 검사를 수행한다.

```bash
B=results/audit_16/confirm_20261125
D=.runtime/audit16_beyond_joint_training/alpha1
.venv/bin/python -m scripts.resume_beyond_cached --verify-sources-only --output "$D"
bash scripts/run_rebuild_guarded.sh .runtime/audit16_beyond_cpu_clean/bin/python -m scripts.check_beyond_frozen_resume "$B/beyond_ami_vox/train_dev.jsonl" e8e2e84bc15ef8ce09a1f949b4b959bd5fe35d27 /tmp/beyond-exact-restart.json
bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.venv/lib/python3.11/site-packages .venv-gpu/bin/python -u -m scripts.resume_beyond_cached --manifest "$B/beyond_ami_vox/train_dev.jsonl" --datasets ami-mix voxconverse --config baselines/beyond_der/train_config.json --output "$D" --initialize .runtime/audit16_beyond_64_pretrain/latest.pt --device cuda --threads 1 --seed 2026 --stop-after-epoch 2 --resume
.venv/bin/python -m scripts.score_beyond_joint_dev "$D" /tmp/beyond-two-domain-epoch2.json --epoch 2 --count-groups
```

PATSE에서 실제 ASR이 받은 파일, 전사 토큰, VAD 시작·끝 샘플을 검사한다. 아래 첫 호출은 고정된 72개 녹음의 입력 검산이다. 두 번째 호출은 원 전체 명단 456개가 완성된 뒤에만 고정 방향별 WER와 cpWER를 새 경로에 기록한다. 두 호출 모두 기존의 원 추론 디렉터리를 읽는다.

```bash
B=results/audit_16/confirm_20261125
args=(--snapshot results/audit_16/web/libri_replay_doa.json --whisper .runtime/audit16_whisper/model.bin --wave-dir .runtime/audit16_patse_waves)
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.verify_patse_extraction_inputs results/audit_16/patse_full /tmp/patse-72-inputs.json "${args[@]}" --roster "$B/patse_completed72_roster.txt"
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.verify_patse_extraction_inputs results/audit_16/patse_full /tmp/patse-456-inputs.json "${args[@]}" --score-complete /tmp/patse-456-wer.json
```

AliMeeting Near에서 60개 원 마이크와 20개의 equal-gain 헤드셋 믹스가 표본마다 일치하는지 확인하고, 고정된 세 지연의 원 RTTM을 각각 독립 채점한다. 논문 Table 1의 DER와 공개 카드의 DER·화자 수 정확도·MAE, 그리고 같은 Hub 리비전의 네이티브 체크포인트 LFS SHA-256을 대조한다.

```bash
B=results/audit_16/confirm_20261125
curl -fLsS 'https://huggingface.co/nvidia/Nemotron-3-Diarization/resolve/f9b0717c21ca5e0e18dfe3c573da4a37f3e8f1fa/README.md' -o /tmp/nemotron-f9b0717-card.md
bash scripts/replay_nemo_latency.sh ali-near results/audit_16/nemo_latency .runtime/audit16_nemo_inputs
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.verify_nemotron_headset_latencies .runtime/audit16_nemo_inputs/ali-near results/audit_16/nemo_latency .runtime/audit16_web/nemo.pdf /tmp/nemo-ali-near-3latencies.json --ali-release results/audit_16/web/alimeeting_test.json --ali-model-card /tmp/nemotron-f9b0717-card.md
```

독립 NeMo 실행에는 첫 추론과 다른 PyTorch 설치 경로를 사용했다. 아래 명령은 해당 환경에 필요한 추가 패키지만 별도 디렉터리에 설치한다. 모든 지연에서 20개 녹음의 순서를 뒤집고 모델의 길이 정렬을 해제한다. 이때 원 스크립트에서 정렬을 끈 경우에만 발생하는 정리 변수 초기화 오류를 처리한다. BF16 GPU 시리즈와 별도로 1.04초는 GPU를 숨긴 원 CPU 경로에서도 실행한다. 이 명령의 결과는 각 20개 출력이 모두 생성되고 채점된 후 해석한다.

```bash
B=results/audit_16/confirm_20261125
ALT=.runtime/audit16_nemo_alternate
mkdir -p "$ALT"
.runtime/repro16-diarizen/bin/python -m pip install --disable-pip-version-check --no-deps --target "$ALT/site" -r "$B/nemo_ali_alternate_requirements.txt"
bash scripts/replay_nemo_ali_independent.sh "$B/nemo_ali_independent" .runtime/audit16_nemo_inputs/ali-near "$ALT/site"
bash scripts/run_rebuild_guarded.sh env CUDA_VISIBLE_DEVICES= PYTHONPATH="$ALT/site:.runtime/nemotron_nemo" HF_HUB_OFFLINE=1 PYTHONHASHSEED=23 .runtime/repro16-diarizen/bin/python -u -m baselines.nemotron3_diarization.evaluate_nemo vendor/nemo_speech checkpoints/nemotron3_diarization/Nemotron-3-Diarization.nemo "$B/nemo_ali_independent/reverse_manifest.jsonl" "$B/nemo_ali_cpu_104" --buffer 1.04 --batch-size 1 --max-batch-duration 2500 --preserve-order
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m evaluation.rebuild.nemo_native_score "$B/nemo_ali_independent/reverse_manifest.jsonl" "$B/nemo_ali_cpu_104" "$B/nemo_ali_cpu_104/score.json" --expected 20
```

PATSE의 등록된 3,000개 학습 장면과 360개 개발 장면에 쓰는 원음은 아래 명령으로 복원한다. 재실행 때 영수증은 새 디렉터리에 쓴다. LibriSpeech 압축은 스트리밍하며 등록된 발화만 영구 파일로 설치한다. DNS 잡음은 Microsoft의 Git 객체에서 확인한 LFS 해시를 파일명으로 사용한다.

```bash
B=results/audit_16/confirm_20261125
D=$(mktemp -d)
S=results/audit_16/web/libri_replay_doa.json
G=.runtime/audit16_patse_dns_metadata
U=https://openslr.magicdatatech.com/resources/12/train-clean-100.tar.gz
git init --bare "$G"
git -C "$G" fetch --no-tags --depth=1 --filter=blob:limit=200 https://github.com/microsoft/DNS-Challenge.git 70f19285c36cca4df2338f9248775ddc50980c6b
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.restore_patse_training_speech "$S" "$D/speech.json" --archive-url "$U"
bootstrap='import sys,runpy;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module(sys.argv.pop(1),run_name="__main__")'
py=(env PYTHONPATH=.runtime/spatialnet_dependencies .venv-gpu/bin/python -u -c "$bootstrap")
bash scripts/run_rebuild_guarded.sh "${py[@]}" scripts.restore_patse_training_speech "$S" "$D/native_speech.json" --offline-loader
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.verify_patse_source_pcm "$D/native_speech.json" "$D/speech_pcm.csv.gz" "$D/speech_pcm.json"
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.restore_patse_dns "$G" "$D/noise.json" --materialize data_external/patse_simulation/noise
bash scripts/run_rebuild_guarded.sh "${py[@]}" scripts.patse_offline_sources "$D/noise.json" "$G" "$D/native_noise.json" compare
bash scripts/run_rebuild_guarded.sh --gpu env CUBLAS_WORKSPACE_CONFIG=:4096:8 "${py[@]}" scripts.patse_offline_sources "$D/noise.json" "$G" "$D/transport.json" train-dialogue results/metrics/patse_full_dialogue_recovery "$D/strict_offline.pt" "$D/training.json" --strict-determinism
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.compare_patse_strict_checkpoints "$D/strict_comparison.json" --checkpoints .runtime/audit16_patse_dialogue_loss/strict_1.pt "$D/strict_offline.pt" --receipts "$B/patse_strict_1.json" "$D/training.json"
```

LibriCSS의 공식 짧은 무음·0% 중첩 조건 10회에서 GSS 수정 전후의 분리 파형을 모두 대조한다. 두 결과의 원 마이크와 추정 화자 활동은 회의별 해시로 고정한다.

```bash
B=results/audit_16/confirm_20261125
sessions=()
for i in {0..9}; do sessions+=(--session "overlap_ratio_0.0_sil0.1_0.5_session${i}_actual0.0"); done
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.compare_gss_activity_waveforms .runtime/repro16_gss_corpus .runtime/audit16_gss_majority "$B/gss_activity_framing.json" /tmp/libricss-short-silence-waves.json "${sessions[@]}"
```

SPATEX의 원 체크포인트로 생성한 matched와 unmatched 조건을 각각 평가한다. 각 조건에 9·10채널 500개씩이 있다. CPU 배치 2와 GPU 배치 4의 비교는 두 추론이 모두 완료된 matched 9채널 500개에 적용한다.

```bash
B=results/audit_16/confirm_20261125
S="$B/spatex_extrapolation"
.venv/bin/python -m scripts.score_spatex_extrapolation "$S" "$S" /tmp/spatex-unmatched.json --geometry unmatched
.venv/bin/python -m scripts.score_spatex_extrapolation "$S" "$S" /tmp/spatex-matched9-repeat.json --geometry matched --channels 9 --repeat "$B/spatex_cpu_extrapolation"
```

무작위 배열의 aperture를 논문 정의대로 명목 마이크 좌표의 최대 쌍간 거리로 고정한 독립 조건이다. 원래의 1 cm 위치 오차를 그 뒤에 그대로 적용한다. 잡음·화자·배열 선택과 음성 입력, 다른 기하 조건의 전체 WAV는 원 생성기와 대조한다. 성능과 무관하게 두 생성기의 결과를 각각 보존한다.

```bash
P=$(mktemp -d)
A=$(mktemp -d .runtime/spatex-aperture-XXXXXX)
R=.runtime/audit16_spatex/source
speech=(../acoustic*/data/LibriSpeech)
run=(env MPLBACKEND=Agg PYTHONPATH="$R:.runtime/spatex" .venv-gpu/bin/python -u -m)
for n in 9 10; do
  bash scripts/run_rebuild_guarded.sh "${run[@]}" scripts.build_spatex_paper_aperture "$R" "${speech[0]}" .runtime/audit16_spatex_extrapolation "$S" "$A" "$P" --channels "$n"
  bash scripts/run_rebuild_guarded.sh --gpu "${run[@]}" scripts.replay_spatex_extrapolation score "$R" "${speech[0]}" "$A" "$P" --geometry unmatched --channels "$n"
done
.venv/bin/python -m scripts.score_spatex_extrapolation "$P" "$P" /tmp/spatex-aperture.json --geometry unmatched
.venv/bin/python -m scripts.compare_spatex_aperture_scores "$S" "$P" "$A" /tmp/spatex-paired-apertures.json
```

Beyond DER의 실제 학습 crop 뒤 남은 화자와 종료 난수 상태를 검사하고, 대형 점수 파일을 녹음별로 채점한다. VoxConverse 독립 재추론은 순서를 뒤집고 녹음마다 별도 프로세스를 사용한다.

```bash
B=results/audit_16/confirm_20261125
E=.runtime/audit16_beyond_cpu_clean/bin/python
W=.runtime/audit16_beyond_64_pretrain/latest.pt
M=data_external/beyond_voxconverse/manifest.jsonl
bash scripts/run_rebuild_guarded.sh "$E" -m scripts.check_beyond_finetune_counts .runtime/audit16_beyond_joint_ramc "$B/beyond_ami_vox_ramc/train_dev.jsonl" "$B/beyond_joint_three_dev/score.json" /tmp/beyond-crop-counts.json
bash scripts/run_rebuild_guarded.sh /usr/bin/time -v "$E" -m scripts.audit_beyond_count "$W" "$B/beyond_ramc_1024" --dataset magicdata-ramc --manifest data_external/magicdata_ramc/test_transport/paper_test/test_manifest.jsonl --memory-efficient-attention --rescore-to /tmp/beyond-ramc43-stream.json
cmp /tmp/beyond-ramc43-stream.json "$B/beyond_ramc_1024/score.json"
bash scripts/run_rebuild_guarded.sh env PYTHONHASHSEED=23 MALLOC_ARENA_MAX=2 "$E" -m scripts.audit_beyond_count "$W" "$B/beyond_vox_clean_reverse" --dataset voxconverse --manifest "$M" --memory-efficient-attention --isolate-recordings --reverse --resume
bash scripts/run_rebuild_guarded.sh "$E" -m scripts.verify_beyond_native "$M" "$B/beyond_vox_clean_reverse" --dataset voxconverse
```

AliMeeting과 AISHELL-4의 원음별 출력, 참조 버전과 채점기를 검산한다. 아래의 새 출력 경로는 기존 측정과 독립적으로 만든다.

```bash
B=results/audit_16/confirm_20261125
H=(../acoustic-spatial-linguistic*/)
D=$(mktemp -d /tmp/community-check-XXXXXXXX)
mapfile -t meetings < <(find .runtime/audit16_nemo_inputs/ali-far -maxdepth 1 -name '*.flac' | sort -r)
bash scripts/run_rebuild_guarded.sh --gpu env HF_HUB_OFFLINE=1 "${H[0]}.venv-community/bin/python" -m baselines.pyannote_community1.run --device cuda --write-rttm "${H[0]}models/community1" "$D/ali" "${meetings[@]}"
bash scripts/run_rebuild_guarded.sh "${H[0]}.venv-community/bin/python" -m scripts.score_community_corpora ali "$D/ali" "$D/ali-score.json"
.venv/bin/python -m scripts.verify_community_ali_repeat "$B" "$D/ali-comparison.json"
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.verify_community_aishell_rttm "$B/community_aishell" "$B/community_aishell_score.json" "$D/aishell-nist.json"
```

VoxConverse 시험 232개의 보존된 모델 출력을 복원해 공식 NIST scorer와 화자 수 첫 정지 규칙을 다시 실행한다.

```bash
B=results/audit_16/confirm_20261125/beyond_64_vox
D=$(mktemp -d /tmp/vox232-XXXXXXXX)
cp "$B/score.json" "$D/score.json"
gzip -dc "$B/predictions.jsonl.gz" > "$D/predictions.jsonl"
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.verify_beyond_native data_external/beyond_voxconverse/manifest.jsonl "$D" --dataset voxconverse
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.verify_beyond_existence_order "$D/existence.json" "$D"
```

MCA-DCF-DS에서 마이크 수만 바꾸는 대조를 실행한다. 과거 실행의 `kept_inference_checkpoint`가 false인 장치는 같은 합성 목록으로 원 가중치를 별도 디렉터리에서 다시 학습한다. 첫 번째 명령은 재구성한 원 teacher를 사용한다. 두 번째 명령은 보존된 동일 학생의 채널 0 사후확률과 나머지 여섯 물리 마이크에서 새로 추론한 확률을 사용한다. 양쪽 분리 출력과 Whisper 단어를 모두 생성한 후 동일한 장치·체크포인트·ASR 조건을 확인한다.

```bash
B=results/audit_16/confirm_20261125
W=.runtime/audit16_mca_original_teacher_rockfall
T=results/metrics/mca_reconstructed_teacher
K=MTG_32000/mc_rockfall_0
P=(env PYTHONPATH=.venv-gpu/lib/python3.11/site-packages:.venv/lib/python3.11/site-packages .venv-gpu/bin/python)
bash scripts/run_rebuild_guarded.sh --gpu "${P[@]}" -m experiments.notsofar_device_kd --split test --first-pair --replay-device "$K" --output "$W" --teacher "$T"
bash scripts/replay_mca_channel_pair.sh "$W/test/$K/adapted" "$B/mca_rockfall_original_teacher" MTG_32000 mc_rockfall_0
```

SPATEX의 9·10마이크에서 원 장면 번호 순서로 무작위 배열과 희소 배열을 하나씩 선택해, 체크포인트와 음원 선택을 고정하고 원 생성기와 교정 생성기가 만든 네 쌍을 CPU에서 추론한다.

```bash
D=$(mktemp -d /tmp/spatex-controls-XXXXXXXX)
bash scripts/run_rebuild_guarded.sh env MPLBACKEND=Agg PYTHONPATH=.runtime/audit16_spatex/source:.runtime/spatex .venv-gpu/bin/python -m scripts.check_spatex_aperture_waveforms .runtime/audit16_spatex/source .runtime/audit16_spatex_extrapolation .runtime/audit16_spatex_paper_aperture "$D/scores.json"
```

Community-1의 IHM 독립 설치 두 곳에서 생성한 원 출력 32개와 CPU·GPU에 각각 대응하는 명령 로그를 검산한다. 고정된 pyannote 데이터베이스 설정이 가리키는 Mix-Headset PCM, only_words RTTM·UEM, 실제 회의별 구간과 원 NIST 오류항을 쓴다.

```bash
B=results/audit_16/confirm_20261125
D=$(mktemp -d /tmp/ami-ihm-verification-XXXXXXXX)
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.verify_community_ihm_condition "$B" .runtime/repro16_sources/ami_diarization_history "$D/trial.json"
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.compare_beyond_environments "$B/beyond_64_nsf" "$B/beyond_64_nsf_reverse" "$D/nsf-orders.json" --notsofar-order-logs "$B/beyond_64_nsf.log" "$B/beyond_64_nsf_reverse.log"
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.replay_mca_device_inputs MTG_32000 mc_rockfall_0 .runtime/audit16_mca_complete/kd/test/MTG_32000/mc_rockfall_0/adapted "$D/mca-device-inputs.json"
```

DiCoW의 공식 배치에서 실제 입력이 바뀐 두 회의는 새 전사를 사용해 AMI 전체의 5초 tcpWER를 다시 채점한다. 나머지 14회의 이전 전사를 사용하기 전에 원 WAV와 FLAC의 모든 표본, 이전·현재의 BF16 마스크, 가중치 해시와 빔 설정을 검사한다. 두 설치의 전체 재추론은 각각 완주한 뒤 별도로 채점한다.

```bash
B=results/audit_16/confirm_20261125
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.verify_dicow_mask_correction "$B" /tmp/dicow-mask-correction.json
bash scripts/replay_audit_16.sh dicow-release-compact results/audit_16
bash scripts/replay_audit_16.sh dicow-release-compact-score results/audit_16
bash scripts/repeat_dicow_release.sh "$B/dicow_release_alt" ../../motivation_exp/runs/20261105_adversarial/.venv/bin/python
```

Beyond DER의 AliMeeting 원거리 배열은 주최측 8채널 정수 PCM의 평균을 24비트 FLAC에 그대로 보존한다. 원본 압축은 바이트 범위로 읽으며 체크섬을 끝까지 검증한다. 주최측의 고정된 TextGrid 변환 코드를 사용한다. 학습의 Train, 검증의 Eval, 최종 시험의 Test를 각각 별도 경로에 둔다.

```bash
B=results/audit_16/confirm_20261125
A=data_external/alimeeting_train_dev
T=results/audit_16/web/alimeeting_test.json
for part in dev train; do
    bash scripts/run_rebuild_guarded.sh .venv/bin/python -u -m scripts.acquire_alimeeting_train_dev "$part" "$A/$part" "$T" "$B/ali_original_$part.json"
done
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.prepare_beyond_ali_test "$A/test" "$B/ali_original_far_mean.json" "$B/ali_far_test_native_refs.json"
W=.runtime/audit16_beyond_64_pretrain/latest.pt
E=.runtime/audit16_beyond_cpu_clean/bin/python
for part in test dev; do
    out="$B/beyond_64_ali_dev"
    if [[ $part == test ]]; then out="$B/beyond_64_ali_far"; fi
    bash scripts/run_rebuild_guarded.sh env PYTHONHASHSEED=23 MALLOC_ARENA_MAX=2 "$E" -u -m scripts.audit_beyond_count "$W" "$out" --dataset alimeeting-far --split "$part" --manifest "$A/$part/meetings.jsonl" --memory-efficient-attention --isolate-recordings --resume
    bash scripts/run_rebuild_guarded.sh "$E" -m scripts.verify_beyond_native "$A/$part/meetings.jsonl" "$out" --dataset alimeeting-far
done
bash scripts/replay_beyond_four_domains.sh "$B" "$B/beyond_ami_vox_ramc_aishell_sdm_ali" .runtime/audit16_beyond_joint_training/six_domain_alpha1 --with-ami-sdm-and-alimeeting
```

### Beyond DER의 학습 중단과 VoxConverse 역순 독립 추론 검증

아래 재생에서는 첫 실행의 전체 추론과 별도 PyTorch 설치의 역순 추론을 각각 gzip에서 읽는다. 두 번째 명령은 4도메인과 5도메인의 첫 epoch에 쓰인 모든 학습 구간을 재생하고, 문제가 있었던 회의는 원본 파형의 특징과 OpenSLR의 Praat 구간을 다시 대조한다.

```bash
B=results/audit_16/confirm_20261125
E=.runtime/audit16_beyond_cpu_clean/bin/python
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.compare_beyond_vox_replays "$B/beyond_64_vox" "$B/beyond_vox_clean_reverse" results/audit_16/web/beyond_voxconverse.json data_external/beyond_voxconverse/manifest.jsonl /tmp/beyond-vox-two-environments.json
for entry in '771 beyond_ami_vox_ramc_aishell' '905 beyond_ami_vox_ramc_aishell_sdm'; do
    read -r count domain <<< "$entry"
    bash scripts/run_rebuild_guarded.sh "$E" -m scripts.verify_beyond_empty_training_crop "$B/$domain/train_dev.jsonl" "$B/beyond_joint_four_one_epoch.json" "$B/aishell4_training_roster.json" "/tmp/beyond-crop-$count.json" --expected "$count"
done
BEYOND_DEV_OUTPUT="$B/beyond_joint_four_speech_crop" bash scripts/replay_beyond_four_domains.sh "$B" "$B/beyond_ami_vox_ramc_aishell" .runtime/audit16_beyond_joint_training/four_domain_alpha1_speech_crop
BEYOND_DEV_OUTPUT="$B/beyond_joint_five_speech_crop" bash scripts/replay_beyond_four_domains.sh "$B" "$B/beyond_ami_vox_ramc_aishell_sdm" .runtime/audit16_beyond_joint_training/five_domain_alpha1_speech_crop --with-ami-sdm
```

이전 LibriCSS 실습의 7채널·단일채널 변환 WAV를 다시 만들 때에는 실습 프로젝트 디렉터리에서 기록된 원 전처리 명령을 실행한다. 복원 시험은 두 채널 구성과 두 구간 유형에서 실제 원 스크립트를 실행했다. [원 스크립트·복원 명령](../../results/audit_16/confirm_20261125/libricss_retired_projections.json) · [복원한 12개 파일의 SHA-256](../../results/audit_16/confirm_20261125/libricss_legacy_restore_test.json)

### 원 학습 주석, 수정된 600초 창과 추가 평가

다음 명령은 191개 원 학습 TextGrid를 내려받아 전체 RTTM을 대조하고, 중단을 일으켰던 창과 수정 후의 손실·두 헤드의 기울기를 다시 계산한다. 각 출력 경로는 새 파일이어야 한다.

```bash
B=results/audit_16/confirm_20261125
A=data_external/aishell4_training
E=.runtime/audit16_beyond_cpu_clean/bin/python
W=.runtime/audit16_beyond_64_pretrain/latest.pt
D=$(mktemp -d)
bash scripts/run_rebuild_guarded.sh "$E" -m scripts.check_aishell4_native_training_intervals "$A" "$A/train_native_pcm.jsonl" "$B/aishell4_training_roster.json" "$D/aishell4.json"
for entry in '771 beyond_ami_vox_ramc_aishell' '905 beyond_ami_vox_ramc_aishell_sdm'; do
    read -r count cohort <<< "$entry"
    bash scripts/run_rebuild_guarded.sh "$E" -m scripts.verify_beyond_empty_training_crop "$B/$cohort/train_dev.jsonl" "$B/beyond_joint_four_one_epoch.json" "$B/aishell4_training_roster.json" "$D/loss-$count.json" --expected "$count" --loss-checkpoint "$W"
done
```

Community-1의 VoxConverse 배포 조건은 정답 화자 수 없이 원 시험 232개를 사용한다. 재개할 때에도 각 실행 로그에 이어 쓴다. 독립 채점은 원 RTTM의 SHA-256, 파형 시간축, 각 회의의 네 오류 시간 항목과 실제 추론 로그의 실행 순서를 확인한다.

```bash
B=results/audit_16/confirm_20261125
for condition in 'cpu cpu' 'gpu cuda'; do
    read -r run device <<< "$condition"
    bash scripts/replay_community_vox.sh "$B/community_vox_$run" "$device" >> "$B/community_vox_$run.log" 2>&1
    bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.verify_community_vox_scores nist "$B/community_vox_$run"
done
.venv/bin/python -m scripts.verify_community_vox_scores compare "$B/community_vox_cpu" "$B/community_vox_gpu" "$B/community_vox_independent.json"
```

무압축 출력이 필요한 도구에는 다음과 같이 전체 원본을 복원한다. 압축을 푼 모든 바이트의 SHA-256과 회의 명단이 채점 당시 결과와 일치해야 파일을 생성한다.

```bash
D=results/audit_16/confirm_20261125/beyond_vox_clean_reverse
.venv/bin/python -m scripts.archive_beyond_predictions "$D" --restore-to "$D/predictions.jsonl"
```

LibriCSS의 주석 없는 독립 실행을 조건별로 검증한다. 각 조건은 원 시험 10회의를 모두 요구한다. 원음, 이전 실행과 이번 실행의 데이터베이스, 세 단계 추정 RTTM을 각각 SHA-256으로 검증한다.

```bash
D=$(mktemp -d)
for condition in 0S 0L; do
    bash scripts/run_rebuild_guarded.sh .venv/bin/python -m evaluation.rebuild.libricss_paper_score results/manifests/sessions.jsonl results/audit_16/blind_diarization "$D/$condition.json" --condition "$condition" --require-blind --repeats results/rebuild/spatial_paper_libricss
done
```

Beyond DER의 AliMeeting 역순 실행은 첫 녹음을 처리하기 전에 PyTorch와 torchaudio에서 실제 filterbank 계산이 되는 설치를 확인한다. 두 번째 설치의 등록 경로와 원 시험 명단은 첫 실행과 별도로 보관한다.

```bash
B=results/audit_16/confirm_20261125
D="$B/beyond_64_ali_reverse_271"
W=.runtime/audit16_beyond_64_pretrain/latest.pt
bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.venv/lib/python3.11/site-packages PYTHONHASHSEED=2026 MALLOC_ARENA_MAX=2 .venv-gpu/bin/python -u -m scripts.audit_beyond_count "$W" "$D" --dataset alimeeting-far --split test --manifest data_external/alimeeting_train_dev/test/meetings.jsonl --device cpu --memory-efficient-attention --isolate-recordings --reverse --resume
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.verify_beyond_native data_external/alimeeting_train_dev/test/meetings.jsonl "$D" --dataset alimeeting-far
```

AliMeeting 시험 20회의를 두 설치에서 처음부터 다시 실행하고, 등록한 음원과 가중치, 실제 처리 순서 및 회의별 NIST 결과를 대조한다. 새로운 출력 디렉터리를 사용한다.

```bash
set -euo pipefail
B=results/audit_16/confirm_20261125
T=$(mktemp -d)
W=.runtime/audit16_beyond_64_pretrain/latest.pt
M=data_external/alimeeting_train_dev/test/meetings.jsonl
for direction in forward reverse; do
    runner=(env PYTHONHASHSEED=23 MALLOC_ARENA_MAX=2 .runtime/audit16_beyond_cpu_clean/bin/python)
    order=()
    if [[ $direction == reverse ]]; then
        runner=(env PYTHONPATH=.venv/lib/python3.11/site-packages PYTHONHASHSEED=2026 MALLOC_ARENA_MAX=2 .venv-gpu/bin/python)
        order=(--reverse)
    fi
    bash scripts/run_rebuild_guarded.sh "${runner[@]}" -u -m scripts.audit_beyond_count "$W" "$T/$direction" --dataset alimeeting-far --split test --manifest "$M" --device cpu --memory-efficient-attention --isolate-recordings "${order[@]}" 2>&1 | tee "$T/$direction.log"
    bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.verify_beyond_native "$M" "$T/$direction" --dataset alimeeting-far
    .venv/bin/python -m scripts.archive_beyond_predictions "$T/$direction"
done
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.compare_beyond_environments "$T/forward" "$T/reverse" "$T/comparison.json" --alimeeting-test "$B/ali_far_test_native_refs.json" "$T/forward.log" "$T/reverse.log"
```

LibriWASN 표 1의 200 ms 방, compact 배열, OV40 열의 전체 10회의를 검산한다. 음원의 SHA-256·채널·무주석 추론 입력·원 발화 구간·세 추정 RTTM을 확인하며, 전체 방의 대표 수치 비교는 60회의를 모두 요구한다.

```bash
B=results/audit_16/confirm_20261125
T=$(mktemp -d)
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.score_libriwasn_diarization data_external/spatiospectral_libriwasn "$B/libriwasn_inference/200/compact" "$T/ov40" --condition OV40
```

동일한 LibriWASN 열을 별도 PyTorch 설치에서 원음부터 다시 추론하는 명령이다. 10회의를 역순으로 읽으며 각각의 원음 추론은 공유 CPU 메모리 제한을 적용한다. 마지막 회의가 끝나면 두 세트의 DER와 세 단계 RTTM의 바이트 차이를 기록한다.

```bash
B=results/audit_16/confirm_20261125
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= SLURM_STEP_NUM_TASKS=1 PYTHONHASHSEED=2026 PYTHONPATH=.runtime/spatiospectral:.venv/lib/python3.11/site-packages .venv-gpu/bin/python -u -m scripts.repeat_libriwasn_condition data_external/spatiospectral_libriwasn "$B/libriwasn_inference/200/compact" "$B/libriwasn_200_compact_ov40/score.json" "$B/libriwasn_ov40_alternate"
```

PATSE의 95개 방 학습 시점 가중치와 Adam의 실제 step을 검사한다. 77방 체크포인트와 같은 등록 개발 6개 방에서 창을 재생성하는 검증은 gpuRIR 렌더러와 CUDA를 사용한다.

```bash
B=results/audit_16/confirm_20261125
P=.runtime/audit16_patse_room_pass
R=results/audit_16/patse_room_pass/rooms_0095.json
T=$(mktemp -d)
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.compare_patse_room_development "$P/rooms_0095.pt" "$R" "$P/protocol.json" "$T/weights.json" --inspect
bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.runtime/spatialnet_dependencies CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv-gpu/bin/python -u -c 'import sys,runpy;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("scripts.compare_patse_room_development",run_name="__main__")' "$P/rooms_0095.pt" "$R" "$P/protocol.json" "$T/dev.json"
```

LibriWASN의 주최측 사운드카드 녹음과 각 입력 기기의 도달 시간 차이를 확인한다. OV40의 첫 회의에서 원 ZIP의 8채널 WAV를 끝까지 읽고 CRC와 SHA-256을 기록한다. 30초부터 570초까지 60초 간격으로 첫 채널에서 4초씩 사용한다. 탐색 폭은 양방향 0.5초이며 파형 외의 정보는 입력하지 않는다.

```bash
B=results/audit_16/confirm_20261125
T=$(mktemp -d)
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.probe_libriwasn_device_timing "$B/libriwasn/LibriWASN_200_OV40.zip.json" data_external/spatiospectral_libriwasn/200/overlap_ratio_40.0_sil0.1_1.0_session0_actual39.5 "$T/timing.json" --retain-soundcard "$T/original.wav"
R=data_external/spatiospectral_libriwasn/200/overlap_ratio_40.0_sil0.1_1.0_session0_actual39.5
bash scripts/run_rebuild_guarded.sh .venv-gpu/bin/python -m scripts.verify_libriwasn_device_timing "$T/timing.json" "$T/original.wav" "$R" "$T/verified.json"
bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.runtime/spatiospectral:.venv/lib/python3.11/site-packages .venv-gpu/bin/python -m scripts.score_libriwasn_clock_diagnostic "$T/timing.json" "$T/original.wav" "$R" "$B/libriwasn_inference/200/compact" "$T/reference_clock.json"
```

Community-1의 AISHELL-4 원음 역순 재실행은 두 번째 설치와 비어 있는 출력 디렉터리를 사용한다. 첫 번째 실행은 위의 공식 8채널 명령을 따른다. 비교 명령은 최초·역순 NIST 결과를 모두 필요로 한다.

```bash
B=results/audit_16/confirm_20261125
HOST=(../acoustic-spatial-linguistic*/)
C="${HOST[0]}.venv-community/bin/python"
mapfile -t waves < <(find data_external/aishell4/test/wav -maxdepth 1 -name '*.flac' | LC_ALL=C sort -r)
bash scripts/run_rebuild_guarded.sh --gpu env HF_HUB_OFFLINE=1 "$C" -m baselines.pyannote_community1.run --write-rttm "${HOST[0]}models/community1" "$B/community_aishell_reverse" "${waves[@]}" > "$B/community_aishell_reverse.log" 2>&1
bash scripts/run_rebuild_guarded.sh "$C" -m scripts.score_community_corpora aishell "$B/community_aishell_reverse" "$B/community_aishell_reverse_score.json"
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.verify_community_aishell_rttm "$B/community_aishell_reverse" "$B/community_aishell_reverse_score.json" "$B/community_aishell_reverse_nist.json"
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.verify_community_ali_repeat "$B" "$B/community_aishell_acoustic_comparison.json" --dataset aishell
```

AliMeeting Far 학습·개발을 위 원본 취득 명령으로 복원한 후 전체 PCM과 독립 TextGrid 파서, 별도 Lhotse 목록으로 검산한다. 다른 설치에서 링크된 압축 manifest를 모두 읽어 원본 녹음 ID를 대조한다. Lhotse의 속도 변형 cut은 제외한다.

```bash
B=results/audit_16/confirm_20261125
bash scripts/run_rebuild_guarded.sh .venv-gpu/bin/python -m scripts.verify_alimeeting_partitions "$B" "$B/ali_full_wave_grid_verification.json"
bash scripts/run_rebuild_guarded.sh .venv-gpu/bin/python -m scripts.crosscheck_alimeeting_train_roster "$B/ali_publisher_train_roster_comparison.json" --publisher-receipt "$B/ali_original_train.json"
bash scripts/replay_beyond_four_domains.sh "$B" "$B/beyond_ami_vox_ramc_aishell_sdm_ali" .runtime/audit16_beyond_joint_training/six_domain_alpha1 --with-ami-sdm-and-alimeeting
```

6도메인 첫 epoch의 실제 훈련 명단으로 crop을 검산한다. 변경된 crop이 없는 seed에서는 손실이나 기울기를 계산하지 않는다.

```bash
B=results/audit_16/confirm_20261125
M="$B/beyond_ami_vox_ramc_aishell_sdm_ali/train_dev.jsonl"
bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.venv/lib/python3.11/site-packages .venv-gpu/bin/python -m scripts.verify_beyond_empty_training_crop "$M" "$B/beyond_joint_four_one_epoch.json" "$B/aishell4_training_roster.json" "$B/beyond_six_native_training_crops.json" --expected 1114 --loss-checkpoint .runtime/audit16_beyond_64_pretrain/latest.pt
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.verify_beyond_empty_training_crop "$M" "$B/beyond_joint_four_one_epoch.json" "$B/aishell4_training_roster.json" "$B/beyond_six_cpu_training_crops.json" --expected 1114
cmp "$B/beyond_six_native_training_crops.json" "$B/beyond_six_cpu_training_crops.json"
```
