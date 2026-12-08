# 공식 음성 베이스라인 재현

2026년 12월 8일 기준 8개 모델의 연구 투입 범위, Strict 35/126과 Practical 69/126, 남은 학습 문제는 [최종 연구 투입 표](FINAL_BASELINE_READINESS.md)와 [재현 명령](REPRODUCE.md)에서 확인할 수 있습니다. 디스크 복구 이후의 실제 optimizer 진척과 독립 개발 결과는 [12월 8일 스프린트 기록](audit/sprint-20261208/REPORT.md)에 있습니다.

[조건별 지표와 논문 대비 차이](master_evaluation.csv) · [원인 분석](root_cause_report.md) · [조건별 공식 소스와 환경](official_protocol_manifest.json) · [실행 및 재개](reproduction_commands.md) · [미확보 자산](missing_assets.md) · [실측 연산 비용](compute_profile.md)


평가 단위는 모델, 체크포인트, 데이터셋과 split, 평가 조건의 조합입니다. 허용 오차와 독립 재실행 요건은 원본 오디오 평가 전에 커밋한 [판정 기준](PROTOCOL.md)에 있습니다. 모델별 소스와 모든 가중치 SHA-256은 [검증표](evidence/CATALOG.md), 초기화 전 자료 위치와 검증 결과는 [백업 기록](evidence/backup.json)에 있습니다.

[10종 검증 결과](REPORT.md) · [조건별 성능 CSV](evidence/results.csv) · [단계별 측정 및 수정 기록](RUN_NOTES.md) · [로그 및 원본 출력 목록](evidence/execution-members.json)

## 소스와 환경 복구

이 작업 공간의 `.artifacts`는 새로 구성한 실험 저장소를 가리킵니다. 원본 소스는 `src`, 체크포인트는 `models`, 원본 데이터와 정답은 `data`, 환경은 `env`, 실행별 출력과 로그는 각각 `outputs`, `logs` 아래에 있습니다. 새 장비에서는 Python 3.11 이상, Git, ffmpeg, uv를 준비하고 아래 명령을 빈 작업 공간에서 실행합니다. Community-1은 Hugging Face의 모델 이용 조건을 승인한 계정 토큰이 필요합니다.

```bash
mkdir -p .artifacts
python tools/bootstrap.py
python tools/fetch_hub.py community diarizen diarizen-v2 embedding dicow nemotron moss dixtral
python tools/fetch_direct.py lseend
python tools/fetch_direct.py arraydps
python tools/cache_hub_releases.py community diarizen diarizen-v2 embedding dicow nemotron moss dixtral
python tools/verify_releases.py
export UV=$(command -v uv)
for model in community diarizen dicow nemotron lseend moss spatex dixtral phasecoder arraydps; do
    bash recipes/environment.sh "$model"
done
```

[설치 버전](evidence/environments)은 각 독립 환경에서 직접 추출했습니다. 원본 모델의 수정 사항과 공식 코드 대비 diff는 [패치](patches)에 있습니다. 가중치 다운로드에는 Python `requests`가 필요합니다.

## 평가 데이터

```bash
r=$(realpath .artifacts)
python tools/fetch_dataset.py locks/ami-audio.json "$r/data/ami-parquet"
uv run --with soundfile --with pyarrow python tools/prepare_ami.py "$r/data/ami-parquet" "$r/data/ami"
python tools/fetch_dataset.py locks/aishell4.json "$r/data/aishell4"
python tools/fetch_dataset.py locks/nsf-audio.json "$r/data/nsf-audio"
python tools/fetch_dataset.py locks/nsf-qa.json "$r/data/nsf-qa"
curl -fL https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip -o "$r/docs/ami-anno.zip"
"$r/env/dixtral/bin/python" tools/prepare_asr.py ami
"$r/env/dixtral/bin/python" tools/prepare_asr.py nsf
```

AMI의 IHM은 혼합 헤드셋, SDM은 첫 번째 배열의 첫 마이크입니다. AMI 음성 32개는 배포 Parquet의 LFS 해시, 각 WAV의 프레임 수와 SHA-256, 공식 회의 목록을 대조했습니다. 기보유 데이터에 대한 `fetch_dataset.py --local`은 원격 배포본과 파일별 해시가 일치할 때에만 원본을 연결합니다.

## 실행 명령

아래 명령은 이 디렉터리에서 실행합니다. 출력 디렉터리에는 실행마다 새 경로를 사용합니다. 경로와 실행 조건을 포함한 원본 로그는 `.artifacts/logs`에 있습니다.

```bash
r=$(realpath .artifacts)
export HF_HUB_CACHE="$r/hub" HF_HUB_OFFLINE=1 PYANNOTE_METRICS_ENABLED=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

"$r/env/community/bin/python" recipes/community_benchmark.py sdm "$r/outputs/new-community-sdm"
"$r/env/diarizen/bin/python" recipes/ami.py diarizen sdm "$r/outputs/new-diarizen-sdm"
"$r/env/nemotron/bin/python" recipes/nemotron.py ihm "$r/outputs/new-nemo-mhm" --latency 30.4
"$r/env/nemotron/bin/python" recipes/nemo_score.py "$r/outputs/new-nemo-mhm"
"$r/env/lseend/bin/python" recipes/lseend_ami.py "$r/outputs/new-lseend-ami"
"$r/env/dicow/bin/python" "$r/src/dicow/inference.py" --dicow-model "$r/models/dicow" --input-folder "$r/src/diarizen/example" --output-folder "$r/outputs/new-dicow-example" --device cpu
"$r/env/dixtral/bin/python" recipes/dixtral_example.py "$r/outputs/new-dixtral-example"
"$r/env/moss/bin/python" recipes/moss.py "$r/src/diarizen/example/EN2002a_30s.wav" "$r/outputs/new-moss-example.json"
"$r/env/moss/bin/python" recipes/moss_release_eval.py aishell "$r/outputs/new-moss-aishell" --aishell-original
bash recipes/spatex.sh regenerated
PYTHONPATH="$r/src/phasecoder" "$r/env/phasecoder/bin/python" recipes/phasecoder_example.py "$r/outputs/new-phase-example.npz"
"$r/env/arraydps/bin/python" recipes/arraydps_prior.py "$r/outputs/new-arraydps-prior.pt"
bash recipes/arraydps_full.sh /path/to/SMS-WSJ "$r/outputs/new-arraydps"
```

SPATEX는 검증한 LibriSpeech test-clean을 `data/libri-verified/LibriSpeech/test-clean`에서 읽습니다. ArrayDPS의 denoiser 예제에는 저자 데모의 SMS-WSJ 혼합음이 필요합니다. 전체 분리 명령은 1,332개 혼합음과 대응하는 early·tail 정답을 먼저 검사합니다. [SPATEX 공식 데이터 설명](https://github.com/Wenanzhi/SPATEX/blob/9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05/docs/DATA_AND_METRICS.md) · [ArrayDPS 저자 음원](https://arraydps.github.io/ArrayDPSDemo/demo_results/mixture/smswsj/0_442c040o_443c040g.wav)

DiCoW와 SPATEX에서 사용하는 LibriSpeech 시험 원음은 OpenSLR 12의 같은 아카이브에서 가져옵니다. 추출 후 다음 명령으로 MD5와 SHA-256, 배포 파일 2,712개를 확인합니다. DiCoW 혼합음 입력 검사는 화자별 원음의 해시와 추론기의 실제 파형을 대조합니다. 3화자 전체 검사는 해당 분할의 화자 마스크 추론 기록이 완성된 뒤 실행합니다. [OpenSLR 배포 체크섬](https://www.openslr.org/resources/12/md5sum.txt)

```bash
python tools/verify_librispeech_archive.py /path/to/test-clean.tar.gz
r=$(realpath .artifacts)
"$r/env/dicow-paper/bin/python" tools/verify_dicow_lsmix_inputs.py 2 --pilot
"$r/env/dicow-paper/bin/python" tools/verify_dicow_lsmix_inputs.py 3
"$r/env/dicow-paper/bin/python" tools/verify_dicow_lsmix_inputs.py 3 --check-clipping
```

## 백업

초기화 전 Git HEAD는 `1422325c48361e3fbfa67538d5831c5edb525ceb`입니다. 백업 디렉터리의 `history.bundle`에는 저장소의 전체 참조가, `tree`에는 기존 작업 파일이, `store.tar.zst`에는 당시 외부 저장소 내용이 들어 있습니다. 복구 시 별도 빈 디렉터리에 Git bundle을 clone하고, 보존할 실험 파일은 그곳에 압축 해제할 수 있습니다.

### 이 장비의 원음 복구

이 장비의 사용자 systemd에는 긴 평가를 다시 시작하는 `official-speech@` 서비스가 등록되어 있습니다. 재시작하면 평가 목록을 복원하고 각 작업의 기존 실행 기록을 확인합니다. GPU 작업은 잠금을 얻은 뒤 시작합니다. 등록된 조건과 개별 실행 로그는 아래 명령으로 확인할 수 있습니다. [작업별 실행 명령](recipes/speech_after_boot.sh) · [서비스 정의](recipes/systemd/official-speech@.service)

```bash
systemctl --user list-unit-files 'official-speech@*.service'
journalctl --user -u official-speech@rsl-independent.service -b
```

AliMeeting 및 VoxConverse의 Community-1 실행은 같은 명령을 다시 호출하면 동일 환경의 완료 녹음과 해시가 맞는지 검사합니다. 별도 환경의 출력은 각자 보존합니다. VoxConverse 원본 WAV가 있으면 파일별 해시를 확인한 뒤 두 환경의 입력으로 다시 연결할 수 있습니다.

```bash
r=$(realpath .artifacts)
"$r/env/data/bin/python" tools/restore_voxconverse_wavs.py --source-wavs /path/to/voxconverse/test
python tools/run_community_benchmark.py alimeeting --device cpu
python tools/run_community_benchmark.py voxconverse --independent --device cpu
```

현재 장비에서는 새로 받은 NSF-QA 원음 160개를 FLAC 및 원래 WAV 헤더로, LOCATA Figure 4 기록 5개를 zstd로 영구 보존합니다. 다음 명령은 재부팅 후 원래 파일 바이트를 복구하고 공식 LFS 또는 원본 ZIP 구성원의 해시와 대조합니다.

```bash
python3 tools/cache_official_audio.py nsf-audio --flac
python3 tools/cache_official_audio.py phase-locata-task3
```

LS-EEND 개발 18개와 시험 16개의 8 kHz 입력은 영구 저장소에 FLAC 및 원래 WAV 헤더로 보존합니다. 아래 명령은 WAV와 zstd 파일을 복원해 최초 실행 때의 SHA-256 두 개를 확인합니다. 입력 34개를 변환할 때도 각 파일을 복원한 뒤 원래 바이트와 대조했습니다.

```bash
python tools/cache_lseend_audio.py ls-ami-main ls-ami-dev
```

두 번째 DiariZen AISHELL-4 실행의 SoX 출력을 복구하려면 아래 명령을 실행합니다. 첫 원음 실행의 FLAC과 보존한 1바이트 단위 PCM 차이로 독립 실행의 FLAC을 복원하고, 전처리 당시의 SHA-256을 대조합니다.

```bash
"$r/env/diarizen-independent/bin/python" tools/cache_sox_renders.py diarizen-independent-aishell4
```

## 조건별 재검증

20개 기존 통과 조건의 원음, 두 실행 환경, 실행 로그, 화자 구간 및 점수 해시를 확인할 수 있습니다. 전체 평가표는 측정값과 독립 실행값에 사전 허용 오차를 적용합니다. 표의 PID는 표를 생성할 때 관측한 추론 프로세스입니다.

```bash
python tools/audit_reference_passes.py
python tools/results.py
```

아래 명령은 LS-EEND의 AMI 개발 회의 한 건에서 상위 EEND 합성음 변환의 영향을 측정합니다. 전체 평가에 채택한 설정은 각 실행의 구성 파일에 기록됩니다.

```bash
r=$(realpath .artifacts)
PATH="$r/tools/sox/usr/bin:$PATH" LD_LIBRARY_PATH="$r/tools/sox/usr/lib/x86_64-linux-gnu" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' "$r/env/lseend/bin/python" recipes/lseend_ami_resampling_probe.py "$r/outputs/new-lseend-ami-sox-probe"
```

## PhaseCoder의 방위각과 원음 검증

아래 명령은 배포 가중치로 독립 방위각 대조와 논문 Figure 4 궤적 대조를 실행합니다. 입력은 새로 확보한 WSJ0 개발 음원과 LOCATA 발행처 원음입니다. RSL 명령은 방위각 검증을 마친 배포 모델에 PCM16의 full-scale 변환을 적용합니다. 모드별 WebRTC 점수는 발화 마스크가 확인될 때까지 진단값으로 기록합니다.

```bash
r=$(realpath .artifacts)
export PYTHONPATH="$r/src/phasecoder" JAX_PLATFORMS=cpu
py="$r/env/phasecoder/bin/python"
"$py" recipes/phasecoder_release_layout.py direction_control "$r/outputs/new-phase-directions"
"$r/env/data/bin/python" tools/prepare_phase_trajectory.py
"$r/env/community/bin/python" tools/phasecoder_figure4.py
"$r/env/data/bin/python" tools/prepare_phase_trajectory.py --recording eval/recording4
"$py" recipes/phasecoder_release_layout.py task3_figure "$r/outputs/new-phase-figure4"
"$py" recipes/phasecoder_release_layout.py task3_figure "$r/outputs/new-phase-figure4-clock" --plot-clock
python tools/verify_phase_figure4_markers.py
raw=$(mktemp -d /dev/shm/phasecoder-figure4-XXXXXX)
"$r/env/data/bin/python" tools/prepare_phase_trajectory.py --recording eval/recording4 --destination "$raw" --required-time --locked-members
"$py" recipes/phasecoder_release_layout.py task3_markers "$r/outputs/phase-figure4-markers-pilot" --pilot --raw-directory "$raw"
"$py" recipes/phasecoder_release_layout.py task3_markers "$r/outputs/phase-figure4-markers-primary" --raw-directory "$raw"
"$r/env/phasecoder-independent/bin/python" recipes/phasecoder_release_layout.py task3_markers "$r/outputs/phase-figure4-markers-independent" --independent --raw-directory "$raw"
"$py" recipes/phasecoder_release_layout.py task3_markers "$r/outputs/phase-figure4-order-pilot" --pilot --paper-mic-order --raw-directory "$raw"
"$py" recipes/phasecoder_release_layout.py task3_markers "$r/outputs/phase-figure4-order-control" --paper-mic-order --raw-directory "$raw"
"$py" recipes/phasecoder_release_layout.py task3_markers "$r/outputs/phase-figure4-tracked-pilot" --pilot --tracked-microphones --raw-directory "$raw"
"$py" recipes/phasecoder_release_layout.py task3_markers "$r/outputs/phase-figure4-tracked-control" --tracked-microphones --raw-directory "$raw"
python tools/verify_phase_figure4_pair.py
"$py" recipes/phasecoder_release_layout.py task3 "$r/outputs/new-phase-task3" --pilot
"$py" recipes/phasecoder_release_layout.py task3 "$r/outputs/new-phase-task3"
"$py" recipes/phasecoder_release_layout.py rsl "$r/outputs/new-phase-rsl" --fractional-pcm
"$r/env/community/bin/python" recipes/phasecoder_rsl_vad_diagnostic.py "$r/outputs/new-phase-rsl" --appendix-grid
"$r/env/community/bin/python" recipes/phasecoder_rsl_spoken_directions.py --run "$r/outputs/new-phase-rsl" --appendix-grid --output "$r/outputs/new-phase-rsl/conditional.json"
"$py" recipes/phasecoder_release_layout.py locata "$r/outputs/new-phase-locata" --fractional-pcm
"$r/env/community/bin/python" recipes/phasecoder_locata_diagnostic.py "$r/outputs/new-phase-locata" --appendix-grid
"$py" recipes/phasecoder_release_layout.py rsl_dev "$r/outputs/new-phase-rsl-development" --fractional-pcm
"$py" recipes/phasecoder_rsl_dev_summary.py "$r/outputs/new-phase-rsl-development" --appendix-grid
```

PhaseCoder의 독립 실행은 `phasecoder-independent` 환경에서 같은 배포 체크포인트와 마이크 순서를 사용합니다. LOCATA Tasks 1·2의 채점에는 SoundFile이 설치된 별도 환경을 사용합니다. 아래 명령은 첫 실행의 녹음별 출력과 독립 실행에서 새로 생성한 출력을 비교합니다.

```bash
py="$r/env/phasecoder-independent/bin/python"
"$py" recipes/phasecoder_release_layout.py locata "$r/outputs/phase-locata-fractional-independent" --fractional-pcm
"$r/env/community-independent/bin/python" recipes/phasecoder_locata_diagnostic.py "$r/outputs/phase-locata-fractional-independent" --appendix-grid
"$r/env/community-independent/bin/python" tools/verify_phase_repeat.py locata
"$py" recipes/phasecoder_release_layout.py rsl "$r/outputs/phase-rsl-fractional-independent" --fractional-pcm
"$py" recipes/phasecoder_rsl_vad_diagnostic.py "$r/outputs/phase-rsl-fractional-independent" --appendix-grid
"$py" recipes/phasecoder_rsl_spoken_directions.py --run "$r/outputs/phase-rsl-fractional-independent" --appendix-grid --output "$r/outputs/phase-rsl-fractional-independent/conditional.json"
"$py" tools/verify_phase_repeat.py rsl
"$py" recipes/phasecoder_release_layout.py task3 "$r/outputs/phase-locata-moving-independent" --independent
"$r/env/community-independent/bin/python" tools/verify_phase_task3.py --independent
```

LOCATA의 기준점 수정 전후를 비교하는 명령입니다. 두 환경의 원음 추론이 끝난 뒤 각 실행의 보존된 확률과 원본 마이크 추적 좌표로 채점합니다.

```bash
for role in '' '-independent'; do
    "$r/env/community$role/bin/python" recipes/phasecoder_locata_diagnostic.py "$r/outputs/phase-locata-fractional$role" --appendix-grid --microphone-centroid
    "$r/env/community$role/bin/python" recipes/phasecoder_locata_diagnostic.py "$r/outputs/phase-locata-fractional$role" --appendix-grid --microphone-centroid --recorded-clock
done
"$r/env/community/bin/python" recipes/phasecoder_locata_diagnostic.py "$r/outputs/phase-locata-fractional-pilot" --pilot --appendix-grid --microphone-centroid --recorded-clock
"$r/env/community/bin/python" tools/verify_phase_centroid.py
python tools/verify_spatex_public_assets.py
```

## 논문 설정으로 실행하는 추가 명령

LS-EEND의 공식 Lightning 평가 진입점은 원저자가 지정한 PyTorch Lightning 1.8.2와 CPU용 PyTorch 1.13.0을 사용합니다. 개발·시험 분할마다 최소 600 MiB의 임시 공간을 사용하며 분할별 원음에서 새 8 kHz 입력을 만듭니다. `--test_from_folder`에는 공식 AMI 체크포인트 하나만 들어갑니다.

```bash
r=$(realpath .artifacts)
uv pip install --python "$r/env/lseend/bin/python" --no-deps --target "$r/env/lseend-lightning-overlay" -r locks/lseend-lightning-overlay.txt
export PYTHONPATH="$r/env/lseend-lightning-overlay" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$r/env/lseend/bin/python" recipes/lseend_official_test_step.py --split dev --full --output "$r/outputs/new-lseend-native-dev"
"$r/env/lseend/bin/python" recipes/lseend_official_test_step.py --split test --full --output "$r/outputs/new-lseend-native-test"
```

독립 Lightning 실행은 별도로 설치한 환경과 패키지 경로를 사용합니다. 프레임별 스트리밍 경로는 같은 원음에서 개발·시험 분할을 처리하고 회의별 로짓과 공식 채점기 결과를 보존합니다.

```bash
"$r/tools/bin/uv" pip install --python "$r/env/lseend-independent/bin/python" --no-deps --target "$r/env/lseend-independent-lightning-overlay" -r locks/lseend-lightning-overlay.txt
for split in test dev; do
    PYTHONPATH="$r/env/lseend-independent-lightning-overlay" "$r/env/lseend-independent/bin/python" recipes/lseend_official_test_step.py --split "$split" --full --output "$r/outputs/new-lseend-native-independent-$split"
    n=16
    if test "$split" = dev; then n=18; fi
    "$r/env/lseend-independent/bin/python" recipes/lseend_oracle_sad.py "$r/outputs/new-lseend-native-independent-$split" "$r/outputs/new-lseend-native-independent-$split-oracle-sad" --expected "$n"
    "$r/env/lseend-independent/bin/python" recipes/lseend_streaming_ami.py "$split"
    "$r/env/lseend-independent/bin/python" tools/verify_lseend_streaming.py "$split"
done
```

아래의 `r` 및 오프라인 환경 변수는 앞의 실행 예와 같습니다. GPU 비교 실행에 사용한 Python과 패키지 버전은 환경별 freeze로 다시 구성할 수 있습니다. 각 명령의 출력 경로는 실행마다 새 경로로 지정합니다.

```bash
export UV=$(command -v uv)
for env in data data-alignment diarizen-gpu spatex-gpu dicow-paper; do bash recipes/frozen_environment.sh "$env"; done
bash recipes/frozen_environment.sh community community-independent
bash recipes/frozen_environment.sh nemotron nemotron-independent
bash recipes/frozen_environment.sh diarizen-gpu diarizen-independent

python tools/fetch_dataset.py locks/nsf-close.json "$r/data/nsf-close"
python tools/fetch_dataset.py locks/moss-movies.json "$r/data/moss-movies"
python tools/fetch_dataset.py locks/moss-aishell.json "$r/data/moss-aishell"
python tools/fetch_dataset.py locks/moss-google.json "$r/data/moss-google"
python tools/fetch_moss_scorer.py
"$r/env/data/bin/python" tools/verify_audio_archive.py ami-sdm
"$r/env/data/bin/python" tools/verify_audio_archive.py rsl2019
"$r/env/data/bin/python" tools/verify_locata.py "$r/data/locata"
"$r/env/data/bin/python" tools/prepare_nemotron.py
"$r/env/data/bin/python" tools/prepare_nsf_mhm.py
"$r/env/data/bin/python" tools/verify_nsf_headsets.py

"$r/env/diarizen-gpu/bin/python" recipes/ami.py diarizen sdm "$r/outputs/new-diarizen-gpu" --diarizen-batch 4
"$r/env/dicow-paper/bin/python" -V
bash recipes/dicow_paper.sh "$r/data/manifests/ami/ami-sdm_cutset_test.jsonl.gz" "$r/outputs/new-dicow-oracle"
"$r/env/data-alignment/bin/python" recipes/dicow_diar_manifest.py "$r/data/manifests/ami/ami-sdm_cutset_test.jsonl.gz" "$r/outputs/new-diarizen-gpu" "$r/data/manifests-diar/ami/new.jsonl.gz"
bash recipes/dicow_paper.sh "$r/data/manifests/ami/ami-sdm_cutset_test.jsonl.gz" "$r/outputs/new-dicow-diar" "$r/data/manifests-diar/ami/new.jsonl.gz"
"$r/env/moss/bin/python" recipes/moss_release_eval.py movies "$r/outputs/new-moss-movies"
"$r/env/moss/bin/python" recipes/moss_release_eval.py movies "$r/outputs/new-moss-movies" --score
PYTHONPATH="$r/src/phasecoder" "$r/env/phasecoder/bin/python" recipes/phasecoder_locata.py "$r/outputs/new-phase-locata"

cut="$r/data/manifests/notsofar1/notsofar1_sdm_eval_set_240629.1_eval_small_with_GT_cutset"
"$r/env/dixtral/bin/python" "$r/src/dixtral/utils/populate_cutset.py" --split eval --qa_dir "$r/data/nsf-qa/qa_annotations" --summary_dir "$r/data/nsf-qa/qa_annotations/summaries" --cutset_path "$cut.jsonl.gz" --output_cutset "${cut}_qa.jsonl.gz"
python tools/dixtral_qa_native.py plan
python tools/run_dixtral_qa.py
python tools/repeat_dixtral.py

python tools/audit_ramc_reference.py
"$r/env/data/bin/python" tools/check_diarizen_test_splits.py
"$r/env/diarizen-gpu/bin/python" tools/audit_ramc_reference.py --pilot --score "$r/outputs/diarizen-ramc"
"$r/env/diarizen-gpu/bin/python" tools/audit_ramc_reference.py --score "$r/outputs/diarizen-ramc"
python tools/verify_diarizen_ami_repeat.py diarizen
python tools/verify_diarizen_ami_repeat.py diarizen-v2
"$r/env/data/bin/python" tools/verify_diarizen_ami_repeat.py diarizen --corpus msdwild
"$r/env/data/bin/python" tools/verify_diarizen_ami_repeat.py diarizen-v2 --corpus msdwild
"$r/env/data/bin/python" tools/verify_diarizen_ami_repeat.py diarizen --corpus nsf
python tools/results.py
python tools/archive_evidence.py
python tools/verify_evidence.py
```

실행 로그, 명령과 출력을 찾으려면 [파일별 색인](evidence/execution-members.json)의 `archive`를 사용합니다. 이 키가 생략된 기록은 [최초 압축 파일](evidence/execution.tar.gz)에 있습니다. [재부팅 후 고정한 누적 압축 파일](evidence/execution-updates.tar.gz)과 이후 변경분도 각각 보존합니다. 새 압축 파일의 이름에는 전체 SHA-256이 들어갑니다. `python tools/verify_evidence.py --archive-only`는 두 고정 파일과 후속 압축 파일들의 SHA-256 및 색인이 가리키는 각 멤버를 검증합니다.

SGLang 공개 Movies/GoogleTime과 논문 Movies/Podcast의 길이 통계, AISHELL-4 20건의 채널별 PCM 해시 대조가 [MOSS 입력 검증표](evidence/inputs/moss-benchmarks.json)에 있습니다. 실험 호스트는 원음 재다운로드가 가능한 GoogleTime 및 NOTSOFAR close-talk 입력 캐시를 `/dev/shm`에 두었습니다. 각 파일의 영구 다운로드 주소와 해시는 Git의 locks에 보존합니다. 완료한 중간 텐서와 단일채널 파형 중 일부는 zstd로 보존하며, 원본 바이트 SHA-256 일치는 압축 해제로 검증합니다.

NOTSOFAR-1 평가의 원거리 마이크 WAV 160개는 합계 1,920,053,440바이트입니다. 이 재현용 캐시에서 FLAC와 원본 WAV 헤더를 사용해 압축 크기를 1,618,515,159바이트에서 1,063,115,269바이트로 줄였습니다. 160개 모두 복원한 WAV가 배포 SHA-256과 일치하고 이전 zstd 파일의 바이트도 재생성할 수 있음을 검사했습니다. `python tools/cache_official_audio.py nsf-audio`가 캐시의 원음 바이트를 다시 확인하고 필요한 로컬 WAV를 복원합니다. [공식 원음 해시](locks/nsf-audio.json)

Community-1의 공식 benchmark에서 발표 당시 모델 배포본과 원음, RTTM, UEM을 읽어 전체 시험 분할을 실행할 수 있습니다. 다음 두 명령은 전체 분할을 채점한 뒤 독립 환경에서 각 분할을 다시 추론합니다. 두 실행의 실측값과 공개값의 차이는 각각 기록합니다. 정상 종료한 분할의 CSV 해시를 다시 확인하고 다음 분할로 넘어갑니다.

```bash
python tools/run_community_benchmark.py sdm ihm ramc msdwild ava alimeeting voxconverse aishell4
python tools/run_community_benchmark.py sdm ihm ramc msdwild ava alimeeting voxconverse aishell4 --independent --prefer-microphone1-wav
"$r/env/community/bin/python" recipes/community_benchmark.py aishell4 "$r/outputs/new-community-aishell-mic1" --device cuda --microphone1-wav
"$r/env/community-independent/bin/python" tools/verify_community_native_trace.py community-benchmark-independent-ava evidence/inputs/community-ava-independent-trace.json --compare-raw-run community-benchmark-ava --compare-rttm
```

## 원본 검증과 회의별 실행

```bash
"$r/env/data/bin/python" tools/verify_alimeeting.py "$r/raw/alimeeting" "$r/data/alimeeting"
"$r/env/community/bin/python" recipes/community_benchmark.py alimeeting "$r/outputs/new-community-ali"
"$r/env/community/bin/python" recipes/community_benchmark.py aishell4 "$r/outputs/new-community-aishell"
"$r/env/dicow-paper/bin/python" recipes/dicow_dataset.py "$r/data/manifests/ami/ami-sdm_cutset_test.jsonl.gz" "$r/outputs/new-dicow-sdm-sessions" --expected 16
"$r/env/dicow-paper/bin/python" recipes/dicow_dataset.py "$r/data/manifests/ami/ami-sdm_cutset_test.jsonl.gz" "$r/outputs/new-dicow-diar-sessions" --diarization "$r/data/manifests-diar/ami/new.jsonl.gz" --expected 16
"$r/env/moss/bin/python" recipes/moss_release_eval.py aishell "$r/outputs/new-moss-aishell" --aishell-original --score
PYTHONPATH="$r/src/phasecoder" "$r/env/phasecoder/bin/python" recipes/phasecoder_rsl.py "$r/outputs/new-phase-rsl"
```

위의 회의별 DiCoW 명령은 녹음 하나의 오류를 추적하는 진단 실행입니다. 전체 재현에는 아래의 배치 실행기를 사용합니다. 원래 manifest의 순서대로 화자 입력을 두 개씩 묶으며, 필요한 경우 다음 회의의 첫 화자와 같은 배치에서 디코딩합니다. 마지막 단계에서 공식 집계 함수가 전체 단어 수와 오류 수로 tcpWER를 계산합니다.

아래 두 명령은 분할별 원본 cutset과 정렬된 화자 마스크가 준비된 뒤 10개 분할의 공식 디코더를 실행합니다. 완료된 그룹은 입력 지문과 결과 CSV를 확인하고 이어서 진행합니다.

```bash
python tools/run_dicow_primary.py oracle
python tools/run_dicow_primary.py aligned
```

전체 분할의 원음 추론과 오류 수 검증을 마치면 `python tools/repeat_dicow.py`가 별도로 설치한 환경에서 같은 분할을 한 번 더 실행합니다. 두 실행 모두 측정값을 남기며 공개값에 대한 허용 오차는 사전에 정한 기준을 사용합니다.

AMI 각 회의에 대해 입력 WAV와 cutset을 확인하고 별도 MeetEval 설치본으로 삽입·삭제·치환 수를 검산할 수 있습니다. 전체 분할의 두 번째 명령은 16개 회의의 추론과 공식 채점 파일이 모두 있는지 먼저 확인합니다.

```bash
"$r/env/dicow-independent/bin/python" tools/verify_dicow_ami_scores.py ihm oracle --native --session EN2002a
"$r/env/dicow-independent/bin/python" tools/verify_dicow_ami_scores.py ihm oracle --native
python tools/verify_dicow_decoder_inputs.py
"$r/env/dicow-independent/bin/python" tools/verify_dicow_emma_score.py ihm oracle --native
# 두 환경의 전체 추론이 끝난 뒤 회의별 전사와 공식 오류 수를 비교합니다.
"$r/env/dicow-paper/bin/python" tools/verify_dicow_ami_scores.py ihm oracle --native --repeat
"$r/env/dicow-independent/bin/python" tools/verify_dicow_emma_score.py ihm oracle --native --repeat
python tools/compare_dicow_ami_runs.py ihm oracle --native
"$r/env/dicow-independent/bin/python" tools/verify_dicow_mixture_references.py --pilot
"$r/env/dicow-independent/bin/python" tools/verify_dicow_mixture_references.py
```

```bash
python tools/fetch_dataset.py locks/ami-dev-ihm.json "$r/data/ami-dev/shards"
"$r/env/data/bin/python" tools/prepare_ami.py "$r/data/ami-dev/shards" "$r/data/ami-dev" --split dev
"$r/env/lseend/bin/python" recipes/lseend_ami.py "$r/outputs/new-lseend-dev" --split dev
python tools/verify_lseend_rosters.py
python tools/fetch_dataset.py locks/voxconverse-audio.json "$r/data/voxconverse"
"$r/env/data/bin/python" tools/prepare_voxconverse.py
"$r/env/data/bin/python" tools/verify_voxconverse_archive.py
"$r/env/data/bin/python" tools/restore_voxconverse_wavs.py --pilot
"$r/env/data/bin/python" tools/restore_voxconverse_wavs.py
"$r/env/community/bin/python" recipes/community_benchmark.py voxconverse "$r/outputs/community-vox-publisher-wav-pilot" --pilot --device cpu
"$r/env/community-independent/bin/python" tools/verify_community_vox_inputs.py
"$r/env/community/bin/python" recipes/community_benchmark.py voxconverse "$r/outputs/new-community-vox"
"$r/env/community/bin/python" tools/verify_diarization_protocol.py
"$r/env/data/bin/python" tools/prepare_ali_mhm.py
"$r/env/data/bin/python" tools/prepare_moss_alimeeting.py
"$r/env/data/bin/python" tools/verify_ali_microphone1.py --with-moss-mean
CUDA_VISIBLE_DEVICES="" "$r/env/moss-independent/bin/python" tools/verify_moss_ali_audio.py
"$r/env/moss/bin/python" recipes/moss_release_eval.py alimeeting "$r/outputs/new-moss-ali"
"$r/env/moss/bin/python" recipes/moss_release_eval.py alimeeting "$r/outputs/new-moss-ali" --score
"$r/env/nemotron/bin/python" recipes/nemo_frontend_compare.py "$r/outputs/new-nemo-frontends.json"
CUDA_VISIBLE_DEVICES="" "$r/env/nemotron/bin/python" recipes/nemo_frontend_compare.py "$r/outputs/new-nemo-full-sdm-frontends.json" --device cpu --full-sdm
"$r/env/nemotron/bin/python" recipes/nemo_frontend_compare.py "$r/outputs/new-nemo-full-sdm-frontends-cuda.json" --device cuda --full-sdm
PYTHONPATH="$r/src/phasecoder" "$r/env/phasecoder/bin/python" recipes/phasecoder_restore_check.py
"$r/env/data/bin/python" recipes/phasecoder_locata_diagnostic.py "$r/outputs/new-phase-locata"
```

RSL2019, VoxConverse, AMI 개발 분할도 이 호스트에서는 재취득 가능한 원음을 RAM에 캐시합니다. 재부팅 후에는 원음 취득 명령을 다시 실행해야 합니다. 코드·가중치·결과·해시는 영구 저장소에 보존합니다.

## 추가 평가 자료와 공식 설정

다음 명령은 고정된 저자 Git 메타데이터와 원음에서 합성 평가 분할을 만듭니다. WHAM! 원음은 ZIP 중앙 디렉터리의 CRC와 대조하며 두 채널의 모든 샘플을 무손실 저장본과 비교합니다. DiCoW의 oracle 실험은 화자별 정답 활동 구간을 입력합니다. 실제 화자 분할 조건에는 같은 녹음에서 추론한 DiariZen 마스크가 필요합니다.

```bash
r=$(realpath .artifacts)
"$r/env/dicow-paper/bin/python" tools/prepare_dicow_mixtures.py librispeechmix
"$r/env/data/bin/python" tools/prepare_wham_test.py
"$r/env/dicow-paper/bin/python" tools/prepare_dicow_mixtures.py librimix
# 기존 cutset이 참조하는 임시 잡음 연장 WAV 복구
"$r/env/dicow-paper/bin/python" tools/restore_dicow_librimix_noise.py 2 --restore-only
"$r/env/dicow-paper/bin/python" tools/restore_dicow_librimix_noise.py 3 --restore-only
"$r/env/dicow-paper/bin/python" tools/verify_dicow_references.py
"$r/env/dicow-paper/bin/python" recipes/dicow_ctc_parity.py
python tools/bootstrap.py ts-asr --compact-ctc
"$r/env/dicow-paper/bin/python" tools/verify_dicow_prefix_workspace.py
export DICOW_COMPACT_CTC=1
"$r/env/dicow-paper/bin/python" recipes/dicow_batches.py "$r/data/manifests/librispeechmix/librispeechmix_cutset_test-clean-1mix.jsonl.gz" "$r/outputs/dicow-lsmix-1-oracle-ctc" --expected 2620 --group-size 32
unset DICOW_COMPACT_CTC
"$r/env/dicow-paper/bin/python" recipes/dicow_batches.py "$r/data/manifests/librispeechmix/librispeechmix_cutset_test-clean-2mix.jsonl.gz" "$r/outputs/new-lsmix2-oracle" --expected 2620
"$r/env/dicow-paper/bin/python" recipes/dicow_batches.py "$r/data/manifests/librimix/librimix_cutset_libri3mix_test-clean_noisy.jsonl.gz" "$r/outputs/new-libri3both-oracle" --expected 3000
"$r/env/diarizen-gpu/bin/python" recipes/ami.py diarizen-v2 sdm "$r/outputs/new-diarizen-v2-sdm" --diarizen-batch 4
"$r/env/data/bin/python" tools/prepare_ava.py --fixed-windows
"$r/env/community/bin/python" tools/verify_ava_windows.py
"$r/env/community/bin/python" recipes/community_benchmark.py ava "$r/outputs/new-community-ava"
```

AVA-AVD 준비 명령은 자료 저자의 고정 커밋과 정답 아카이브를 사용하며, 파일을 내려받아 SHA-256을 확인합니다. 실제 pyannote 배포 평가창은 각 영상의 900·1,200·1,500초부터 300초입니다. Community-1의 채점은 배포 커밋의 `pyannote.audio.__main__.benchmark`가 직렬화 전 Annotation에 직접 적용하는 `DiarizationErrorRate`를 사용합니다. [정답 아카이브](locks/ava-avd.json) · [평가창과 채점기 대조](evidence/inputs/ava-windows.json)

```bash
"$r/env/dicow-paper/bin/python" tools/verify_dicow_mixtures.py
"$r/env/dicow-paper/bin/python" tools/compare_dicow_mixture_audio.py
"$r/env/lseend/bin/python" tools/verify_lseend_scoring.py
"$r/env/data/bin/python" tools/verify_audio_archive.py rsl2019
python tools/fetch_reference_assets.py rsl-vad
JAX_PLATFORMS=cpu "$r/env/phasecoder/bin/python" recipes/phasecoder_release_layout.py rsl "$r/outputs/new-phase-rsl-release"
"$r/env/phasecoder/bin/python" recipes/phasecoder_rsl_vad_diagnostic.py "$r/outputs/new-phase-rsl-release"
"$r/env/phasecoder/bin/python" recipes/phasecoder_release_layout.py rsl_dev "$r/outputs/new-phase-rsl-dev"
"$r/env/phasecoder/bin/python" recipes/phasecoder_rsl_dev_summary.py "$r/outputs/new-phase-rsl-dev"
"$r/env/lseend/bin/python" recipes/lseend_oracle_sad.py "$r/outputs/new-lseend-ami" "$r/outputs/new-lseend-ami-sad" --expected 16
python tools/verify_evidence.py
```

DiCoW의 CTC 메모리 수정은 고정된 TS-ASR 커밋의 별도 체크아웃에 적용합니다. 수정 검산에는 같은 30초 AMI 입력을 사용했습니다. LibriSpeechMix 최초 실패 묶음의 원음 해시와 32개 가설을 독립 설치에서 채점하는 명령은 다음과 같습니다.

```bash
r=$(realpath .artifacts)
python tools/verify_dicow_compact_decodes.py
"$r/env/dicow-independent/bin/python" tools/verify_dicow_compact_decodes.py --group
```

## NOTSOFAR-1 주석 재구성과 독립 실행

아래 명령은 Microsoft 원본 파일 240개의 해시와 DiariZen 훈련 정답 526개를 확인한 뒤, 전체 단일채널 시험 녹음 160개를 독립 환경에서 추론합니다. 과거 실행에서 이미 생성한 RTTM이 있는 경우 동일 명령에 `--resume`을 붙이면 입력·출력 해시를 확인하고 미완료 회의부터 진행합니다.

```bash
r=$(realpath .artifacts)
python tools/bootstrap.py chime-utils
"$r/env/dicow-paper/bin/python" tools/diarizen_nsf_reference.py
"$r/env/dicow-paper/bin/python" tools/verify_diarizen_nsf_eval.py
"$r/env/diarizen-independent/bin/python" recipes/ami.py diarizen nsf "$r/outputs/new-diarizen-independent-nsf" --diarizen-batch 4
bash recipes/frozen_environment.sh dicow-paper dicow-independent
"$r/env/dicow-independent/bin/python" recipes/dicow_ctc_parity.py --output "$r/outputs/new-ctc-independent.json"
```

MOSS v7의 두 입력 지시는 논문 LaTeX에서 추출합니다. Movies 전체 실행은 부록 A.1의 전용 입력 지시를 사용합니다. 각 조건의 score.json에는 협력자 배포 채점 결과와 논문 부록 A.2를 먼저 적용한 문자 단위 결과, 녹음별 해시와 분모가 들어 있습니다.

```bash
python tools/verify_moss_paper.py
"$r/env/moss/bin/python" recipes/moss_release_eval.py google "$r/outputs/new-moss-podcast"
"$r/env/moss/bin/python" recipes/moss_release_eval.py google "$r/outputs/new-moss-podcast" --score
"$r/env/moss-independent/bin/python" recipes/moss_release_eval.py aishell "$r/outputs/new-moss-aishell-independent" --aishell-original
"$r/env/moss-independent/bin/python" recipes/moss_release_eval.py aishell "$r/outputs/new-moss-aishell-independent" --aishell-original --score
```

AISHELL-4의 원본 FLAC 20개와 각 녹음의 8채널 평균은 `tools/verify_moss_aishell_audio.py`로 대조합니다. 두 실행 환경은 `moss-aishell-primary`와 `moss-aishell-independent` 작업에서 각자 원본 FLAC를 읽으며, 모델이 실제로 읽은 float32 파형의 SHA-256을 녹음마다 보존합니다. Podcast는 `python tools/repeat_moss.py`로 독립 실행합니다.

`python tools/repeat_moss.py --movies`는 별도 환경에서 Movies의 800개 원음을 한 번씩 디코딩하고 두 공개 주석으로 채점합니다. `python tools/compare_moss_movie_decodes.py --count 146`은 첫 실행에서 5,120토큰을 모두 쓴 녹음까지 두 실행의 텍스트와 생성 길이를 대조합니다. 전체 독립 채점이 끝나면 `python tools/compare_moss_movie_decodes.py`로 800개 녹음의 오디오·출력 해시와 두 주석의 지표를 검증합니다.

```bash
"$r/env/moss/bin/python" tools/verify_moss_movie_references.py
"$r/env/dicow-paper/bin/python" tools/verify_moss_movies_scorer.py --pilot
"$r/env/dicow-paper/bin/python" tools/verify_moss_movies_scorer.py
"$r/env/dicow-paper/bin/python" tools/verify_moss_serving_comparison.py
"$r/env/moss/bin/python" recipes/moss_release_eval.py movies "$r/outputs/new-moss-movies" --score --movies-untimed
"$r/env/spatex/bin/python" recipes/spatex_demo_verification.py "$r/outputs/new-spatex-author-scenes"
python3 tools/recover_spatex_demo_audio.py --reassembled "$r/outputs/new-spatex-author-scenes"
"$r/env/spatex-gpu/bin/python" recipes/spatex_author_gpu.py "$r/outputs/new-spatex-author-gpu"
"$r/env/spatex/bin/python" tools/verify_spatex_author_metrics.py --run "$r/outputs/new-spatex-author-gpu" --output "$r/outputs/new-spatex-author-gpu/scorer.json"
"$r/env/phasecoder/bin/python" recipes/phasecoder_rsl_spoken_directions.py
```

```bash
"$r/env/data/bin/python" tools/verify_sox_dither.py
CUDA_VISIBLE_DEVICES= "$r/env/diarizen-independent/bin/python" recipes/diarizen_sox_segment_probe.py
"$r/env/lseend/bin/python" tools/compare_lseend_speaker_bounds.py
"$r/env/community/bin/python" tools/verify_community_ami.py sdm
"$r/env/community-independent/bin/python" tools/verify_community_native_trace.py community-native-trace-pilot "$r/outputs/new-community-trace-check.json" --control community-native-pilot
"$r/env/community-independent/bin/python" tools/verify_community_native_trace.py community-benchmark-msdwild evidence/inputs/community-msdwild-native-trace.json --compare-rttm
"$r/env/community-independent/bin/python" tools/check_community_rttm_labels.py --recording 01226
"$r/env/community-independent/bin/python" tools/check_community_rttm_labels.py
CUDA_VISIBLE_DEVICES= "$r/env/nemotron/bin/python" tools/verify_nemo_native_scores.py nemo-ihm-0.32 "$r/outputs/new-nemo-native-score.json"
CUDA_VISIBLE_DEVICES= "$r/env/nemotron/bin/python" tools/compare_nemo_repeat_tensors.py nemo-ali-far-1.04 nemo-independent-ali-far-1.04
python tools/verify_nemo_ali_far_latencies.py
python tools/verify_nemo_nsf_headset_pairs.py
python tools/verify_nemo_public_runs.py
python tools/verify_moss_movie_errors.py
"$r/env/community/bin/python" tools/verify_msd_speaker_assignments.py
python tools/verify_msd_reference_releases.py
```

Dixtral의 독립 환경은 `bash recipes/frozen_environment.sh dixtral-gpu dixtral-independent`로 준비합니다. `python tools/run_dixtral_qa.py`와 `python tools/repeat_dixtral.py`는 각각 공식 네 문항 배치로 첫 실행과 독립 실행을 수행합니다. 독립 실행은 첫 환경의 전체 요약 결과가 생성된 뒤 시작합니다.

Dixtral의 공식 QA 평가 명령은 `+decode_qa=qa_ft`입니다. 아래 명령은 원 배포 순서의 1428–1431번 네 문항을 CPU로 시험한 후 GPU에서 전체 요약과 내용·감정·성별 질문을 수행합니다. 두 환경 모두 요약에 해당하는 1,516개 배치를 먼저 평가하여 160개 원음과 758개 요약의 다섯 참조를 모두 보존합니다. 공개된 정답으로 계산하는 요약 ROUGE-L과 별도로, 세 QA 정확도에는 원 논문의 판정 프롬프트와 질문 목록이 필요합니다. [공식 QA 설정](https://github.com/BUTSpeechFIT/Dixtral/blob/5f5a57f1b99cea3d5cb3bedd80f0efd470b0e453/configs/decode_qa/qa_ft.yaml)

```bash
r=$(realpath .artifacts)
pilot="$r/outputs/dixtral-qa-native-batch-1428-cpu"
python tools/dixtral_qa_native.py plan
"$r/env/dixtral-independent/bin/python" tools/dixtral_qa_native.py tokenizer-check
python tools/dixtral_qa_native_batch.py "$pilot"
if [[ ! -s "$pilot/decode/test/qa_results.json" ]]; then
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= DIXTRAL_PYTHON="$r/env/dixtral-independent/bin/python" \
        bash recipes/dixtral_asr.sh "$pilot/reference.jsonl.gz" "$pilot" qa > "$pilot/decode.log" 2>&1
fi
"$r/env/dixtral-independent/bin/python" tools/dixtral_qa_native.py pilot-check --folder "$pilot"
control="$r/outputs/dixtral-qa-native-single-1428-cpu"
if [[ ! -e "$control" ]]; then
    mkdir "$control"
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= DIXTRAL_PYTHON="$r/env/dixtral-independent/bin/python" \
        bash recipes/dixtral_asr.sh "$pilot/reference.jsonl.gz" "$control" qa-single-control > "$control/decode.log" 2>&1
fi
"$r/env/dixtral-independent/bin/python" tools/dixtral_qa_native.py compare-cpu-batches
"$r/env/dixtral-gpu/bin/python" tools/dixtral_qa_native.py primary
"$r/env/dixtral-independent/bin/python" tools/dixtral_qa_native.py independent
"$r/env/dixtral-independent/bin/python" tools/verify_dixtral_device_effect.py --count 64
```

Dixtral은 `"$r/env/dixtral-gpu/bin/python" recipes/dixtral_qa_batch_probe.py`로 배포 설정의 질문 네 개 묶음과 개별 입력의 오디오 특징·화자 마스크·토큰을 대조합니다. SPATEX는 `python recipes/spatex_repeat.py 3_var_match`로 같은 500개 원음과 방향 좌표에서 별도의 CPU 환경을 검증합니다. 나머지 두 분할은 `4_var_unmatch`, `1_4ch_fixed`입니다.

SPATEX Figure 2는 고정 4마이크의 2초 장면 500개에 방향 단서 오차 0°, ±5°, ±10°, ±15°를 각각 적용합니다. 아래 예는 +5° 장면 하나를 원음부터 실행하고 다른 설치에서 저장된 파형의 지표를 검산한 뒤, 두 환경에서 전체 추론을 수행합니다. `spatex_figure2.py`의 전체 실행은 완료된 오차 조건의 기록과 입력 해시를 확인해 이어갑니다. 결과표에서 5°·10°·15°는 양·음 두 조건을 모두 실행한 후의 평균입니다. [저자 공개 부호별 수치](https://github.com/Wenanzhi/SPATEX/blob/9f9f2b5fe55ddbe15522a45d574526f368a05c48/results/figure2_signed.csv)

```bash
r=$(realpath .artifacts)
official="$r/src/spatex"
pilot="$r/outputs/spatex-figure2-pilot"
scenes="$r/outputs/spatex-regenerated/data/seg_2s/1_4ch_fixed"
mkdir -p "$pilot"
args=(--project_root "$official" --testset "$scenes" --num_samples 1 --output_root "$pilot"
      --label_cache "$pilot/labels.csv" --device cpu --batch_size 1 --n_workers 0)
if [[ ! -s "$pilot/labels.json" ]]; then
    (cd "$official" && "$r/env/spatex/bin/python" -m src.training.eval_doa_preservation --build_label_cache "${args[@]}")
fi
if [[ ! -s "$pilot/waveforms/recordings.json" ]]; then
    SPATEX_WAVEFORMS="$pilot/waveforms" "$r/env/spatex/bin/python" recipes/spatex_figure2.py spatex_variable \
        --pretrain_path "$official/checkpoints/spatex_variable.pt" --offsets 5 "${args[@]}"
fi
python tools/spatex_figure2.py targets
python tools/spatex_figure2.py pilot-check
"$r/env/spatex-gpu/bin/python" tools/verify_spatex_figure2_wave.py
python tools/spatex_figure2.py cuda-pilot --cuda-memory-fraction 0.30
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/spatex-gpu/bin/python" tools/verify_spatex_figure2_wave.py --cuda-pilot
python tools/spatex_figure2.py cuda
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/spatex/bin/python" tools/verify_spatex_figure2_wave.py --cuda-zero-full
for angle in -5 5 -10 10 -15 15; do
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/spatex/bin/python" tools/verify_spatex_figure2_wave.py --cuda-offset "$angle"
done
python tools/spatex_figure2.py cpu
```

SPATEX의 2–8마이크 matched 조건에서는 500개 혼합음과 정답으로 방위차와 5° 이내 보존율을 독립 평가합니다. 처음 공간 지표를 계산한 Python 3.8 환경과 별도의 Python 3.12 설치에서 CPU로 수행하며, 예측한 다채널 파형과 장면별 점수를 저장합니다.

```bash
python tools/spatex_figure2.py matched-pilot
python tools/spatex_figure2.py matched-independent
```

LS-EEND에 입력한 AMI 헤드셋 WAV 34개의 배포 경로와 미러의 파일 SHA-256은 아래 명령으로 검산합니다. 두 번째 명령은 에든버러 배포처에서 파일을 받아 디코딩한 PCM까지 확인합니다.

```bash
.artifacts/env/data/bin/python tools/verify_ami_headset_manifest.py
.artifacts/env/data/bin/python tools/verify_ami_origin.py --split both --channel ihm
```

아래 명령으로 두 Community-1 CPU 환경의 중간 출력, LS-EEND의 두 Kaldi 읽기 방식, Dixtral의 QA 입력 텐서를 대조할 수 있습니다. Community-1에는 새 출력 경로 두 개를 지정합니다. 당시 버전으로 구성한 환경의 패키지 목록은 실행 증거 압축 파일의 `logs/community-september-2025.freeze`에 있습니다.

```bash
r=$(realpath .artifacts)
wav="$r/data/alimeeting/far/R8002_M8002_MS802.flac"
current="$r/outputs/new-community-ali-probe"
historical="$r/outputs/new-community-historical-ali-probe"
CUDA_VISIBLE_DEVICES= "$r/env/community/bin/python" recipes/community_dependency_probe.py "$wav" "$current"
CUDA_VISIBLE_DEVICES= "$r/env/community-september-2025/bin/python" recipes/community_dependency_probe.py "$wav" "$historical"
"$r/env/community/bin/python" tools/compare_community_dependencies.py --current "$current" --historical "$historical" --report "$r/outputs/new-community-stage-comparison.json"
"$r/env/lseend/bin/python" recipes/lseend_kaldi_reader_probe.py
"$r/env/data/bin/python" tools/verify_ami_origin.py --split dev --channel ihm --session IS1008a
"$r/env/data/bin/python" tools/verify_ami_origin.py --split both --channel ihm
"$r/env/lseend/bin/python" recipes/lseend_speaker_limit.py --primary "$r/outputs/new-lseend-dev" --output "$r/outputs/new-ls-dev-limit-pilot"
for split in dev test; do
    primary="$r/outputs/new-lseend-dev"
    if [[ "$split" == test ]]; then primary="$r/outputs/new-lseend-ami"; fi
    "$r/env/lseend/bin/python" recipes/lseend_training_max_eval.py "$split" "$r/outputs/new-ls-$split-training-max" --primary "$primary" --pilot-output "$r/outputs/new-ls-dev-limit-pilot"
done
"$r/env/dixtral-gpu/bin/python" recipes/dixtral_qa_input_parity.py
python tools/verify_arraydps_public_audio.py
```

### ArrayDPS Spatialized WSJ0-Mix

MERL의 원 발화 목록·고정된 방 배치와 원저자 C++ RIR 생성기로 다채널 입력을 준비합니다. `--start`는 MERL spatial test 목록의 0부터 시작하는 인덱스입니다. 999번은 MERL이 검산용 RIR과 8채널 녹음을 함께 배포한 2화자 예제입니다. 설치용 Ubuntu 패키지는 전용 디렉터리에 풉니다. [MERL 배포](https://www.merl.com/research/highlights/deep-clustering) · [확인된 원발화 목록과 해시](evidence/inputs/arraydps-merl-originals.json)

```bash
r=$(realpath .artifacts)
bash recipes/arraydps_official_source.sh
bash recipes/arraydps_gpu_env.sh
"$r/env/data/bin/python" tools/prepare_arraydps_sources.py
python recipes/arraydps_octave_env.py
"$r/env/arraydps-gpu/bin/python" tools/prepare_arraydps_spatial.py --speakers 2 --start 999 --output "$r/data/arraydps/new-merl-check"
"$r/env/arraydps/bin/python" recipes/arraydps_spatial.py "$r/data/arraydps/new-merl-check/0999/mix.wav" "$r/outputs/new-merl-smoke" --device cpu --seed 26000 --smoke
```

원본 설치 환경은 Python 3.8 / PyTorch 1.11입니다. RTX 5080용 별도 환경은 Python 3.12 / PyTorch 2.8입니다. CUDA 커널 가용성과 계산 결과의 차이를 기록합니다. 원본 검산 WAV의 8,192샘플, 두 diffusion step으로 실행한 결과는 smoke 기록입니다. 정식 분리는 같은 실행기에서 전체 음원과 400 step을 사용합니다.

```bash
r=$(realpath .artifacts)
"$r/env/arraydps-gpu/bin/python" tools/prepare_arraydps_spatial_split.py --speakers 2
"$r/env/arraydps-gpu/bin/python" tools/prepare_arraydps_spatial_split.py --speakers 3
```

입력 검증에서는 분리 전 혼합음의 네 지표를 집계하고 원발화 목록, 생성 PCM 및 화자별 점수를 대조합니다.

```bash
for speakers in 2 3; do
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/arraydps-gpu/bin/python" recipes/arraydps_spatial_score.py --speakers "$speakers" --output "$r/outputs/arraydps-${speakers}mix-mixture"
    "$r/env/data/bin/python" tools/verify_arraydps_mixture_split.py --speakers "$speakers"
done
```

Spatialized WSJ0-2Mix의 Table 2 재현은 다음 명령으로 실행합니다. 실제 CUDA 프로세스는 기존 평가와 같은 GPU 잠금을 사용합니다. Table 4·5는 각각 2·3마이크, Table 7은 3화자 4마이크입니다.

```bash
r=$(realpath .artifacts)
py="$r/env/arraydps-gpu/bin/python"
"$py" recipes/arraydps_spatial_benchmark.py --table 2 --output "$r/outputs/arraydps-table2-primary" --python "$py"
OPENBLAS_NUM_THREADS=1 "$py" recipes/arraydps_spatial_score.py --speakers 2 --trials "$r/outputs/arraydps-table2-primary" --output "$r/outputs/arraydps-table2-scores"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$py" tools/verify_arraydps_author_trials.py --with-local-trials "$r/outputs/arraydps-table2-primary" --output "$r/outputs/arraydps-author-and-local-five.json"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$py" tools/verify_arraydps_author_trials.py --channels 3 --with-local-trials "$r/outputs/arraydps-table5-primary" --output "$r/outputs/arraydps-three-channel-trials.json"
"$py" tools/verify_arraydps_first_observations.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$py" tools/arraydps_iva_first_observations.py --device cuda
```

동일한 원음과 시드에서 저자 README의 설정을 대조한 명령입니다. 두 설정은 별도 디렉터리에 저장합니다.

```bash
wav="$r/data/arraydps/merl-2mix-test/0000/mix.flac"
"$py" recipes/arraydps_spatial.py "$wav" "$r/outputs/arraydps-readme-example" --device cuda --seed 200400000 --release-readme
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$py" tools/compare_arraydps_runtime.py --output "$r/outputs/new-arraydps-readme-comparison.json"
```

채점기는 기준 마이크로 투영한 추정치 5개를 독립 저장하고 네 지표를 측정합니다. 공개 구현이 제공하는 SI-SDR의 화자 배정과 문헌에 대응하는 Vincent SDR·협대역 PESQ·확장 STOI를 사용합니다. 원 저자의 미공개 채점 버전 및 순열 규칙은 전체 혼합음 기준점으로 대조합니다. [Vincent SDR 구현](https://github.com/mir-evaluation/mir_eval/blob/main/mir_eval/separation.py) · [협대역 PESQ](https://github.com/ludlows/PESQ) · [확장 STOI](https://github.com/mpariente/pystoi)

REPERE와 Ego4D의 공개 주석·분할 검산은 `.artifacts/env/community/bin/python tools/verify_repere_ego_protocols.py`로 실행합니다. 보존한 DiariZen의 초기 AISHELL PCM24 대조 파일은 `python tools/restore_aishell_ffmpeg_control.py`로 공식 멀티채널 입력에서 다시 생성할 수 있습니다. 20개 모두 원래 FLAC 파일의 SHA-256과 바이트 단위로 대조했습니다. [배포 접근 조건](evidence/ACCESS.md)

AVA-AVD 저자 경계의 클립은 `.artifacts/env/data/bin/python tools/verify_ava_clip_pcm.py`로 같은 영상의 고정창과 비교하고 원래 바이트를 복원합니다. `python tools/cache_official_audio.py ava-avd`는 원본 주석 아카이브를 SHA-256으로 검증하고 무손실 압축에서 다시 엽니다. LS-EEND 양쪽 AMI 실행 경로의 파일별 출력 검증은 `.artifacts/env/lseend/bin/python tools/verify_lseend_native.py dev`와 같은 명령의 `test` 인자로 실행합니다.

MOSS Movies 800개 전체의 원본 PCM과 Whisper 입력 특징은 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/moss/bin/python tools/verify_moss_movie_features.py --device cpu`로 비교합니다. `--pilot`은 첫 클립과 생성 상한에 도달한 클립을 검사합니다. DiariZen의 AliMeeting 두 실행은 `.artifacts/env/data/bin/python tools/verify_diarizen_ami_repeat.py diarizen --corpus alimeeting`으로 대조합니다.

같은 MOSS 명령에 `--device cuda`를 지정하면 배포 함수의 bfloat16 자동 정밀도를 적용합니다. 반복 출력 클립의 입력 특징만 교체하는 명령은 `.artifacts/env/moss/bin/python tools/probe_moss_generation.py .artifacts/outputs/new-movies-frontend-prefix.json --serving-cpu-features`입니다. Dixtral의 160개 녹음에 연결된 전체 질문과 참조 대조는 `python tools/verify_dixtral_eval_roster.py`로 실행합니다.


Dixtral 요약 전체 실행의 3,790개 참조 점수와 공식 화자 마스크의 원본 발화 경계는 다음 명령으로 검증합니다.

```bash
r=$(realpath .artifacts)
python tools/verify_dixtral_summary_score.py "$r/outputs/dixtral-summary-complete" evidence/inputs/dixtral-summary-rouge.json
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 "$r/env/dixtral-gpu/bin/python" tools/verify_dixtral_speaker_masks.py
python tools/verify_dixtral_questions.py --pilot
```

MOSS Podcast의 문자 오류와 전사 종료 지점은 아래 명령으로 검산합니다. Edlib의 전역 문자 정렬에서 삽입·삭제·치환을 집계하고, 화자 순열별 문자 오류를 다시 계산해 배포 채점기의 녹음별 결과와 대조합니다. 첫 번째 명령은 Linux x86-64와 CPython 3.12용 진단 모듈을 별도 경로에 설치합니다. 추론 토큰을 기록하는 코드의 최소 검증은 Movies의 기존 96토큰과 새 원음 디코딩을 대조합니다.

```bash
r=$(realpath .artifacts)
"$r/tools/bin/uv" pip install --no-deps --only-binary :all: --python "$r/env/moss/bin/python" --target "$r/env/edlib-alignment-overlay" --require-hashes -r locks/podcast-alignment-linux-cp312.txt
"$r/env/moss/bin/python" tools/verify_moss_podcast_extent.py --pilot
"$r/env/moss/bin/python" tools/verify_moss_podcast_extent.py
"$r/env/moss-independent/bin/python" recipes/moss_release_eval.py google "$r/outputs/moss-google-independent" --score --pilot-score
"$r/env/moss-independent/bin/python" tools/verify_moss_podcast_extent.py --independent --pilot
"$r/env/moss-independent/bin/python" tools/verify_moss_podcast_extent.py --independent
"$r/env/moss/bin/python" tools/verify_moss_token_receipt.py
```

## 중단된 실행 복구

이 장비의 메모리 디스크에는 내려받은 원음의 일부가 있습니다. 재부팅 후 아래 명령으로 이번 재구축에서 기록한 매니페스트와 SHA-256을 복구합니다. VoxConverse의 WAV는 배포처 ZIP에서 읽고 당시 추론 FLAC을 복원합니다. NOTSOFAR 헤드셋은 다른 공개 버전의 파일도 고정된 릴리스의 SHA-256과 일치할 때 사용할 수 있습니다. 공유 데이터는 읽기 전용으로 사용합니다.

```bash
r=$(realpath .artifacts)
python tools/restore_recorded_manifests.py
"$r/env/data/bin/python" tools/prepare_voxconverse.py --references-only
"$r/env/data/bin/python" tools/verify_voxconverse_archive.py --restore-inputs
python tools/restore_nsf_close.py /home/yereum/proj/multi-speaker/own/data/notsofar/raw/benchmark-datasets/eval_set/240825.1_eval_full_with_GT
python tools/fetch_dataset.py locks/nsf-close.json "$r/data/nsf-close"
"$r/env/data/bin/python" tools/prepare_nsf_mhm.py
```

ArrayDPS의 재생성 중에는 `recipes/arraydps_spatial_benchmark.py`에 `--verify-restored-inputs`를 추가할 수 있습니다. 이 옵션은 이번 재구축에서 만든 3,000개 원본 목록을 검증한 뒤, 복원되는 순서대로 각 혼합음·정답의 SHA-256과 원발화·공간 응답 식별자를 대조합니다. 완료된 추론은 출력 파형의 해시와 seed를 확인합니다.

DiCoW는 각 회의 또는 혼합음 묶음의 완료 기록과 오류 수를 확인한 다음 미완료 묶음에서 실행을 잇습니다. RSL 개발 자료를 스트리밍하는 동안 기존에 검증한 시험 WAV 80개도 같은 배포본에서 복구할 수 있습니다.

```bash
python tools/run_dicow_primary.py oracle --wait-inputs
python tools/run_dicow_primary.py aligned --wait-inputs
JAX_PLATFORMS=cpu "$r/env/phasecoder/bin/python" recipes/phasecoder_release_layout.py rsl_dev "$r/outputs/phase-rsl-dev-fractional" --fractional-pcm --restore-test-inputs
"$r/env/phasecoder/bin/python" recipes/phasecoder_rsl_dev_summary.py "$r/outputs/phase-rsl-dev-fractional" --appendix-grid
JAX_PLATFORMS=cpu "$r/env/phasecoder-independent/bin/python" recipes/phasecoder_release_layout.py rsl_dev "$r/outputs/phase-rsl-dev-fractional-independent" --fractional-pcm
"$r/env/phasecoder-independent/bin/python" recipes/phasecoder_rsl_dev_summary.py "$r/outputs/phase-rsl-dev-fractional-independent" --appendix-grid
"$r/env/phasecoder-independent/bin/python" tools/verify_phase_dev_repeat.py
```

`python tools/results.py --model nemotron`은 해당 모델의 현재 원음 실행 기록을 전부 재검증해 결과표를 갱신합니다. 다른 모델의 행은 이번 재구축에서 마지막으로 검증한 측정값을 유지합니다. 전체 검증에는 인수 없이 `python tools/results.py`를 사용합니다.

## DIHARD III 공개 예제

LDC2022S14가 공개한 FLAC·RTTM·SAD를 검증하고 DH_EVAL_0002 한 건을 실행합니다. Community-1과 DiariZen은 원래 16 kHz 신호를 사용합니다. LS-EEND는 DIHARD III용 가중치와 공식 8 kHz 평가 구성을 사용합니다. CPU의 NeMo는 배포 평가 프로그램의 기본 정밀도를 따릅니다. 아래 명령은 새 출력 경로에 기록합니다.

```bash
r=$(realpath .artifacts)
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYANNOTE_METRICS_ENABLED=0
"$r/env/data/bin/python" tools/prepare_dihard_catalog.py
"$r/env/community/bin/python" recipes/community_benchmark.py dihard3-sample "$r/outputs/new-community-dihard3-sample" --device cpu
for model in diarizen diarizen-v2; do
    "$r/env/diarizen/bin/python" recipes/ami.py "$model" dihard3-sample "$r/outputs/new-$model-dihard3-sample"
done
for env in lseend lseend-independent; do
    out="$r/outputs/new-$env-dihard3-sample"
    PYTHONPATH="$r/env/$env-lightning-overlay" "$r/env/$env/bin/python" recipes/lseend_official_test_step.py --split dihard3-sample --output "$out"
    PYTHONPATH="$r/env/$env-lightning-overlay" "$r/env/$env/bin/python" recipes/lseend_oracle_sad.py "$out" "$out-oracle-sad" --expected 1
done
for latency in 30.4 1.04 0.64 0.32; do
    name="new-nemo-dihard3-sample-$latency"
    "$r/env/nemotron/bin/python" recipes/nemotron.py dihard3-sample "$r/outputs/$name" --latency "$latency" >"$r/logs/$name.log" 2>&1
    "$r/env/nemotron/bin/python" recipes/nemo_score.py "$r/outputs/$name"
    "$r/env/nemotron/bin/python" tools/verify_nemo_native_scores.py "$name" "$r/outputs/$name/canonical-score.json"
done
```


## Dixtral QA 체크포인트의 전사 평가

Dixtral 논문 Table 3의 마지막 행은 QA 미세조정 체크포인트로 정답 화자 구간을 주고 전사한 cpWER입니다. 아래 명령은 저자의 `configs/decode/qa_ft.yaml`과 ASR 평가 진입점을 사용합니다. AMI 원거리 시험회의는 공식 도구의 300초 설정으로 분할합니다. 각 실행은 녹음 원음, 화자 마스크, 전사, 공식 채점 결과를 거칩니다. 완료된 묶음은 원본 목록과 출력 해시를 확인하고 이어서 실행합니다. 전체 원음의 추론과 채점은 묶음 단위로 이어지며 원래의 2개 화자 입력 배치 순서를 유지합니다. Mixer 6에는 별도로 채널 4 평가 원음과 대응 주석이 필요합니다.

```bash
r=$(realpath .artifacts)
"$r/env/dixtral-gpu/bin/python" tools/verify_dixtral_asr_protocol.py
python tools/run_dixtral_asr.py lsmix-1 nsf ami-sdm lsmix-2 lsmix-3
python tools/run_dixtral_asr.py lsmix-1 nsf ami-sdm lsmix-2 lsmix-3 --independent
python tools/results.py --model dixtral
```

DiCoW의 배치 순서와 수정된 AMI·LibriSpeechMix 실행은 아래 명령으로 검증합니다. `--native`를 지정한 AMI 검산은 보존한 manifest의 순서를 따르는 공식 로더로 처리한 결과를 읽습니다. LibriSpeechMix는 저자 준비 명령을 다시 실행하면 화자 배치가 달라질 수 있어 두 환경 모두 같은 manifest를 읽습니다. 기존에 실행한 그룹 중 화자 조합과 입력이 같은 그룹은 `reused-group.json`에 출처를 남깁니다.

```bash
r=$(realpath .artifacts)
"$r/env/dicow-paper/bin/python" tools/verify_dicow_cutset_generation.py
"$r/env/dicow-paper/bin/python" tools/verify_dicow_batch_order.py
python tools/verify_dicow_native_pair.py --prepare
DICOW_COMPACT_CTC=1 "$r/env/dicow-paper/bin/python" recipes/dicow_batches.py \
    "$r/data/manifests/librispeechmix/native-order-first-pair.jsonl.gz" "$r/outputs/dicow-native-order-pilot" --expected 2 --group-size 2
python tools/verify_dicow_native_pair.py
DICOW_COMPACT_CTC=1 python tools/run_dicow_primary.py oracle --datasets ami-ihm lsmix-1 --wait-inputs
"$r/env/dicow-independent/bin/python" tools/verify_dicow_ami_scores.py ihm oracle --native
"$r/env/dicow-independent/bin/python" tools/verify_dicow_emma_score.py ihm oracle --native
```

## 추가 실행 검증

DiCoW의 입력 특징 재사용을 검증하려면 다음 명령을 사용합니다. 파일럿 디코딩의 출력 디렉터리는 새 경로여야 합니다. 같은 디렉터리에 완료된 파일럿이 있으면 검증 명령으로 기존 두 실행을 대조할 수 있습니다.

```bash
r=$(realpath .artifacts)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/dicow-paper/bin/python" recipes/dicow_feature_cache_probe.py
DICOW_COMPACT_CTC=1 DICOW_CACHE_CUT_FEATURES=1 DICOW_CUDA_MEMORY_FRACTION=.48 bash recipes/dicow_paper.sh "$r/data/manifests/ami/pilot.jsonl.gz" "$r/outputs/dicow-feature-cache-ami-pilot"
python tools/verify_dicow_compact_decodes.py --feature-cache
DICOW_COMPACT_CTC=1 python tools/run_dicow_primary.py oracle --datasets lsmix-2 --cache-cut-features
```

PhaseCoder의 이동 음원 기준 각도와 ArrayDPS의 첫 번째 5회 추론 묶음은 다음 명령으로 대조합니다. ArrayDPS에서 두 환경은 서로 다른 시드를 사용합니다. 녹음별 분리·채점 결과와 확률적 변동은 전체 분할과 별도로 보존합니다.

```bash
r=$(realpath .artifacts)
python tools/verify_phase_moving_centroid.py --pilot
python tools/verify_phase_moving_centroid.py
py="$r/env/arraydps-independent/bin/python"
"$py" recipes/arraydps_spatial_benchmark.py --table 2 --python "$py" --output "$r/outputs/arraydps-table2-independent" --independent --through-index 0 --verify-restored-inputs
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$py" recipes/arraydps_spatial_score.py --speakers 2 --count 1 --trials "$r/outputs/arraydps-table2-independent" --output "$r/outputs/arraydps-table2-independent-first-scores"
"$py" tools/verify_arraydps_table2_draws.py
python tools/audit_reference_passes.py
```

### LOCATA 마이크 실측 좌표와 원음 검산

정적 녹음마다 공식 위치 파일의 회전행렬로 마이크 1–8의 좌표를 배열 좌표계로 변환합니다. 첫 환경은 같은 환경의 파일럿 한 건을 이어 쓰고, 두 번째 환경은 31건 모두를 원음부터 처리합니다.

```bash
r=$(realpath .artifacts)
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$r/env/phasecoder/bin/python" recipes/phasecoder_release_layout.py locata "$r/outputs/phase-locata-tracked-pilot" --pilot --fractional-pcm --tracked-microphones
"$r/env/phasecoder/bin/python" recipes/phasecoder_release_layout.py locata "$r/outputs/phase-locata-tracked" --fractional-pcm --tracked-microphones --reuse-pilot "$r/outputs/phase-locata-tracked-pilot"
"$r/env/phasecoder-independent/bin/python" recipes/phasecoder_release_layout.py locata "$r/outputs/phase-locata-tracked-independent" --fractional-pcm --tracked-microphones
for suffix in '' '-independent'; do
    "$r/env/community$suffix/bin/python" recipes/phasecoder_locata_diagnostic.py "$r/outputs/phase-locata-tracked$suffix" --appendix-grid --microphone-centroid --recorded-clock
done
python tools/verify_phase_tracked_geometry.py
python tools/verify_phase_static_roster.py
"$r/env/data/bin/python" tools/verify_ami_origin.py --split both --channel ihm
"$r/env/data/bin/python" tools/verify_arraydps_mixture_split.py --speakers 2 --verify-restored
```

LOCATA 이동 화자 원음은 공식 ZIP의 멤버 해시를 확인한 후 모델에 입력합니다. 첫 명령으로 측정한 녹음은 같은 환경의 후속 전체 실행에서 해시를 확인해 이어 씁니다.

```bash
"$r/env/phasecoder/bin/python" recipes/phasecoder_release_layout.py task3 "$r/outputs/phase-task3-tracked" --pilot --tracked-microphones
"$r/env/phasecoder/bin/python" recipes/phasecoder_release_layout.py task3 "$r/outputs/phase-task3-tracked" --tracked-microphones
"$r/env/phasecoder-independent/bin/python" recipes/phasecoder_release_layout.py task3 "$r/outputs/phase-task3-tracked-independent" --independent --tracked-microphones
python tools/verify_phase_tracked_geometry.py --moving
python tools/verify_lseend_ami_errors.py
python tools/verify_dixtral_judge_history.py
```

GI-DOAEnet와 Dixtral의 과거 커밋까지 검색하려면 해당 소스 체크아웃에서 `git rev-parse --is-shallow-repository`를 확인한 뒤 얕은 저장소에만 `git fetch --unshallow --filter=blob:none --tags origin`을 실행합니다.

### LOCATA 발화 시각과 LS-EEND 연산 환경 검증

LOCATA 조직위의 시각 변환 루프를 실행한 뒤 PhaseCoder의 두 원음 실행에서 각각 점수를 계산합니다. `r`은 이 디렉터리의 `.artifacts`가 가리키는 경로입니다.

```bash
r=$(realpath .artifacts)
py="$r/env/arraydps-gpu/bin/python"
"$py" tools/prepare_phase_locata_challenge_vad.py --pilot
"$py" tools/prepare_phase_locata_challenge_vad.py
for run in phase-locata-tracked phase-locata-tracked-independent; do
    "$py" recipes/phasecoder_locata_diagnostic.py "$r/outputs/$run" --appendix-grid --microphone-centroid --recorded-clock --challenge-vad-dir "$r/outputs/phase-locata-challenge-clock"
done
"$py" tools/prepare_phase_locata_challenge_vad.py --compare
```

LS-EEND의 기존 AMI 개발 평가 환경으로 원음에서 특징을 추출하고, 같은 특징과 가중치를 CPU와 CUDA에서 비교합니다.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/lseend/bin/python" recipes/lseend_backend_probe.py prepare
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$py" recipes/lseend_backend_probe.py cpu
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$py" recipes/lseend_backend_probe.py cuda --cuda-fraction .27
"$py" recipes/lseend_backend_probe.py summarize
python tools/verify_lseend_ami_release.py
```

LS-EEND의 librosa 경계 처리 비교는 위에서 준비한 IS1008a의 원본 WAV와 기준 특징을 사용합니다. 공개 wheel을 별도 디렉터리에 설치한 뒤 두 특징과 화자 활동 결정을 비교합니다.

```bash
overlay="$r/staging/lseend-frontend-versions"
mkdir -p "$overlay"
url=$(python -c 'import json; print(json.load(open("locks/lseend-librosa-probe.json"))["url"])')
wheel="$overlay/librosa-0.8.1-py3-none-any.whl"
curl -fL "$url" -o "$wheel"
sha256sum -c <<< "fd381e2d7067d4d4cf7691f2ef3620ef62a8aa6445dcf407e3328254692f742a  $wheel"
"$r/env/lseend/bin/python" -m pip install --no-deps --target "$overlay/0.8.1" "$wheel"
PYTHONPATH="$overlay/0.8.1" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/lseend/bin/python" recipes/lseend_frontend_padding_probe.py
```

ArrayDPS에서 이미 채점한 첫 다섯 시험 혼합음은 저자의 공개 파형과 직접 대조할 수 있습니다. 배포 가상 음원을 기준 채널로 투영하고 네 가지 지표를 각각 집계합니다.

```bash
for idx in 1 2 3 4; do
    name=$(printf 'arraydps-author-five-draws-%04d' "$idx")
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$py" tools/verify_arraydps_author_trials.py --author-index "$idx" --output "evidence/inputs/$name.json"
done
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$py" tools/compare_arraydps_demo_prefix.py
```


MOSS Movies의 화자별 오류를 두 정답 배포본 사이에서 비교하고, 출력 상한에 도달한 원음 한 건의 지시문 효과를 검증합니다.

```bash
r=$(realpath .artifacts)
"$r/env/moss/bin/python" tools/verify_moss_movies_speaker_errors.py --pilot
"$r/env/moss/bin/python" tools/verify_moss_movies_speaker_errors.py
flock "$r/large-gpu.lock" "$r/env/moss/bin/python" recipes/moss_movies_prompt_control.py
```

PhaseCoder의 RSL2019 개발 원음 일부가 이미 있다면 배포 파일에서 읽은 SHA-256과 대조하고 독립 환경에서 추론할 수 있습니다. `raw`는 `100cm`, `150cm` 녹음이 있는 `RSL2019` 경로입니다.

```bash
out="$r/outputs/phase-rsl-dev-local-independent"
py="$r/env/phasecoder-independent/bin/python"
JAX_PLATFORMS=cpu "$py" recipes/phasecoder_release_layout.py rsl_dev_local "$out-pilot" --pilot --fractional-pcm --raw-directory "$raw"
JAX_PLATFORMS=cpu "$py" recipes/phasecoder_release_layout.py rsl_dev_local "$out" --fractional-pcm --raw-directory "$raw"
python tools/verify_phase_rsl_local_members.py "$raw"
```

DiCoW의 중간 저장은 두 화자씩 생성한 정수 토큰·라벨과 입력 특징·마스크를 묶어 검증합니다. 독립 환경은 별도의 디렉터리에 자체 생성한 토큰을 저장합니다. 아래 명령은 AMI 복구 실험과 이미 양쪽 설치에서 원음 추론을 마친 LibriSpeechMix 앞부분을 대조합니다.

```bash
python tools/verify_dicow_batch_checkpoints.py
python tools/verify_dicow_lsmix_independent.py --count 128
```

PhaseCoder의 RSL2019 재생 채널과 원시 마이크의 신호 레벨은 복원한 시험 WAV 80개에서, ArrayDPS의 가이던스 기울기는 동일한 원음과 첫 확산 입력에서 검증합니다.

```bash
r=$(realpath .artifacts)
"$r/env/phasecoder-independent/bin/python" tools/verify_phase_rsl_playback.py
py="$r/env/arraydps-independent/bin/python"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$py" recipes/arraydps_guidance_control.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$py" recipes/arraydps_guidance_control.py --release-guidance
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$py" recipes/arraydps_guidance_control.py --compare
```

Dixtral의 네 문항 CUDA 파일럿에서 원음, 배포 가중치, Hydra 설정, 채점 전 답변을 검증합니다. 블록 단위 전송 경로는 `DIXTRAL_DECODER_PLACEMENT=staged`와 `DIXTRAL_CUDA_MEMORY_FRACTION`으로 선택합니다. 기본 실행은 단독 GPU 평가입니다.

```bash
r=$(realpath .artifacts)
"$r/env/dixtral-independent/bin/python" tools/verify_dixtral_placement.py
DIXTRAL_DECODER_PLACEMENT=staged DIXTRAL_CUDA_MEMORY_FRACTION=0.39 \
    "$r/env/dixtral-gpu/bin/python" tools/dixtral_qa_native.py primary --gpu-lock "$r/arraydps-first-trial-side.lock" --while-process "$compatible_gpu_pid"
```

재시작 서비스는 실행 시 읽은 스크립트 전체를 메모리에 보존합니다. 실행 도중 파일이 길어지면서 완료된 SPATEX 채점 뒤에 변경된 명령의 일부를 다시 읽은 경우를 확인했고, 수정 후 같은 완료 기록의 검증 서비스가 정상 종료됐습니다. [이전 오류와 종료 코드](evidence/inputs/speech-launcher-snapshot-control.json)

RSL2019 녹음 저자의 각도 격자와 PhaseCoder의 출력 각도를 비교하려면 저자 페이지를 아래 고정 커밋에서 받아 80개 시험 원음과 대조합니다.

```bash
r=$(realpath .artifacts)
curl -fL https://raw.githubusercontent.com/bidishasharma/bidishasharma.github.io/ed2de1903f5afd2df5e1eac5e68661b575627438/RSL2019/index.html -o "$r/docs/rsl-corpus-authors.html"
"$r/env/phasecoder-independent/bin/python" tools/verify_phase_rsl_roster.py
```

ArrayDPS Table 2의 원래 순서에서 처음 10개 혼합음의 환경별 5회 샘플과 공식 선택 기준을 대조합니다.

```bash
"$r/env/arraydps-independent/bin/python" tools/verify_arraydps_paired_prefix.py
```

WHAM! 시험 원음의 기준은 저자 S3 ZIP과 원래 WAV의 SHA-256입니다. 고정한 보조 배포본의 파일도 이 해시와 무손실 추론 입력 해시가 모두 맞을 때 복구에 사용합니다. 복구한 입력은 작업 디스크와 메모리 디스크에서 같은 SHA-256으로 검증합니다.

```bash
r=$(realpath .artifacts)
python tools/fetch_dataset.py locks/wham-subset-input-mirror.json "$shard_dir"
"$r/env/data/bin/python" tools/restore_wham_authenticated_mirror.py "$shard_dir" --pilot
"$r/env/data/bin/python" tools/restore_wham_authenticated_mirror.py "$shard_dir"
python tools/cache_wham_test.py
```

DiCoW 공식 디코더의 CUDA 재귀 연산은 다음 명령으로 별도 체크아웃에 구성합니다. 원음 파일럿이 기록한 CTC 코드와 커널 SHA-256이 일치하면 새로운 공식 배치 그룹에서 이 경로를 사용합니다. 이미 토큰을 저장한 그룹은 해당 그룹의 실행 환경을 유지합니다. 원래 연산은 `DICOW_CUDA_CTC=0`으로 선택할 수 있습니다.

```bash
r=$(realpath .artifacts)
python tools/bootstrap.py --cuda-ctc ts-asr
"$r/env/dicow-paper/bin/python" tools/verify_dicow_ctc_recurrence.py
"$r/env/dicow-paper/bin/python" tools/verify_dicow_cuda_ctc_pilots.py
"$r/env/dixtral-gpu/bin/python" tools/dixtral_qa_native.py audit-progress
"$r/env/arraydps-independent/bin/python" tools/verify_arraydps_same_seed_pair.py
```

LS-EEND 저자의 4화자 예측과 STFT 경계 처리를 비교하려면 앞 절의 librosa 0.8.1 설치를 사용합니다. 저자가 배포한 컴파일 결과는 별도의 CPython 3.9에서 검사합니다.

```bash
PYTHONPATH="$r/staging/lseend-frontend-versions/0.8.1" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/lseend/bin/python" recipes/lseend_released_padding_control.py
UV_PYTHON_INSTALL_DIR="$r/staging/lseend-upstream-python" "$r/tools/bin/uv" python install --no-bin 3.9.25
"$r/staging/lseend-upstream-python/cpython-3.9.25-linux-x86_64-gnu/bin/python3.9" tools/verify_lseend_release_bytecode.py
```

장비 재시작 뒤 AMI 개발 분할의 16 kHz WAV가 필요하면 무손실 혼합 헤드셋 FLAC 디렉터리로부터 다음 명령으로 복원합니다. 회의마다 에든버러 배포본의 WAV SHA-256과 PCM SHA-256을 모두 확인합니다.

```bash
"$r/env/data/bin/python" tools/restore_ami_dev_ihm.py "$ami_ihm_dev_flac_dir"
```

공식 네 문항 배치에서 원음과 화자 마스크가 실제로 같은지는 다음 명령으로 확인할 수 있습니다. 첫 32문항에서 공식 입력 특징과 마스크를 직접 비교합니다. `DIXTRAL_AUDIO_CACHE=verify`는 같은 입력에서 오디오 인코더 출력을 다시 계산해 비교하는 진단 옵션입니다. 실험용 캐시는 현재 프로세스의 모델에만 적용됩니다. [입력별 SHA-256](evidence/inputs/dixtral-qa-acoustic-inputs.json)

```bash
r=$(realpath .artifacts)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 "$r/env/dixtral-independent/bin/python" tools/verify_dixtral_qa_acoustic_inputs.py
```

SPATEX 저자 데모의 목표 발화, 재생성 목록과 다른 발화가 선택되는 단계, ArrayDPS에서 같은 시드의 두 CUDA 실행이 갈라지는 단계를 다음과 같이 검산합니다. SPATEX 명령은 공식 생성기의 입력 디렉터리에 검증된 LibriSpeech 시험 분할을 사용합니다.

```bash
r=$(realpath .artifacts)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$r/env/spatex/bin/python" tools/verify_spatex_demo_utterances.py
"$r/env/spatex/bin/python" tools/verify_spatex_demo_source_band.py
"$r/env/spatex/bin/python" tools/verify_spatex_source_roster.py
"$r/env/arraydps-independent/bin/python" tools/verify_arraydps_guidance_prefix.py step
```

DiCoW의 AMI·NOTSOFAR 나머지 조건과 7개 혼합 분할의 예측 화자 마스크 조건은 다음 실행 경로를 사용합니다. 독립 실행기는 공식 배치 순서와 첫 환경의 완료 증거를 검산한 조건부터 각 원음을 전사합니다.

```bash
bash recipes/speech_after_boot.sh dicow-meetings-primary
bash recipes/speech_after_boot.sh dicow-aligned-mixtures-primary
bash recipes/speech_after_boot.sh dicow-all-independent
```

SPATEX 공개 6초 혼합음의 간섭 발화 대조와 PhaseCoder RSL2019 개발 분할의 원음별 중간 검산은 다음 명령으로 실행합니다.

```bash
OPENBLAS_NUM_THREADS=1 "$r/env/spatex/bin/python" tools/verify_spatex_demo_interferers.py --pilot
OPENBLAS_NUM_THREADS=1 "$r/env/spatex/bin/python" tools/verify_spatex_demo_interferers.py
OPENBLAS_NUM_THREADS=1 "$r/env/spatex/bin/python" tools/verify_spatex_demo_interferers.py --verify-source-extent
"$r/env/phasecoder-independent/bin/python" tools/verify_phase_dev_repeat.py --progress
```

Community-1의 AliMeeting 전체 DER에 RTTM 내보내기가 미치는 영향과 Dixtral 공식 네 문항 배치의 두 환경 출력을 검산합니다.

```bash
r=$(realpath .artifacts)
"$r/env/community/bin/python" tools/check_community_rttm_labels.py --corpus alimeeting
"$r/env/dixtral-independent/bin/python" tools/verify_dixtral_staged_pair.py --completed-groups
"$r/env/dixtral-gpu/bin/python" tools/verify_dixtral_acoustic_cache.py check-staged
```

ArrayDPS Table 2의 다섯 번째 혼합음에서 역전파의 비결정성을 검사한 실행은 아래와 같습니다. 입력·모델·시드·400단계 설정을 두 환경에 동일하게 적용합니다. 측정한 전체 벤치마크와 별도로 보존하는 대조 실험입니다. [원래 설정의 파형](evidence/inputs/arraydps-table2-0004-same-seed.json) · [결정적 연산을 사용한 파형](evidence/inputs/arraydps-table2-0004-full-deterministic.json)

```bash
r=$(realpath .artifacts)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for role in primary independent; do
    envname=arraydps-gpu
    trial="$r/outputs/arraydps-table2-primary/0004/trial0"
    if [[ $role == independent ]]; then
        envname=arraydps-independent
        trial="$r/outputs/arraydps-table2-0004-same-seed-independent"
    fi
    for mode in workspace deterministic; do
        option=--cublas-control
        if [[ $mode == deterministic ]]; then option=--deterministic-control; fi
        CUBLAS_WORKSPACE_CONFIG=:4096:8 "$r/env/$envname/bin/python" recipes/arraydps_first_step.py \
            "$r/outputs/arraydps-0004-first-$mode-$role" --trial "$trial" --device cuda \
            --cuda-memory-fraction .28 --guidance-detail "$option"
    done
    CUBLAS_WORKSPACE_CONFIG=:4096:8 "$r/env/$envname/bin/python" recipes/arraydps_spatial.py \
        "$r/data/arraydps/merl-2mix-test/0004/mix.flac" "$r/outputs/arraydps-0004-full-deterministic-$role" \
        --speakers 2 --channels 1 2 3 4 --device cuda --seed 200400020 --cuda-memory-fraction .28 --deterministic-control
done
for mode in workspace deterministic; do "$r/env/arraydps-independent/bin/python" tools/verify_arraydps_guidance_prefix.py "$mode"; done
"$r/env/arraydps-independent/bin/python" tools/verify_arraydps_same_seed_pair.py --deterministic-control
```

RSL2019 원음의 WebRTC 창 중앙 마스크와 250 ms 창의 발화 비율을 대조합니다. 각 명령은 원음과 두 독립 추론 출력을 SHA-256으로 확인합니다.

```bash
r=$(realpath .artifacts)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/phasecoder-independent/bin/python" tools/verify_phase_rsl_activity_windows.py --pilot
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/phasecoder-independent/bin/python" tools/verify_phase_rsl_activity_windows.py
```

ArrayDPS의 복구된 시험 입력에는 검증한 디스크 사본을 사용할 수 있습니다. 한 혼합음의 원음·정답 FLAC을 원래 SHA-256과 대조한 뒤, 동일한 내용의 임시 메모리 파일을 디스크 사본으로 연결합니다. NeMo의 검산 작업은 갓 완료된 원음 추론의 공식 점수와 후행확률을 읽어 두 환경의 녹음별 결과를 대조합니다.

```bash
python tools/cache_arraydps_test_inputs.py link --speakers 2 --limit 1
bash recipes/speech_after_boot.sh array-verified-input-links
bash recipes/speech_after_boot.sh nemo-audit
```

`python tools/measure_model_throughput.py`는 열 모델의 실제 추론 로그와 결과 파일로 [조건별 처리량](evidence/model-throughput.csv)을 생성합니다. 공식 타이머가 없는 두 실행에는 원본 출력의 저장 시각 간격과 파일별 해시로 검증한 처리량을 표시합니다.

### SPATEX 데모의 생성 규칙과 2초 평가

저자 데모의 목표·간섭 음성과 좌표를 검증한 뒤 장면별 원음과 메타데이터 SHA-256을 기록합니다. 첫 번째 환경은 PyTorch CPU, 두 번째 환경은 CUDA를 사용합니다. 공간 지표의 CPU 검산은 먼저 동일한 두 장면의 공식 방향 평가기와 Table 1 추론 파형을 대조합니다. `--count 500` 공간 채점은 해당 CPU 환경에서 원음 500건의 추론을 마친 후 실행합니다.

```bash
r=$(realpath .artifacts)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$r/env/spatex/bin/python" recipes/spatex_scene_seed.py demos
"$r/env/spatex/bin/python" recipes/spatex_scene_seed.py unmatched-geometry
for subset in 1_4ch_fixed 3_var_match 4_var_unmatch; do
    "$r/env/spatex/bin/python" recipes/spatex_scene_seed.py build --subset "$subset" --count 1
done
w="$r/outputs/spatex-recovered-seed"
(cd "$r/src/spatex" && "$r/env/spatex/bin/python" -m src.training.run_testsets spatex_variable \
    --testset_root "$w/data" --segment seg_2s --subsets 1_4ch_fixed 3_var_match 4_var_unmatch \
    --num_samples 1 --n_workers 0 --eval_batch_size 2 --checkpoint 85.pt --paper_metrics \
    --out_root "$w/cpu-pilot/metrics" --detailed --detailed_out_root "$w/cpu-pilot/per_scene")
for subset in 1_4ch_fixed 3_var_match; do
    "$r/env/spatex/bin/python" recipes/spatex_scene_seed.py build --subset "$subset" --count 500
    "$r/env/spatex/bin/python" recipes/spatex_recovered_table.py "$subset" --count 500 --device cpu
    "$r/env/spatex-gpu/bin/python" recipes/spatex_recovered_table.py "$subset" --count 500 --device cuda
    python tools/spatex_figure2.py cpu-pilot --recovered-subset "$subset"
    "$r/env/spatex/bin/python" recipes/spatex_score_table_waveforms.py "$subset" --count 2
    "$r/env/spatex/bin/python" recipes/spatex_score_table_waveforms.py "$subset" --count 500
done
python tools/verify_spatex_recovered_tables.py
```

### LS-EEND의 AMI 개발 녹음 길이별 DER

Figure 3 벡터 PDF에서 저자의 평활 곡선을 읽고, 18개 회의의 첫 100초를 공식 시험 경로로 다시 추론합니다. 전체 녹음의 출력에서 잘라 낸 구간은 별도로 채점합니다.

```bash
r=$(realpath .artifacts)
python tools/read_lseend_ami_curve.py
for part in pilot remaining; do
    PYTHONPATH="$r/env/lseend-lightning-overlay" "$r/env/lseend/bin/python" recipes/lseend_official_test_step.py \
        --split dev --figure3-prefix "$part" --output "$r/outputs/lseend-native-figure3-100s-$part"
done
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/lseend/bin/python" recipes/lseend_ami_figure3.py
```

### SPATEX 장면별 지표와 MOSS 입력·인코더 비교

SPATEX는 먼저 한 장면의 7개 지표가 공식 평가기의 CSV와 같은지 확인한 뒤, 각 분할의 첫 16개를 동일 번호의 저자 출력과 비교합니다. MOSS는 Movies 원음의 논리적 입력 토큰을 비교하고, 클립 145에서 두 Whisper 구현의 층별 계산을 대조합니다.

```bash
r=$(realpath .artifacts)
for count in 1 16; do
    OMP_NUM_THREADS=1 "$r/env/spatex/bin/python" tools/verify_spatex_recovered_prefix.py --count "$count"
done
python tools/verify_spatex_recovered_tables.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/moss/bin/python" tools/verify_moss_movie_prompt_tokens.py --pilot
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/moss/bin/python" tools/verify_moss_movie_prompt_tokens.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/moss/bin/python" recipes/moss_packed_encoder_control.py cpu
```

### PhaseCoder Figure 4 창 길이와 MOSS 네이티브 서빙 검산

PhaseCoder는 위에서 검증한 LOCATA Figure 4 원음과 공개 체크포인트를 사용합니다. MOSS 서빙의 구성요소 비교에는 CUDA 네이티브 라이브러리와 기존 클린 Python 환경 세 개를 공유하는 별도 진단 환경을 사용했습니다. 패키지별 버전과 메타데이터 해시, 공유 경로는 lock에 기록했습니다. 해당 설치를 별도의 논문 성능 독립 실행으로 세지 않습니다.

```bash
r=$(realpath .artifacts)
raw=/dev/shm/phasecoder-figure4-raw-20261127
for suffix in pilot full; do
    if [[ $suffix == pilot ]]; then extra=(--pilot); dest=phase-figure4-notebook-window-pilot
    else extra=(); dest=phase-figure4-notebook-window; fi
    JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 "$r/env/phasecoder/bin/python" recipes/phasecoder_release_layout.py \
        figure_window "$r/outputs/$dest" --raw-directory "$raw" "${extra[@]}"
done
python tools/prepare_moss_serving_sources.py
runtime=/dev/shm/moss-serving-pilot-$(id -u)
python tools/moss_serving_runtime.py rebuild "$runtime"
python tools/moss_serving_runtime.py run "$runtime" recipes/moss_native_request_inputs.py --pilot
python tools/moss_serving_runtime.py run "$runtime" recipes/moss_native_request_inputs.py
"$r/env/moss/bin/python" tools/verify_moss_published_revisions.py --acquire
flock "$r/large-gpu.lock" python recipes/scheduled_gpu.py python recipes/moss_native_serving_probe.py \
    "$runtime" "$r/outputs/moss-native-serving-prefix-first"
```

서빙 전사 비교는 하나의 원음·논문 지시문·96토큰 상한을 사용하며, 각 시도의 설정·로그·응답을 별도 디렉터리에 남깁니다. Dixtral Table 3 AMI SDM은 `python tools/run_dixtral_asr.py ami-sdm`과 `python tools/run_dixtral_asr.py ami-sdm --independent`로 각 환경에서 원음부터 진행합니다. 두 작업은 각각 원래의 화자 배치 순서를 지키며, 자신의 검증된 완료 그룹부터 이어서 처리합니다.

### SPATEX 데모, MOSS AliMeeting 구간 채점 및 SMS-WSJ 시험실 검증

세 SPATEX 데모의 원발화·마이크·가중치가 준비된 상태에서 실행합니다. unmatched의 두 명령은 같은 원발화와 시드를 사용합니다.

```bash
r=$(realpath .artifacts)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for scene in fixed matched unmatched; do
    "$r/env/spatex/bin/python" recipes/spatex_demo_reconstructed_decode.py "$scene"
done
"$r/env/spatex/bin/python" recipes/spatex_demo_reconstructed_decode.py unmatched --published-geometry
python tools/spatex_figure2.py cpu-pilot --recovered-subset 1_4ch_fixed --magnitudes 0 5 10 15
python tools/verify_spatex_recovered_demos.py
"$r/env/moss/bin/python" recipes/moss_release_eval.py alimeeting "$r/outputs/moss-ali-mean" --score --score-prefix 4
"$r/env/moss-independent/bin/python" recipes/moss_release_eval.py alimeeting "$r/outputs/moss-alimeeting-independent" --score --score-prefix 4
python tools/verify_moss_ali_chain.py --prefix 4
```

SMS-WSJ는 공개 방 배치와 임펄스 응답을 원음 없이 검증할 수 있습니다. 데이터 생성 환경은 기존 클린 SPATEX 설치의 수치 라이브러리를 사용합니다. 두 번째 파일 검사는 별도 Python 3.13 아카이브 리더에서 진행합니다. 원본 아카이브 전체를 디스크에 펼치지 않고 시험 필터의 해시와 0번 시험실 WAV 네 개를 보존합니다.

```bash
bash recipes/arraydps_sms_room_env.sh
python tools/verify_sms_wsj_room_release.py
r=$(realpath .artifacts)
OPENBLAS_NUM_THREADS=1 "$r/env/sms-wsj-rooms/bin/python" recipes/arraydps_sms_rooms.py --pilot
OPENBLAS_NUM_THREADS=1 "$r/env/sms-wsj-rooms/bin/python" recipes/arraydps_sms_rooms.py
python3.13 tools/stream_sms_wsj_test_rirs.py --pilot
python3.13 tools/stream_sms_wsj_test_rirs.py --pilot
python3.13 tools/stream_sms_wsj_test_rirs.py
```


Dixtral NSF-QA의 `tools/dixtral_qa_native.py primary`와 `independent`는 독점 GPU의 메모리 부족 로그가 있는 그룹의 원래 입력과 오류를 `resident-oom-attempts`에 보존합니다. 해당 그룹에서만 동일한 BF16 가중치를 블록별로 GPU에 전송합니다. 검산은 각 환경의 원래 새 추론 결과와 비교하며 완료한 문항은 유지합니다.

```bash
r=$(realpath .artifacts)
"$r/env/dixtral-independent/bin/python" tools/verify_dixtral_staged_pair.py --with-native-control
"$r/env/dixtral-gpu/bin/python" tools/dixtral_qa_native.py primary
"$r/env/dixtral-independent/bin/python" tools/dixtral_qa_native.py independent
"$r/env/dixtral-independent/bin/python" tools/verify_dixtral_staged_pair.py --capacity-group 604
```

PhaseCoder 발표판의 RSL2019 그림은 아래 명령으로 arXiv 원본 그림 및 공식 녹음 범주와 대조합니다. 개발 녹음의 두 모델 실행에서 공통으로 처리한 원음과 방향 확률을 검사할 수 있습니다. Nemotron 비교는 0.64초 조건의 장비별 원음·프레임 확률·RTTM을 사용합니다.

```bash
python tools/verify_phase_rsl_published_embeddings.py --acquire
python tools/verify_phase_dev_repeat.py --progress
.artifacts/env/nemotron/bin/python tools/verify_nemo_nsf_microphones.py 0.64
```

LS-EEND의 두 공개 4화자 예제는 각각의 독립 설치에서 원음과 RTTM을 읽어 공식 합성 평가 진입점으로 추론합니다. 가중치 이름을 복구하기 전 오류 기록과 수정 후 두 결과는 별도 디렉터리에 저장합니다.

```bash
r=$(realpath .artifacts)
for e in lseend lseend-independent; do
    PYTHONPATH="$r/env/$e-lightning-overlay" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        "$r/env/$e/bin/python" recipes/lseend_sim_examples.py "$r/outputs/new-sim-two-$e" --restore-decoder-names
done
"$r/env/lseend/bin/python" tools/verify_lseend_sim_examples.py --runs "$r/outputs/new-sim-two-lseend" "$r/outputs/new-sim-two-lseend-independent" --output "$r/outputs/new-sim-two-verification.json"
```

공개 합성 예제의 특징과 RTTM 경계, SPATEX unmatched 500개 장면의 마이크 수, MOSS 서빙 환경의 CUDA 라이브러리 복구는 다음 명령으로 확인합니다.

```bash
r=$(realpath .artifacts)
python tools/verify_lseend_sim_recipe.py --acquire
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/lseend/bin/python" recipes/lseend_sim_published_boundaries.py
for n in 1 500; do
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/spatex/bin/python" recipes/spatex_unmatched_geometry_roster.py --count "$n"
done
runtime="/dev/shm/moss-serving-pilot-$(id -u)"
python tools/moss_serving_runtime.py install-cutlass "$runtime"
python tools/verify_moss_native_startup.py "$runtime"
flock "$r/large-gpu.lock" python recipes/scheduled_gpu.py python recipes/moss_native_serving_probe.py "$runtime" "$r/outputs/new-moss-native-serving-prefix" --cutlass
```

SPATEX matched 장면의 배치 크기 통제는 동일한 입력 목록 앞 8개와 공식 기본 배치 크기 8을 사용합니다. 배치 2의 실행 기록과 파형이 보존된 환경에서 다음 명령으로 대조합니다. MOSS 명령은 완료된 회의별 원음 추론 및 채점 기록을 검증합니다.

```bash
r=$(realpath .artifacts)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$r/env/spatex/bin/python" recipes/spatex_recovered_table.py 3_var_match --count 8 --device cpu --default-batch
python tools/verify_spatex_batch_control.py cpu
flock "$r/large-gpu.lock" python recipes/scheduled_gpu.py "$r/env/spatex-gpu/bin/python" recipes/spatex_recovered_table.py 3_var_match --count 8 --device cuda --default-batch
python tools/verify_spatex_batch_control.py cuda
python tools/verify_moss_aishell_prefix.py --prefix 3
python tools/verify_moss_ali_chain.py --prefix 5
```

각 환경의 음향 평가를 배포 기본 배치 8로 500장면까지 확장하는 명령입니다. 전체 실행은 같은 환경·가중치·원음·명령으로 처리했던 첫 배치의 파형과 손실을 검산한 뒤 나머지 492장면을 추론합니다. 두 환경의 출력 경로와 첫 배치 기록은 독립적입니다.

```bash
r=$(realpath .artifacts)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for subset in 1_4ch_fixed 3_var_match; do
    for n in 8 500; do
        "$r/env/spatex/bin/python" recipes/spatex_recovered_table.py "$subset" --count "$n" --device cpu --default-batch
        flock "$r/large-gpu.lock" python recipes/scheduled_gpu.py "$r/env/spatex-gpu/bin/python" recipes/spatex_recovered_table.py "$subset" --count "$n" --device cuda --default-batch
    done
done
python tools/verify_spatex_recovered_tables.py
python tools/results.py --model spatex
```

ArrayDPS 두 시행의 첫 확산 점수와 SMS-WSJ 저장소의 이어받기를 각각 검증합니다. 전송 시험은 저자가 배포한 네 검증 필터를 사용합니다.

```bash
r=$(realpath .artifacts)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/arraydps-gpu/bin/python" recipes/arraydps_trial_batch_probe.py --device cpu
python3.13 tools/verify_sms_wsj_range_cache.py
```

ArrayDPS의 SMS-WSJ 공개 예시 5개를 재구성할 때는 앞의 FGNT 방 생성 절차로 시험실 0번을 먼저 준비합니다. 다음 순서로 저자 음원, 6채널 입력, 원래 torchaudio 0.11 디코더 및 IVA 출력을 검증합니다.

```bash
set -e
r=$(realpath .artifacts)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
rooms="$r/outputs/arraydps-sms-rooms/test"
fgnt="$r/env/sms-wsj-rooms/bin/python"
uid0=0_442c040o_443c040g
python tools/fetch_arraydps_sms_demos.py
python tools/fetch_arraydps_sms_demos.py --iva
"$fgnt" recipes/arraydps_sms_demo_render.py "$uid0" "$rooms/single"
"$fgnt" recipes/arraydps_sms_demo_rooms.py
for uid in 15_443c040a_444c0415 999_441c040c_447c040k 1015_446c0415_442c040c 1120_445c040c_441c040m; do
    "$fgnt" recipes/arraydps_sms_demo_render.py "$uid" "$rooms/author-demo-rooms"
done
for uid in "$uid0" 15_443c040a_444c0415 999_441c040c_447c040k 1015_446c0415_442c040c 1120_445c040c_441c040m; do
    "$r/env/arraydps/bin/python" recipes/arraydps_sms_demo_input.py "$uid"
    "$r/env/arraydps-gpu/bin/python" recipes/arraydps_sms_demo_input.py "$uid"
    "$r/env/arraydps/bin/python" tools/verify_arraydps_sms_iva.py "$uid"
done
python tools/verify_arraydps_sms_demo_chain.py
```

공개 예시 중 첫 혼합음에서 확산 모델을 실행하는 명령입니다. 두 단계 점검을 마친 뒤의 명령은 원래 README의 400단계 분리기를 사용합니다. 완료된 실행의 파형과 조건은 시도별 폴더에 보존합니다.

```bash
r=$(realpath .artifacts)
uid=0_442c040o_443c040g
py="$r/env/arraydps-gpu/bin/python"
audio="$r/outputs/arraydps-sms-demo-renders/$uid/native-input-sox-011/observation/test_eval92/$uid.wav"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$py" recipes/arraydps_spatial.py "$audio" "$r/outputs/arraydps-sms-demo-room0-release-smoke" --device cpu --seed 0 --channels 1 3 5 --smoke --release-readme
"$py" recipes/arraydps_sms_demo_release.py --check-inputs
flock "$r/large-gpu.lock" python recipes/scheduled_gpu.py "$py" recipes/arraydps_sms_demo_release.py
```

PhaseCoder 시험 녹음에서 여섯 마이크 쌍의 실측 시간차를 계산하고 보존된 독립 추론 두 건의 각도·발화 창과 대조합니다.

```bash
r=$(realpath .artifacts)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$r/env/phasecoder/bin/python" tools/verify_phase_rsl_window_delays.py
"$r/env/phasecoder/bin/python" tools/verify_phase_rsl_window_delays.py --full
```

ArrayDPS의 공개 데모에서 저자 가상 음원과 마이크 출력을 짝지어 FCP 설정과 ML 시도 선택을 검증하고, 같은 SMS-WSJ에 공개된 분리 전 혼합음 SDR을 검산합니다.

```bash
r=$(realpath .artifacts)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python tools/fetch_arraydps_sms_demos.py --trials
for uid in 0_442c040o_443c040g 15_443c040a_444c0415 999_441c040c_447c040k 1015_446c0415_442c040c 1120_445c040c_441c040m; do
    "$r/env/arraydps/bin/python" tools/verify_arraydps_sms_projection.py "$uid"
    "$r/env/arraydps/bin/python" tools/verify_arraydps_sms_likelihood.py "$uid"
done
python tools/fetch_sms_wsj_reference_demos.py
"$r/env/arraydps-gpu/bin/python" tools/verify_arraydps_sms_reference_scorer.py --full
```

SPATEX에서 방 응답을 계산하는 스레드 수의 영향은 같은 원음과 난수 상태에서 다음과 같이 확인합니다.

```bash
r=$(realpath .artifacts)
for scene in fixed matched; do
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/spatex/bin/python" recipes/spatex_demo_rir_threads.py "$scene"
done
```

RSL2019 시험의 무장애 녹음과 소음·차폐 녹음을 같은 위치별로 정렬합니다. 시간차를 산출한 마이크와 구간을 제외하고 확인한 뒤, 무장애 녹음의 발화 판정을 같은 재생음의 프레임 중심으로 옮깁니다. 두 환경에서 각각 얻은 방향 예측을 함께 확인합니다.

```bash
r=$(realpath .artifacts)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
curl -fL https://www.isca-archive.org/interspeech_2014/larcher14_interspeech.pdf -o "$r/docs/rsr2015-authors-larcher2014.pdf"
"$r/env/phasecoder/bin/python" tools/verify_phase_rsl_utterance_inventory.py
for script in tools/verify_phase_rsl_repeated_playback.py tools/verify_phase_rsl_transferred_activity.py; do
    "$r/env/phasecoder/bin/python" "$script"
    "$r/env/phasecoder/bin/python" "$script" --full
done
```

MOSS 네이티브 서버에서 FlashInfer가 요구하는 Ninja 실행 파일을 설치하고 공식 서버의 첫 Movies 음원을 검증합니다. 첫 요청에서 해당 GPU용 커널을 컴파일할 수 있으므로 단일 빌드 작업으로 실행합니다. 아래 출력 경로는 새 경로여야 합니다.

```bash
r=$(realpath .artifacts)
runtime="/dev/shm/moss-serving-pilot-$(id -u)"
python tools/moss_serving_runtime.py rebuild "$runtime"
python tools/moss_serving_runtime.py install-cutlass "$runtime"
python tools/moss_serving_runtime.py install-ninja "$runtime"
flock "$r/large-gpu.lock" python recipes/scheduled_gpu.py python recipes/moss_native_serving_probe.py "$runtime" "$r/outputs/new-moss-native-compiled-prefix" --cutlass --ninja
```

LS-EEND AMI에서는 상위 EEND 저장소가 공개한 SoX 변환 명령을 원본 16 kHz 음원에 적용해 비교합니다. 두 변환에서 전체 화자 점수, 누락·오경보·혼동 및 실제로 바뀐 화자 판정 수를 회의별로 기록합니다. LS-EEND 저자가 AMI에 사용한 변환 명령은 미확인입니다.

```bash
r=$(realpath .artifacts)
export PATH="$r/tools/sox/usr/bin:$PATH" LD_LIBRARY_PATH="$r/tools/sox/usr/lib/x86_64-linux-gnu"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for split in test dev; do
    "$r/env/lseend/bin/python" recipes/lseend_ami_upstream_split.py "$split" --first
    "$r/env/lseend/bin/python" recipes/lseend_ami_upstream_split.py "$split"
    "$r/env/lseend/bin/python" recipes/lseend_upstream_oracle_control.py "$split" --first
    "$r/env/lseend/bin/python" recipes/lseend_upstream_oracle_control.py "$split"
done
```

LOCATA의 최종 배포에서 건조 원음과 마이크 녹음의 지연 및 수동 발화 마스크를 비교하고, 두 독립 추론의 동일한 시간 창을 두 마스크로 각각 채점합니다.

```bash
r=$(realpath .artifacts)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$r/env/phasecoder/bin/python" tools/verify_phase_locata_source_clock.py
"$r/env/phasecoder/bin/python" tools/verify_phase_locata_source_clock.py --full
for run in phase-locata-tracked phase-locata-tracked-independent; do
    "$r/env/data/bin/python" recipes/phasecoder_locata_diagnostic.py "$r/outputs/$run" --appendix-grid --microphone-centroid --recorded-clock --source-activity
done
"$r/env/data/bin/python" recipes/phasecoder_locata_diagnostic.py "$r/outputs/phase-locata-tracked-pilot" --appendix-grid --microphone-centroid --recorded-clock --source-activity --pilot
python tools/verify_phase_locata_clock_scores.py
```

ArrayDPS의 SMS-WSJ 공개 예시 다섯 방은 복원한 다채널 원음에서 각각 공식 분리기를 시작합니다. 두 환경에서 동일한 로컬 시드 0을 사용하며, 각 시행의 복원 SNR과 참조 채널 출력으로 네 가지 지표를 계산합니다.

```bash
r=$(realpath .artifacts)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for room in 0 15 999 1015 1120; do
    for role in arraydps-gpu arraydps-independent; do
        flags=()
        if [[ $role == arraydps-independent ]]; then flags+=(--independent); fi
        flock "$r/large-gpu.lock" python recipes/scheduled_gpu.py "$r/env/$role/bin/python" recipes/arraydps_sms_demo_release.py --room "$room" "${flags[@]}"
        CUDA_VISIBLE_DEVICES='' "$r/env/$role/bin/python" tools/verify_arraydps_sms_native_trials.py "$room" "${flags[@]}" --first
        CUDA_VISIBLE_DEVICES='' "$r/env/$role/bin/python" tools/verify_arraydps_sms_native_trials.py "$room" "${flags[@]}"
    done
done
```

RAMC 시험 음원 캐시를 복원하려면 원래 OpenSLR 파일의 해시와 비교한 뒤 FLAC의 바이트 및 무손실 PCM을 확인합니다. 배포자 변환기 검산은 전체 351개 전사와 공식 파일 목록을 사용합니다. 독립 추론은 복원된 43개 오디오를 읽습니다.

```bash
r=$(realpath .artifacts)
"$r/env/diarizen-gpu/bin/python" tools/restore_ramc_test.py
python tools/verify_ramc_publisher_converter.py
python recipes/repeat_matching_units.py --wait-inputs --only diarizen-independent-ramc diarizen-v2-independent-ramc
python tools/run_community_benchmark.py ramc --independent
```

SPATEX의 방향 평가와 표 평가 사이의 파형 차이는 두 장면의 GPU 실행으로 점검합니다. 두 번째 실행은 방향 평가의 자동 혼합 정밀도 옵션 하나를 켭니다. 전체 방향 평가는 공개 기본 정밀도로 수행합니다.

```bash
for subset in 3_var_match 1_4ch_fixed; do
    python tools/spatex_figure2.py cuda-pilot --recovered-subset "$subset" --magnitudes 0
    python tools/verify_spatex_eval_precision.py "$subset"
    python tools/verify_spatex_eval_precision.py "$subset" --control
    python tools/spatex_figure2.py cuda --recovered-subset "$subset" --magnitudes 0
done
```

LS-EEND의 SoX 자동 디더링 대조는 AMI 개발 녹음의 공식 모델에 적용합니다. Dixtral의 608번 네 문항 배치에서는 메모리 배치 방식을 바꾼 원음 추론으로 생성 토큰과 정답 텐서를 두 기존 독립 실행과 비교합니다. ArrayDPS의 두 원음 실행을 마친 방은 아래 명령으로 시행 중단 조건, 파형, 선택한 출력의 지표를 검산합니다.

```bash
r=$(realpath .artifacts)
PATH="$r/tools/sox/usr/bin:$PATH" LD_LIBRARY_PATH="$r/tools/sox/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}" "$r/env/lseend/bin/python" recipes/lseend_ami_dither_control.py
"$r/env/dixtral-independent/bin/python" tools/probe_dixtral_audio_blocks.py 608
python tools/compare_arraydps_native_draws.py 0 --paired
```
