# 재현 실행과 재개 명령

Dixtral NSF-QA에서 같은 요약 질문이 들어간 두 공식 배치의 attention mask와 첫 계층의 CPU 수치 차이를 확인한 명령이다.

```bash
env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false .artifacts/env/dixtral-gpu/bin/python tools/verify_dixtral_summary_attention.py
```

Community-1 AliMeeting의 두 전체 원음 실행을 대조하고, 같은 구간에서 원본 TextGrid 이름이 RTTM에 미치는 영향을 검산한 명령이다. 마지막 추론 명령은 이름 충돌이 발생한 회의 하나를 별도 디렉터리에서 처리한다.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.artifacts/env/community/bin/python tools/verify_community_native_trace.py community-benchmark-independent-alimeeting evidence/inputs/community-alimeeting-independent-full-native.json --compare-raw-run community-benchmark-alimeeting --compare-rttm
.artifacts/env/community/bin/python tools/verify_community_ali_tier_effect.py --pilot
.artifacts/env/community/bin/python tools/verify_community_ali_tier_effect.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 .artifacts/env/community/bin/python -u recipes/community_benchmark.py alimeeting .artifacts/outputs/community-ali-plaquet-tier-pilot --pilot --pilot-uri R8004_M8006_MS805 --device cpu --alimeeting-tier-names
.artifacts/env/community/bin/python tools/verify_community_native_trace.py community-ali-plaquet-tier-pilot evidence/inputs/community-alimeeting-tier-raw-pilot.json --compare-rttm
.artifacts/env/community/bin/python tools/verify_community_ali_tier_effect.py --verify-raw-pilot
```

LS-EEND 초기·후속 디코더의 AMI 개발 회의 출력과 PhaseCoder가 인용한 비교 모델의 마스크를 확인한 명령이다. 후자는 GI-DOAEnet 배포 예제에 대한 검사다.

```bash
PYTHONPATH=recipes OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/env/lseend/bin/python tools/verify_lseend_decoder_revisions.py
PYTHONPATH=recipes OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/env/lseend/bin/python tools/verify_lseend_decoder_revisions.py --whole-meeting
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/arraydps-gpu/bin/python tools/verify_phase_comparator_activity.py --pilot
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/arraydps-gpu/bin/python tools/verify_phase_comparator_activity.py
```

작업 디렉터리는 `/home/yereum/proj/multi-speaker/own/baseline`이다. 아래 `r`은 이 재구축 전용 artifact 디렉터리다. 원본 설정·환경 lock·접근 권한·모델별 환경 생성 전체 명령은 [설치 및 실행 기록](README.md), 체크포인트 다운로드와 검산 결과는 [파일별 SHA-256](evidence/releases.json)에 있다. 각 조건의 run 폴더, 실제 command 파일, 원본 데이터 manifest와 SHA-256은 [149개 조건별 manifest](official_protocol_manifest.json)에 있다.

```bash
r=$(realpath .artifacts)
python tools/bootstrap.py
python tools/fetch_hub.py community diarizen diarizen-v2 embedding dicow nemotron moss dixtral
python tools/fetch_direct.py lseend
python tools/fetch_direct.py arraydps
python tools/verify_releases.py
```

| 모델 | 검증한 실행 경로 또는 재개 진입점 | 결과를 읽을 때 적용할 범위 |
|---|---|---|
| pyannote Community-1 | `python tools/run_community_benchmark.py sdm ihm aishell4`, 별도 환경은 `--independent --prefer-microphone1-wav`. 다른 코퍼스는 README의 평가 manifest 키를 사용한다. | 원음, UEM 및 reference까지 감사한 split별 DER. |
| DiariZen | `"$r/env/diarizen/bin/python" recipes/ami.py diarizen sdm "$r/outputs/new-diarizen-sdm"`, 독립 실행기는 `python recipes/repeat_matching_units.py --models diarizen diarizen-v2 --wait-inputs`. | 두 checkpoint의 powerset 설정과 공식 corpus별 화자 수를 구분한다. |
| Nemotron | `python tools/run_nemo_latencies.py sdm --latencies 0.32`. 다른 환경은 같은 호출에 `--independent`를 추가한다. 각 run의 `command.json`에 공식 Hydra 인수가 있다. | GPU 추론 결과와 native 로그가 있는 폴더에 대해 scorer를 실행한다. |
| DiCoW | `python tools/run_dicow_primary.py oracle --datasets ami-ihm --checkpoint-speaker-batches`, `python tools/run_dicow_primary.py predicted --checkpoint-speaker-batches`, `python tools/repeat_dicow.py`. | 독립 설치로 cut 순서·두 화자 batch를 지켜 복호화한다. AMI의 검산 명령은 아래에 있다. |
| LS-EEND | `PYTHONPATH="$r/env/lseend-lightning-overlay" "$r/env/lseend/bin/python" recipes/lseend_official_test_step.py --split dev --full --output "$r/outputs/new-lseend-native-dev"`. 독립 환경과 overlay를 함께 `lseend-independent`로 바꿔 별도 출력 경로를 사용한다. | SoX 변환은 별도 대조군. 저자 AMI 8 kHz 원본은 미확인. |
| MOSS | `"$r/env/moss/bin/python" recipes/moss_release_eval.py movies "$r/outputs/new-moss-movies"`, 같은 경로에 `--score`를 추가해 평가한다. 독립 설치에서는 별도의 빈 출력 폴더에 원음 추론부터 수행한다. | 협력자 reducer·논문 정규화 진단을 구별한다. |
| SPATEX | `"$r/env/spatex/bin/python" recipes/spatex_recovered_table.py 3_var_match --count 500 --device cpu --default-batch`. 별도 CUDA run은 `spatex-gpu/bin/python`과 `--device cuda`를 사용한다. | 복원 장면 진단. 원본 2초 scene manifest가 필요하다. |
| Dixtral | `python tools/dixtral_qa_native.py plan`, `"$r/env/dixtral-gpu/bin/python" tools/dixtral_qa_native.py primary`, `"$r/env/dixtral-independent/bin/python" tools/dixtral_qa_native.py independent`. | 커밋한 4문항 batch 구성. 완료한 그룹을 확인하고 나머지를 처리한다. |
| PhaseCoder | `PYTHONPATH="$r/src/phasecoder" "$r/env/phasecoder/bin/python" recipes/phasecoder_locata.py "$r/outputs/new-phase-locata"`. Tracked geometry 및 원 프레임 두 환경 실행은 [실행 기록](README.md)에 있다. | 공개 원음 창별 진단. 저자 frame roster 확인 전에는 공식 점수가 없다. |
| ArrayDPS | 아래의 400-step 실행기는 공식 원음·seed·출력 파형 해시를 확인하고 미완료 시행에서 재개한다. | MERL spatialized와 SMS-WSJ는 서로 다른 시험이다. |

```bash
python tools/compare_dicow_ami_runs.py ihm oracle --native
"$r/env/nemotron/bin/python" tools/audit_nemo_count_regions.py
"$r/env/nemotron/bin/python" tools/test_nemo_count_export.py
"$r/env/moss/bin/python" tools/verify_moss_corpus_reducer.py --full
python tools/audit_published_cells.py
python tools/publish_protocol_audit.py
```

ArrayDPS의 환경 B는 독립 시행용으로 사전 지정한 seed 범위를 사용한다. 첫 미완료 시행의 샘플러 경계만 계측할 수 있다. 같은 출력 폴더를 쓰는 워커는 실행 잠금을 사용한다.

```bash
py="$r/env/arraydps-independent/bin/python"
"$py" recipes/arraydps_spatial_benchmark.py --table 4 --output "$r/outputs/arraydps-table4-independent" --python "$py" --independent --verify-restored-inputs --profile-first-new-trial
"$r/env/arraydps-gpu/bin/python" tools/profile_arraydps_runs.py
python tools/estimate_dicow_time.py --completed-prefix 672 --output evidence/inputs/dicow-cost-1033-followup.json
```

LOCATA 주최 측 각도 연산 대조는 실험 폴더의 원본 출력 해시를 다시 읽는다. `wrapToPi`는 Ubuntu Octave mapping 1.4.2-3ubuntu6 패키지다. 서명된 패키지 목록의 SHA-256과 주최 측 `angdiff.m`의 Git blob을 검산한 뒤 실행한다.

```bash
p="$r/outputs/phase-locata-tracked"
"$r/env/data/bin/python" recipes/phasecoder_locata_diagnostic.py "$p" --appendix-grid --microphone-centroid --recorded-clock --challenge-vad-dir "$r/outputs/phase-locata-challenge-clock" --frame-export "$p/challenge-clock-window-angles.npz"
"$r/env/community/bin/python" tools/verify_phase_organizer_angles.py "$p/challenge-clock-window-angles.npz" --acquire
```

혼합음 FCP의 원본/캐시 동등성을 전체 길이 신호에서 시험하는 명령은 아래와 같다. 공식 전체 분리 추론은 기존 sampler를 그대로 사용한다.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/arraydps-gpu/bin/python" tools/verify_arraydps_mixture_stft_cache.py --device cpu
flock "$r/large-gpu.lock" python recipes/scheduled_gpu.py "$r/env/arraydps-gpu/bin/python" tools/verify_arraydps_mixture_stft_cache.py --device cuda
```

AMI의 추가 화자 구간과 LS-EEND 개발 녹음의 전처리 차이는 다음 명령으로 검산했다. SPATEX 표 대조는 완료된 full-split 실행의 WAV와 설정 해시를 검사한다.

```bash
"$r/env/nemotron/bin/python" tools/trace_nemo_ami_count_errors.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/lseend/bin/python" recipes/lseend_ami_dither_frontend.py
python tools/verify_spatex_recovered_tables.py
```

LS-EEND의 AMI 개발·평가 분할에서 정답 발화 구간 적용 효과를 검산한 명령이다. 저장된 두 환경의 공식 추론과 새로 계산한 회의별 점수 구성요소를 대조한다. [전체 34개 회의 결과](evidence/inputs/lseend-oracle-effect.json)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/env/lseend/bin/python tools/verify_lseend_sad_effect.py --pilot
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/env/lseend/bin/python tools/verify_lseend_sad_effect.py
.artifacts/staging/lseend-upstream-python/cpython-3.9.25-linux-x86_64-gnu/bin/python3.9 tools/verify_lseend_release_bytecode.py
```

MOSS serving 환경 복원에서는 설치된 배포판의 METADATA·WHEEL과 각 RECORD의 파일 길이·해시를 확인한다. 설치 임시 파일은 지정한 런타임 디렉터리에 생성된다. 재부팅 후 보존된 86개 배포판의 검사 결과를 기록했다. [파일 검산](evidence/inputs/moss-serving-postboot-package-recovery.json)

```bash
w="/dev/shm/moss-serving-pilot-$(id -u)"
python tools/test_moss_runtime_recovery.py
python tools/moss_serving_runtime.py rebuild "$w"
python tools/moss_serving_runtime.py install-cutlass "$w"
python tools/moss_serving_runtime.py install-ninja "$w"
python tools/moss_serving_runtime.py verify "$w"
```

NeMo의 과거 배포 파일 검산은 공식 Hub 커밋별 Git tree와 README blob, LFS SHA-256, 내부 텐서 이름·shape·dtype·바이트를 읽는다. CPU 소스 비교는 각 공식 Git checkout에서 동일한 원본 WAV 4개로 수행했다. 아래 `publication`과 `current`는 최초 실행용이다. 완료 파일이 있는 경우 `compare`로 중간 텐서 해시와 출력의 차이를 검산할 수 있다.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/nemotron/bin/python" tools/verify_nemo_checkpoint_history.py
rev=079e48770098a4cffcf542a4bc974cafc84502a3
p="$r/src/nemotron-publication-$rev"
if [ ! -d "$p/.git" ]; then
  git init "$p"
  git -C "$p" remote add origin https://github.com/NVIDIA-NeMo/Speech
  git -C "$p" sparse-checkout init --cone
  git -C "$p" sparse-checkout set nemo examples/speaker_tasks/diarization/neural_diarizer
  git -C "$p" fetch --filter=blob:none --depth=1 origin "$rev"
  git -C "$p" checkout --detach "$rev"
fi
for role in publication current compare; do
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/nemotron/bin/python" recipes/nemo_publication_control.py "$role"
done
```

Community-1의 버전별 DER 진단은 원래 녹음에서 저장한 full-precision annotation과 UEM을 요구한다. 과거 버전 환경은 `evidence/inputs/community-dependency-probe.json`에 기록돼 있다.

```bash
for mode in pilot full; do
  for env in community community-september-2025; do
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/$env/bin/python" tools/community_scorer_version_control.py "$mode"
  done
done
"$r/env/community/bin/python" tools/community_scorer_version_control.py compare
```

RAMC 배포 표식의 영향은 두 시스템의 독립 환경이 만든 예측을 동일한 UEM과 채점기로 진단했다. 전체 분할의 공식 추론 결과는 각 실행의 native score에 있다.

```bash
"$r/env/community-independent/bin/python" tools/ramc_reference_components.py --pilot
"$r/env/community-independent/bin/python" tools/ramc_reference_components.py
```

Nemotron의 첫 성능표 공개일 코드는 당시 upstream lock에서 필요한 다섯 패키지를 별도 디렉터리에 설치해 실행한다. 발표일·성능표 공개일 대조는 같은 현재 고정 버전의 출력을 비교 대상으로 사용한다.

```bash
python tools/nemo_scorecard_environment.py --install
export PYTHONPATH="$r/env/nemotron-first-score-card-imports"
for role in publication compare; do
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/nemotron/bin/python" recipes/nemo_publication_control.py "$role" --first-score-card
done
unset PYTHONPATH
```

재부팅 후 Nemotron 채점 서비스는 단일 마이크 원음 160개와 헤드셋 혼합 FLAC 80개를 복구·검산한 뒤 실행한다. 11:12 KST에는 복구 전의 MTG_32021 파일을 열면서 종료됐다. 수정 후 원음 160개와 헤드셋 세션 연결 160개를 검산하고 24쌍의 추론에 대해 채점을 마쳤다.

```bash
python tools/verify_nemo_headset_cache.py
systemctl --user start official-speech@nemo-audit.service
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$r/env/nemotron/bin/python" tools/audit_nemo_count_regions.py
python tools/profile_arraydps_runs.py
```

Community-1의 12개 공개 수치와 당시 배포된 가중치·구성 이력은 `python tools/verify_community_checkpoint_history.py`로 검증했다. 고정 리비전까지의 모델 카드와 파일 트리는 .artifacts/docs/community-score-history에 보존했다.

Dixtral의 1,216번째 위치에서 시작하는 그룹은 A의 메모리 부족과 B의 전체 그룹 완료를 각각 검산한다. DiCoW는 공식 혼합음 7개 분할의 완료 그룹과 실제 추론 시각을 대조한다.

```bash
python tools/verify_dixtral_staged_pair.py --capacity-group 1216
python tools/estimate_dicow_time.py --completed-prefix 736 --output evidence/inputs/dicow-cost-postboot-736.json
"$r/env/arraydps-gpu/bin/python" tools/verify_arraydps_mixture_stft_cache.py --device cpu --trace-differences
```

Community-1의 최초 점수 발표 당일 소스와 정식 배포 소스를 한 의존성 환경에 놓고 동일 WAV를 각각 추론했다. 각 출력 디렉터리는 새 경로여야 한다.

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYANNOTE_METRICS_ENABLED=0
audio="$r/data/msdwild/raw_wav/01226.wav"
"$r/env/community/bin/python" recipes/community_dependency_probe.py "$audio" "$r/outputs/community-release-01226-cpu-history" --source-tree "$r/src/community"
PYTHONPATH="$r/src/community-benchmark-20250814/src" "$r/env/community/bin/python" recipes/community_dependency_probe.py "$audio" "$r/outputs/community-first-score-01226-cpu-history" --source-tree "$r/src/community-benchmark-20250814"
"$r/env/community/bin/python" tools/compare_community_dependencies.py --current "$r/outputs/community-release-01226-cpu-history" --historical "$r/outputs/community-first-score-01226-cpu-history" --source-control --dataset msdwild --report evidence/inputs/community-first-score-source-msdwild-01226.json
```

Community-1 첫 점수 발표 시기의 소스는 GitHub의 `pyannote/pyannote-audio`에서 `365704d3364f2d71e9b1aced6cca4ddbea6d3e6c`를 `$r/src/community-benchmark-20250814`에 checkout했다. 고정 의존성을 사용하는 채점 대조, SPATEX 학습 구성의 추론 영향 대조, PhaseCoder 다화자 창 검증은 다음 명령으로 실행했다.

```bash
"$r/env/community/bin/python" tools/restore_community_score_lock.py
for scope in pilot full; do "$r/env/community-first-score-metrics/bin/python" tools/community_scorer_version_control.py "$scope"; done
"$r/env/community/bin/python" tools/community_scorer_version_control.py compare-first-score
"$r/env/spatex/bin/python" tools/verify_spatex_activity_objective.py
p="$r/outputs/phase-locata-tracked"
"$r/env/data/bin/python" recipes/phasecoder_locata_diagnostic.py "$p" --appendix-grid --microphone-centroid --recorded-clock --challenge-vad-dir "$r/outputs/phase-locata-challenge-clock" --all-source-angles --frame-export "$p/challenge-clock-all-source-angles.npz"
"$r/env/community/bin/python" tools/verify_phase_overlap_targets.py --acquire
```

두 DiariZen 모델의 배포 이력, AISHELL-4의 dscore 오류 시간, RAMC v2 독립 실행 및 MOSS의 전체 길이 요청 대조에 사용한 명령이다. 두 입력 변환본을 교차시키는 AISHELL-4 시험은 이미 보존한 모노 파일을 사용한다. 원래 두 독립 점수는 각 설치가 8채널 원음에서 따로 생성했다.

```bash
python tools/verify_diarizen_release_history.py
"$r/env/diarizen-independent/bin/python" tools/diarizen_aishell_error_components.py --pilot
"$r/env/diarizen-independent/bin/python" tools/diarizen_aishell_error_components.py
CUDA_VISIBLE_DEVICES= "$r/env/diarizen-independent/bin/python" recipes/diarizen_sox_segment_probe.py --model diarizen-v2 --first-chunk
"$r/env/diarizen-independent/bin/python" tools/audit_ramc_reference.py --score "$r/outputs/diarizen-v2-independent-ramc" --pilot
"$r/env/diarizen-independent/bin/python" tools/audit_ramc_reference.py --score "$r/outputs/diarizen-v2-independent-ramc"
flock "$r/large-gpu.lock" python recipes/scheduled_gpu.py "$r/env/moss/bin/python" recipes/moss_native_serving_probe.py "/dev/shm/moss-serving-pilot-$(id -u)" "$r/outputs/moss-native-serving-full-movie" --full-movie --cutlass --ninja
"$r/env/moss/bin/python" tools/verify_moss_full_movie_backend.py
```

위 MOSS 요청의 원본 응답·명령·로그는 `.artifacts/outputs/moss-native-serving-full-movie/`에 있다. 응답 비교 명령만 실행하면 기존 파일을 검산할 수 있다. 새 서버 실행에는 별도의 빈 출력 경로가 필요하다.

Nemotron의 실제 RTTM 생성 분기와 AMI에서 추가 화자가 나타난 구간을 검산했다. 전체 검산은 CPU에서 완료한 녹음별 posterior와 원래 RTTM을 읽는다. 실행별 검산 결과를 저장해 중단 시 이어서 처리한다.

```bash
"$r/env/nemotron/bin/python" tools/compare_nemo_first_extra_tracks.py
"$r/env/nemotron/bin/python" tools/verify_nemo_timestamp_mode.py --pilot
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/nemotron/bin/python" tools/verify_nemo_timestamp_mode.py
"$r/env/nemotron/bin/python" tools/verify_nemo_native_scores.py nemo-sdm-0.32 "$r/outputs/nemo-sdm-0.32/logged-bypass-score.json"
"$r/env/dixtral-gpu/bin/python" tools/verify_dixtral_staged_pair.py --completed-groups
"$r/env/dixtral-gpu/bin/python" tools/verify_dixtral_staged_pair.py --capacity-group 1216
```

Nemotron의 원음 네 구간에 대해 두 소스의 GPU 중간값을 비교하고 cache 전송 시각을 확인했다. MOSS에서는 동일 서빙 환경에서 원음 두 건의 요청을 대조하고 800건의 기존 생성 토큰 기록을 확인했다.

```bash
for role in publication current compare
do
  flock "$r/large-gpu.lock" python recipes/scheduled_gpu.py "$r/env/nemotron/bin/python" recipes/nemo_publication_control.py "$role" --device cuda
done
"$r/env/nemotron/bin/python" tools/compare_nemo_first_extra_tracks.py --current
flock "$r/large-gpu.lock" python recipes/scheduled_gpu.py "$r/env/moss/bin/python" recipes/moss_native_serving_probe.py "/dev/shm/moss-serving-pilot-$(id -u)" "$r/outputs/moss-native-movies-ci-controls" --ci-controls --cutlass --ninja
"$r/env/moss/bin/python" tools/verify_moss_full_movie_backend.py --ci-requests
"$r/env/moss/bin/python" tools/verify_moss_full_movie_backend.py --budget-exposure
"$r/env/lseend/bin/python" tools/verify_lseend_author_fork.py
flock "$r/large-gpu.lock" python recipes/scheduled_gpu.py "$r/env/arraydps-gpu/bin/python" tools/verify_arraydps_mixture_stft_cache.py --device cuda --trace-differences
CUBLAS_WORKSPACE_CONFIG=:4096:8 flock "$r/large-gpu.lock" python recipes/scheduled_gpu.py "$r/env/arraydps-gpu/bin/python" tools/verify_arraydps_mixture_stft_cache.py --device cuda --trace-differences --deterministic-control
python tools/estimate_dicow_time.py --completed-prefix 768 --output evidence/inputs/dicow-cost-postboot-768.json
```

MSDWild 구간과 RAMC 표식의 대조에는 각 저장소의 고정 버전이 필요하다. 다음 명령은 원래 추론 결과와 발표된 이전 모델의 평가표를 검산한다.

```bash
git clone https://github.com/pyannote/datasets-pyannote.git "$r/src/pyannote-dataset-protocols"
git -C "$r/src/pyannote-dataset-protocols" checkout --detach df76b39ea5e15ac60f781eafa9e66feb0a7061b8
git clone https://github.com/FrenchKrab/datasets-pyannote.git "$r/src/plaquet-datasets-pyannote"
git -C "$r/src/plaquet-datasets-pyannote" checkout --detach 5f1b1b33216d05afb121d629c58e418fc96e77bf
"$r/env/community/bin/python" tools/verify_pyannote_msd_fork.py
"$r/env/community/bin/python" tools/verify_pyannote_msd_fork.py --full
"$r/env/community/bin/python" tools/verify_ramc_overlap_recipe.py
"$r/env/community/bin/python" tools/verify_ramc_overlap_recipe.py --full
CUDA_VISIBLE_DEVICES= "$r/env/dicow-independent/bin/python" tools/verify_dicow_sdm_mask_pair.py
```

ArrayDPS의 호스트 분기 대조는 Table 4 원음의 기존 400단계 시행·seed·패키지 버전을 확인하고 격리된 소스에서 한 시행을 수행한다. CUDA 대조 결과는 전용 출력 경로에 저장한다.

```bash
"$r/env/arraydps-independent/bin/python" tools/verify_arraydps_schedule_dispatch.py
flock "$r/large-gpu.lock" python recipes/scheduled_gpu.py "$r/env/arraydps-independent/bin/python" tools/verify_arraydps_schedule_dispatch.py --full
```

Table 2 고정 관측 캐시의 결정적 검증은 같은 seed와 실행 환경의 원본 파형을 대조군으로 읽고 후보의 400단계를 처음부터 실행한다. 완료한 대조가 있는 환경에서는 위에 연결한 SHA-256 기록을 사용한다.

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 flock "$r/large-gpu.lock" python recipes/scheduled_gpu.py "$r/env/arraydps-independent/bin/python" tools/probe_arraydps_cached_inference.py --deterministic-control
```

AliMeeting 정답 대조는 공급자가 배포한 20개 TextGrid와 각 원음의 SHA-256을 검사하며, 입력 준비 환경의 TextGrid 파서와 고정된 연구자 변환기를 사용한다.

```bash
CUDA_VISIBLE_DEVICES= "$r/env/community/bin/python" tools/verify_alimeeting_textgrid_recipe.py
CUDA_VISIBLE_DEVICES= "$r/env/community/bin/python" tools/verify_alimeeting_textgrid_recipe.py --full
```

증거 파일에 대한 테스트와 전체 무결성 검증은 다음 명령으로 실행한다. 원래 파형·가중치 및 환경별 출력은 파일별 색인에 기록된 경로를 사용한다.

```bash
python tools/test_evidence_layers.py
python tools/archive_evidence.py
python tools/verify_evidence.py
python tools/restore_recorded_manifests.py
python tools/verify_spatex_upstream_rir.py
```

ArrayDPS의 재시작 증거 대조는 각 설치의 기존 파형과 원음 manifest, seed, 실행기 및 diffusion 설정을 점검한다.

```bash
CUDA_VISIBLE_DEVICES= "$r/env/arraydps-independent/bin/python" tools/verify_arraydps_resume_protocol.py
CUDA_VISIBLE_DEVICES= "$r/env/arraydps-independent/bin/python" tools/profile_arraydps_storage.py
```

AMI SDM 두 화자 구간 조건의 16회의 단어 오류 차이와 디코더 입력을 검산한 명령이다. 아래 NeMo 명령은 두 환경의 RTTM 해시를 검사하고 네 지연에서 최초 추가 트랙과 원배포 AMI XML의 교집합을 구한다.

```bash
r=$(realpath .artifacts)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' "$r/env/dicow-paper/bin/python" tools/verify_dicow_sdm_conditioning.py
python tools/verify_nemo_ami_manual_events.py
```

Dixtral의 두 환경에서 완료한 동일 배치에 대해 다섯 참조와 생성 원문을 대조하고, 첫 반복 사례를 원음에서 다시 전처리한 명령이다.

```bash
r=$(realpath .artifacts)
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false "$r/env/dixtral-gpu/bin/python" tools/verify_dixtral_summary_repetitions.py
"$r/env/dixtral-gpu/bin/python" tools/verify_dixtral_repeat_scores.py
```

DiCoW AMI SDM 정답 구간의 독립 원음 실행과 EMMA 의존성 대조는 아래 명령으로 재개할 수 있다. 독립 평가 출력 디렉터리에는 사용한 배치 순서와 입력 해시가 기록된다. 이미 실행 중인 동일 조건은 출력 디렉터리 잠금에서 대기한다.

```bash
r=$(realpath .artifacts)
DICOW_COMPACT_CTC=1 DICOW_CACHE_CUT_FEATURES=1 HF_HUB_OFFLINE=1 TMPDIR=/dev/shm "$r/env/dicow-independent/bin/python" recipes/dicow_batches.py "$r/data/manifests/ami/ami-sdm_cutset_test.jsonl.gz" "$r/outputs/dicow-independent-ami-sdm-oracle-native" --expected 16 --group-size 1 --whole-benchmark-lease --checkpoint-speaker-batches
PYTHONPATH=tools python -c "from dicow_runs import audit_native_ami; audit_native_ami('ami-sdm', False, repeat=True)"
python tools/results.py --model dicow
python tools/verify_dicow_emma_history.py
python tools/prepare_emma_meeteval_control.py
PYTHONPATH="$r/env/emma-meeteval-043" "$r/env/dicow-independent/bin/python" tools/verify_dicow_emma_score.py sdm diar --native --session EN2002a --publication-version-control
PYTHONPATH="$r/env/emma-meeteval-043" "$r/env/dicow-independent/bin/python" tools/verify_dicow_emma_score.py sdm diar --native --publication-version-control
python tools/profile_dicow_ami_runs.py
```

PhaseCoder RSL2019의 배포 이력과 두 설치가 확보한 스테레오 녹음의 RIFF 헤더, 공식 압축 파일 해시 및 정상 대조 녹음은 아래 명령으로 확인했다.

```bash
python tools/verify_phase_rsl_distribution_history.py
```

Nemotron AMI SDM 0.32초 조건의 최초 추가 트랙과 원래 헤드셋을 비교한 명령이다. 원음 세 회의에서 각각의 배열 입력 64초와 참여자별 마이크의 같은 구간을 확인하며, 재실행 시 저장한 공식 바이트 범위와 SHA-256을 확인한다.

```bash
python tools/verify_nemo_ami_headset_events.py
```

기존 20개 PASS에 대한 원음·독립 실행 증거 검산 명령은 `python tools/audit_1033_passes.py`다. Git에 저장된 과거 실행 증거의 내용 검산과 저장 공간 회수에는 다음 명령을 사용했다.

```bash
ionice -c3 nice -n 15 python tools/pack_evidence_history.py manifests
ionice -c3 nice -n 15 python tools/pack_evidence_history.py archives
git fsck --connectivity-only --no-dangling HEAD c4eab7192 1422325c48361e3fbfa67538d5831c5edb525ceb
```

DiCoW의 정답 기반 화자 매핑을 제거한 AMI SDM 추정 화자 조건은 아래 명령으로 검증한다. 공식 어댑터는 A와 B가 개별 원음 추론으로 만든 RTTM을 각각 읽는다. 수정된 실행기는 직접 변환한 예측 ID를 `manifests-diar/predicted`에 보존하며 결과는 별도의 `diar-direct` 경로에 쓴다. 배치 순서, 샘플 수 및 허용 오차는 그대로 적용한다.

```bash
r=$(readlink -f .artifacts)
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/dicow-paper/bin/python" tools/verify_dicow_predicted_ids.py
DICOW_COMPACT_CTC=1 python tools/run_dicow_primary.py predicted --datasets ami-sdm --cache-cut-features --checkpoint-speaker-batches --wait-inputs
DICOW_COMPACT_CTC=1 DICOW_CACHE_CUT_FEATURES=1 python tools/repeat_dicow.py
```

MOSS 장시간 회의의 마지막 발화 대조는 아래 명령으로 검증한다. 두 번째 명령은 AISHELL-4 원음 8채널의 주석된 발화와 주석 이후 구간을 각각 CPU에서 추론한다. 각 구간 출력이 이미 있으면 원음·프롬프트·가중치·파형 해시를 대조한다.

```bash
r=$(readlink -f .artifacts)
python tools/verify_moss_meeting_endpoints.py
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/moss/bin/python" recipes/moss_aishell_tail_control.py
```

### DiariZen MSDWild 기본 배치 대조

기존 배치 4의 두 전체 분할 출력을 보존한 상태에서, 두 릴리스의 기본 TOML로 같은 공개 녹음 전체를 추론했다. 다음 명령은 새 진단 디렉터리에서 실행한다.

```bash
r=$(realpath .artifacts)
for model in diarizen diarizen-v2; do
    log="$r/logs/$model-release-batch-msdwild-control.log"
    dest="$r/outputs/$model-release-batch-msdwild-control"
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$r/env/diarizen-independent/bin/python" recipes/ami.py "$model" smoke "$dest" --smoke-file "$r/data/msdwild/raw_wav/00066.wav" > "$log" 2>&1
done
python tools/verify_diarizen_msdwild_batch.py
```

### PhaseCoder RSL2019 재개 중 임시 캐시 회수

RSL2019 개발 음원을 두 환경에서 끝까지 디코딩한 실행 단위는 `official-speech@rsl-primary`와 `official-speech@rsl-independent`다. 두 번째 환경도 자체 SQLite 파일에 원음별 출력과 마스크를 저장했다. 완성된 원본과 대조 기록은 아래 명령으로 검증했다.

```bash
r=$(realpath .artifacts)
python tools/verify_phase_dev_repeat.py --pilot
python tools/verify_phase_dev_repeat.py
"$r/env/phasecoder/bin/python" tools/verify_phase_rsl_utterance_inventory.py --full
"$r/env/phasecoder/bin/python" tools/verify_phase_rsl_archive_metadata.py --pilot
"$r/env/phasecoder/bin/python" tools/verify_phase_rsl_utterance_generation.py --pilot
```

`python tools/reclaim_rsl_read_ranges.py --follow`는 RSL2019 개발 분할의 두 기존 스트리밍 실행을 확인하고 둘 중 느린 실행도 통과한 구간 중에서 SHA-256을 다시 확인한 임시 압축 블록만 회수한다. 한 실행이 종료되면 함께 종료한다. 확인 기록은 `.artifacts/logs/rsl-consumed-range-cache.jsonl`에 추가한다.

### DiCoW 추정 화자 ID의 첫 모델 출력 차이

기본값으로 돌아간 재실행은 위의 수정된 AMI SDM 추정 화자 실행에서 첫 회의가 완료된 후 가능하다. 진단은 CPU FP32로 원음 30초 구간 2개의 공식 특징·화자 마스크·인코더·CTC 및 한 디코더 단계의 값을 대조한다. 첫 전체 회의의 전사와 단어 오류도 검산한다.

```bash
r=$(realpath .artifacts)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 "$r/env/dicow-paper/bin/python" tools/verify_dicow_direct_encoder.py
```

### MOSS 재부팅 후 녹음 단위 재개

`--list-pending`은 모델을 로드하기 전에 기존 결과의 원음 해시, 실행 환경, checkpoint, prompt, 생성 설정 및 기록된 출력 SHA-256을 검산한다. AISHELL-4 원본의 채널 평균 증거도 대조한다. 출력은 원래 평가 순서의 미완료 index이다. 두 환경의 장시간 회의 서비스와 Podcast 재개기는 GPU 잠금을 요청할 때 이 목록을 사용한다. 새 전사는 전사 파일과 해시를 디스크에 동기화한 뒤 공개한다.

```bash
r=$(realpath .artifacts)
"$r/env/moss-independent/bin/python" recipes/moss_release_eval.py aishell "$r/outputs/moss-aishell-original-independent" --aishell-original --list-pending
python tools/verify_moss_resume_queue.py
```

실제 5개 출력 디렉터리에서 완료 녹음 41개를 검증했다. 이 중 30개는 이번 부팅 전에 끝난 녹음이다. 이전 시작 루프는 이 30개도 차례로 GPU 잠금에 대기시킨 뒤 완료 여부를 검사했다. 바뀐 시작 루프는 첫 검산 후 이들에 대한 잠금 요청을 건너뛴다. 임시 출력만 있는 경우, 전사 본문 변조, 다른 실행 환경, 원음 해시 변조를 시험했다. 기존 정상 실행은 계속 유지했다. [출력별 SHA-256 및 손상 대조](evidence/inputs/moss-reboot-gpu-queue.json)

### ArrayDPS Table 7의 PESQ 발화 검출

두 설치에서 실제 scorer가 두 원음 쌍에 대해 읽은 VAD 구간, 정렬 지연 및 반환값을 검사한다. 각 명령은 자신의 CPU 프로세스에만 GDB 관찰기를 붙인다.

```bash
r=$(realpath .artifacts)
"$r/env/arraydps-gpu/bin/python" tools/trace_arraydps_pesq_vad.py
"$r/env/arraydps-independent/bin/python" tools/trace_arraydps_pesq_vad.py
```

### Dixtral ASR 실행 상태 복구

Table 3 Dixtral ASR의 완료 원음 그룹, 채점, 실행시간은 `python tools/profile_dixtral_asr_groups.py`로 다시 검산한다. 다음 재부팅에서 두 실행을 복구하는 명령은 `systemctl --user start official-speech@dixtral-asr-primary official-speech@dixtral-asr-independent`이다. 이미 검증된 그룹을 먼저 읽고 다음 미완료 그룹에서 원음 추론을 이어간다.

### DiariZen AISHELL-4의 임베딩 및 클러스터링

같은 원음을 변환한 두 파형이 화자 임베딩, 클러스터 수 및 DER에 미친 영향을 재검산한다. 각 명령은 첫 마스크 변화 구간과 대조 구간, 또는 한 회의 전체의 저장된 중간값을 사용한다.

```bash
for model in diarizen diarizen-v2; do
  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .artifacts/env/diarizen-independent/bin/python recipes/diarizen_render_embeddings.py "$model"
  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .artifacts/env/diarizen-independent/bin/python recipes/diarizen_vbx_render_control.py "$model"
done
```

### DiCoW 혼합음의 화자 배치

혼합음 순서에 영향을 받는 화자 쌍을 검산한다. 정답 화자 두 명이 항상 한 쌍을 이루는 세 분할에서 공식 dataset의 인덱싱도 전수 검사한다.

```bash
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/dicow-paper/bin/python tools/verify_dicow_mixture_pair_membership.py
```

### MOSS Podcast 종료 위치 원음 대조

25개 전체 전사에서 마지막 어구를 공개 정답과 대조하고 첫 녹음의 종료 지점 앞뒤 네 발화를 각각 같은 가중치로 추론한다. 완료된 구간은 파형 및 설치 기록을 검산한다.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .artifacts/env/moss/bin/python recipes/moss_podcast_stop_control.py
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .artifacts/env/moss/bin/python tools/verify_moss_terminal_forward.py
.artifacts/env/moss/bin/python tools/verify_moss_podcast_error_bounds.py --pilot
.artifacts/env/moss/bin/python tools/verify_moss_podcast_error_bounds.py
```

AISHELL-4에서 양쪽이 각각 마친 첫 12개 원음의 전사·채점을 검산한 명령이다.

```bash
.artifacts/env/moss/bin/python recipes/moss_release_eval.py aishell .artifacts/outputs/moss-aishell-original --aishell-original --score --score-prefix 12
.artifacts/env/moss-independent/bin/python recipes/moss_release_eval.py aishell .artifacts/outputs/moss-aishell-original-independent --aishell-original --score --score-prefix 12
python tools/verify_moss_aishell_prefix.py --prefix 12
```

## DiCoW 혼합음의 독립 화자 구간 및 RSL2019 프레임 진단

교정된 DiCoW AMI SDM의 환경 B는 `python tools/compare_dicow_direct_sdm.py --independent`로 수정 전후 오류 수를 검산했다. `python tools/profile_dicow_ami_runs.py`는 양쪽의 완료된 원음 추론 로그에서 Trainer 시간을 읽는다. [공식 전체 평가 영수증](evidence/inputs/dicow-ami-sdm-diar-direct-native-paired.json)

PhaseCoder의 공개 무음 클래스로 채점 분모를 확인하려면 `.artifacts/env/phasecoder/bin/python tools/verify_phase_rsl_source_class.py --pilot`으로 첫 개발·시험 녹음을 대조한 뒤, 같은 명령에서 `--pilot`을 빼고 실행한다. 두 환경의 독립 출력 및 모델·원음 해시를 검사한다. [두 환경 전체 결과](evidence/inputs/phase-rsl-source-class.json)

DiCoW 혼합음 7개 분할에서 환경 B의 CPU 화자 구간 추론은 `systemctl --user start official-speech@dicow-mixture-masks-independent.service`로 재개한다. 원음, 고정 입력 목록과 모델을 읽고 B에만 RTTM을 저장한다. 단일 화자 분할의 첫 32개 원음과 A/B 출력을 `python tools/verify_dicow_lsmix_masks.py --count 32`로 검증했다. [양쪽 실행 명령 및 FLAC·RTTM SHA-256](evidence/inputs/dicow-lsmix1-mask-pair-32.json)

PhaseCoder RSL2019 개발 분할의 공개 스테레오 입력 한 건에 대한 Acc@10 범위는 `python tools/verify_phase_rsl_missing_bounds.py`로 재계산한다. 계산에는 앞서 검증한 전체 원음 목록과 두 환경에서 보존한 독립 추론의 프레임 수가 필요하다. [프레임 수와 검증 결과](evidence/inputs/phase-rsl-stereo-coverage-bounds.json)

배포된 MATLAB 발화 길이 표를 144개 위치의 실측 창 수와 대조하려면 `.artifacts/env/phasecoder/bin/python tools/verify_phase_rsl_utterance_generation.py --compare-positions`를 실행한다. [원음 길이, 위치별 일치 건수, 파형 대조](evidence/inputs/phase-rsl-duration-transfer.json)

RSL2019의 MATLAB 파일 전체 감사는 `systemctl --user start official-speech@rsl-source-metadata.service`로 재개한다. 첫 스캔이 실행 중이면 완료를 기다린다. 배포 아카이브 전체의 MD5·SHA-256 검사가 끝나면 추출한 파일과 두 원음 디코더의 창 수를 대조한다.

Dixtral의 LibriSpeechMix 단일 화자 원문·채점 검사는 `.artifacts/env/dixtral-independent/bin/python tools/verify_dixtral_lsmix_references.py --count 256`으로 실행했다. 이 명령은 전체 2,620개 FLAC·정답을 확인하고 양쪽 원음 추론이 끝난 첫 256개의 오류 수를 검산한다. [공식 정답·모델 출력 대조](evidence/inputs/dixtral-lsmix1-references-256.json)

## 장면별 원본 CSV와 문항별 실행 검산

`python tools/verify_spatex_source_exports.py`는 고정된 저자 소스에서 모든 과거 CSV를 읽고 원본 상세 파일의 SHA-256과 대조한다. `python tools/dixtral_qa_native.py audit-progress`는 환경별로 완료한 네 문항 배치를 검산하고, `python tools/verify_dixtral_staged_pair.py --completed-groups`는 양쪽의 공통 배치에서 실제 답변을 비교한다.

## MOSS 정답 배포 이력 및 DiCoW IHM 원음 검산

교정된 AMI IHM 추정 화자 조건에서 환경 B의 원음부터 생성한 출력을 검증한 명령이다. 두 채점 구현과 환경별 결과를 모두 대조한다.

```bash
.artifacts/env/dicow-paper/bin/python tools/verify_dicow_ami_scores.py ihm diar-direct --native --repeat
.artifacts/env/dicow-paper/bin/python tools/verify_dicow_emma_score.py ihm diar-direct --native --repeat
.artifacts/env/dicow-paper/bin/python tools/compare_dicow_ami_runs.py ihm diar-direct --native
python tools/profile_dicow_ami_runs.py
```

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/env/moss/bin/python tools/verify_moss_label_revisions.py --acquire --pilot
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/env/moss/bin/python tools/verify_moss_label_revisions.py
python tools/verify_dicow_ihm_diarization_pair.py
```

첫 명령은 잠긴 revision의 배포 트리와 metadata를 받아 최소 사례를 검산한다. 두 번째는 저장된 전사를 고정하고 두 배포본의 원음 825개와 정답 차이를 전수 대조한다. 세 번째는 완료된 독립 화자 분할에서 AMI IHM-mix 원음 16개, RTTM과 추정 화자 디코더 입력을 검산한다. [MOSS 녹음별 결과](evidence/inputs/moss-evaluation-label-history.json) · [DiCoW 입력 비교](evidence/inputs/dicow-ihm-direct-diarization-pair.json)

## SPATEX 데모, PhaseCoder 원발화 길이, MOSS AliMeeting 12개 대조

```bash
for scene in fixed matched unmatched; do
    PRA_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .artifacts/env/spatex/bin/python recipes/spatex_demo_duration.py "$scene"
done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/env/phasecoder/bin/python tools/verify_phase_rsl_utterance_generation.py --available-tables
python tools/verify_moss_ali_chain.py --prefix 12
```

PhaseCoder는 최초 검산에서 확보한 위치별 스크립트·길이표 목록을 고정한다. MOSS 명령은 양쪽 별도 원음 실행과 각 환경의 12개 녹음 채점 결과를 검산한다. [PhaseCoder 검산 범위](evidence/inputs/phase-rsl-utterance-generation-available.json) · [MOSS 입력·출력·점수](evidence/inputs/moss-alimeeting-first-12-pair.json)

## Dixtral의 두 공식 마스크, 원음 구간, NSF-QA 배치 추적

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.artifacts/env/dixtral-gpu/bin/python
CUDA_VISIBLE_DEVICES='' "$py" tools/verify_dixtral_ami_inputs.py --pilot
CUDA_VISIBLE_DEVICES='' "$py" tools/verify_dixtral_ami_inputs.py
CUDA_VISIBLE_DEVICES='' "$py" tools/verify_dixtral_mask_history.py ami-sdm --acquire --pilot
for subset in ami-sdm nsf lsmix-1 lsmix-2 lsmix-3; do
    CUDA_VISIBLE_DEVICES='' "$py" tools/verify_dixtral_mask_history.py "$subset"
done
CUDA_VISIBLE_DEVICES='' "$py" tools/verify_dixtral_mask_encoder.py ami-sdm
CUDA_VISIBLE_DEVICES='' "$py" tools/verify_dixtral_mask_encoder.py lsmix-1
python tools/verify_dixtral_mask_decode.py lsmix-2
python tools/verify_dixtral_mask_decode.py lsmix-3
CUDA_VISIBLE_DEVICES='' "$py" tools/verify_dixtral_summary_attention.py --completed-gpu
```

두 CPU 전사 명령은 완료된 출력과 native 채점 로그가 있으면 이를 검산하며, 없으면 해당 진단 입력만 원음부터 처리한다. 원음과 함께 공급한 과거 마스크는 가중치 업로드 시점의 저자 커밋에서 가져온다. AMI의 동일 GPU 대조가 재개 대상이면 `flock --exclusive "$(realpath .artifacts)/large-gpu.lock" python tools/verify_dixtral_mask_decode.py ami-sdm`을 사용한다. 실행 중인 서비스는 `systemctl --user status official-dixtral-ami-mask-history.service`에서 확인한다. [원음별 CPU 결과](evidence/inputs/dixtral-lsmix-2-mask-decoding.json) · [GPU attention 추적](evidence/inputs/dixtral-native-summary-attention-gpu.json)

## AMI 원배포 정답 대조와 MOSS Podcast 입력·종료 검증

```bash
python tools/verify_lseend_ami_manuals.py --pilot
python tools/verify_lseend_ami_manuals.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/lseend/bin/python tools/verify_lseend_segment_conversion.py --pilot
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/lseend/bin/python tools/verify_lseend_segment_conversion.py
python tools/moss_serving_runtime.py run /dev/shm/moss-serving-pilot-1000 recipes/moss_podcast_request_inputs.py --pilot
python tools/moss_serving_runtime.py run /dev/shm/moss-serving-pilot-1000 recipes/moss_podcast_request_inputs.py
python tools/verify_moss_podcast_terminal_pair.py --control-only
python tools/verify_moss_podcast_terminal_pair.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PWD/.artifacts/env/moss/bin/python" tools/verify_moss_terminal_forward.py
python tools/verify_dixtral_staged_pair.py --completed-groups
```

AMI 검사는 배포 파일의 크기와 SHA-256을 다운로드 시 확인한다. MOSS의 입력 검사는 고정된 SGLang 설치에서 원음부터 실행하며 완료한 녹음별 파일을 검증 후 재사용한다. 종료 토큰 검산은 두 환경에서 실제 생성한 전사와 B의 원시 모델 출력을 연결한다. [AMI 배포 파일](locks/ami-manual-archives.json) · [MOSS 생성 증거](evidence/inputs/moss-podcast-terminal-paired-episodes.json)

## Dixtral 버전별 첫 원음 배치와 MOSS HTTP 채점 텍스트

다음 명령으로 저장된 근거를 검산할 수 있다. Dixtral CPU 비교는 두 버전에서 이미 완료한 배치를 검증 후 재사용한다.

```sh
python tools/verify_dixtral_mask_decode.py ami-sdm
python tools/verify_dixtral_torch210.py cpu
python tools/moss_serving_runtime.py run /dev/shm/moss-serving-pilot-1000 tools/verify_moss_http_transcripts.py --pilot
python tools/moss_serving_runtime.py run /dev/shm/moss-serving-pilot-1000 tools/verify_moss_http_transcripts.py
```

고정 GPU 패키지의 다운로드 위치 및 SHA-256은 설치 명세에 기록했다. [패키지 명세](locks/dixtral-torch210-cuda.json)

Dixtral 단일 화자 전체 분할과 CPU 진단을 검산하는 명령이다. `--pinned-runtime`은 환경별로 분리된 CUDA 2.10 설치와 출력 디렉터리를 선택한다. 기존 2.8.0 측정 전체는 원래 출력 디렉터리에 보관했다.

```sh
r=$(realpath .artifacts)
"$r/env/dixtral/bin/python" tools/verify_dixtral_lsmix_references.py --count 2620
HF_HUB_OFFLINE=1 "$r/env/dixtral/bin/python" tools/verify_dixtral_asr_postprocessing.py cpu
HF_HUB_OFFLINE=1 "$r/env/dixtral/bin/python" tools/verify_dixtral_asr_reference_inputs.py
"$r/env/dixtral-gpu/bin/python" tools/dixtral_torch210_runtime.py build
"$r/env/dixtral-independent/bin/python" tools/dixtral_torch210_runtime.py build --independent
python tools/verify_dixtral_cuda_installations.py
python tools/verify_dixtral_torch210.py cuda
python tools/run_dixtral_asr.py --pinned-runtime lsmix-1
python tools/run_dixtral_asr.py --pinned-runtime --independent lsmix-1
```

### MOSS Podcast 종료 및 인코더 진단, RSL2019 메타데이터 검산

다음 명령은 완료된 양쪽 원음 추론의 종료 기록, 고정 버전 서빙 코드의 요청 처리, 원음 11번의 두 음향 청크, 다운로드를 마친 RSL2019 메타데이터와 원음 프레임 수를 각각 검사한다. 대조의 적용 범위와 결과는 [원인 보고서](root_cause_report.md)에 있다.

```bash
r=$(realpath .artifacts)
python tools/verify_moss_podcast_terminal_pair.py --observed-through 13
python tools/verify_moss_server_limits.py
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$r/src/moss" "$r/env/moss/bin/python" tools/verify_moss_encoder_chunks.py cpu
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/phasecoder/bin/python" tools/verify_phase_rsl_utterance_generation.py
```

### 11월 27일 RSL2019 발화 순서와 긴 원음 서버 대조

```bash
r=$(realpath .artifacts)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/phasecoder/bin/python" tools/verify_phase_rsl_utterance_order.py --pilot
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/phasecoder/bin/python" tools/verify_phase_rsl_utterance_order.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$r/env/phasecoder/bin/python" tools/verify_phase_rsl_phrase_audio.py
python tools/prepare_moss_vllm_sources.py
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$r/env/moss/bin/python" tools/verify_moss_vllm_frontend.py --pilot
"$r/env/moss/bin/python" tools/verify_moss_vllm_frontend.py
PYTHONPATH="$r/src/moss" "$r/env/moss/bin/python" tools/verify_moss_podcast_serving_result.py
CUDA_VISIBLE_DEVICES="" "$r/env/dixtral/bin/python" tools/verify_dixtral_asr_postprocessing.py cuda
```

마지막 명령은 실제 CUDA 2.10 생성 토큰을 두 공식 소스 버전의 후처리기로 재검산한다. 두 Dixtral 전체 작업의 정상 진입점과 환경별 실제 명령을 보존했다. [전체 작업 인수 기록](evidence/inputs/dixtral-pinned-runtime-handoff.json) · [MOSS 실서버 원음·응답·완료 기록](evidence/inputs/moss-podcast11-native-serving-coverage.json)

### Movies 채점기 대조와 Dixtral 버전별 원음 검산

다음은 설치된 진단 환경에서 실행한 명령이다. Movies는 동일 전사의 채점 차이를 재검산한다. Dixtral은 기존 2.8과 새 2.10 출력을 서로 다른 디렉터리에서 읽고 원음과 대조한다. 양쪽 2.10 전체 추론의 시작 명령은 앞의 LibriSpeechMix 절에 있다.

```bash
r=$(realpath .artifacts)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHONPATH="$r/env/mova-cpcer-overlay" "$r/env/community/bin/python" tools/verify_moss_mova_scoring.py
PYTHONPATH="$r/env/mova-cpcer-overlay" "$r/env/community/bin/python" tools/verify_moss_mova_scoring.py --full
"$r/env/dixtral-gpu/bin/python" tools/verify_dixtral_lsmix_references.py --count 512 --pinned-runtime
"$r/env/dixtral-gpu/bin/python" tools/verify_dixtral_lsmix_references.py --count 512 --cross-runtime independent
s="$r/staging/dixtral-rapidfuzz-cp312"
py="/dev/shm/dixtral-torch210-$(id -u)/venv/bin/python"
PYTHONPATH="$s/overlay" RAPIDFUZZ_IMPLEMENTATION=cpp HF_HUB_OFFLINE=1 "$py" tools/verify_dixtral_asr_postprocessing.py cuda
PYTHONPATH="$s/overlay" RAPIDFUZZ_IMPLEMENTATION=cpp "$py" tools/verify_dixtral_cp312_alignment.py
```

RapidFuzz 2.13.7의 PyPI 소스 SHA-256은 `8d3e252d4127c79b4d7c2ae47271636cbaca905c8bb46d80c7930ab906cf4b5c`이다. 별도로 풀어 둔 원본에서 아래 명령으로 3.12 전용 바인딩을 빌드했다. 실행 중인 모델 가상환경에는 설치하지 않았다. [원본·생성 소스·wheel 해시](evidence/inputs/dixtral-cp312-edit-alignment.json)

```bash
src="$s/regenerated/rapidfuzz-2.13.7"
for module in "$src"/src/rapidfuzz/{,distance/}*.pyx; do
    "$r/env/dixtral-gpu/bin/cython" --cplus -3 -I "$src/src" -I "$src/src/rapidfuzz" -I "$src/src/rapidfuzz/distance" -X legacy_implicit_noexcept=True "$module" -o "${module%.pyx}.cxx"
done
RAPIDFUZZ_BUILD_EXTENSION=1 CMAKE_BUILD_PARALLEL_LEVEL=1 CMAKE_ARGS=-DCMAKE_POLICY_VERSION_MINIMUM=3.5 TMPDIR="$s/tmp" pip --python "$py" wheel --no-deps --no-cache-dir --wheel-dir "$s/rebuilt" "$src"
pip --python "$py" install --no-cache-dir --no-deps --no-index --no-compile --target "$s/overlay" "$s"/rebuilt/*.whl
```

## NOTSOFAR 장치·배치, MOSS 독립 출력, Dixtral 출판본 대조

저장소 루트에서 실행했다. NeMo 배치 검사는 완료된 원음 추론의 텐서·로그 해시를 확인한다. MOSS의 네 채점 호출에는 해당 환경이 원음에서 생성한 첫 17개 예측이 필요하다.

```bash
r=$(realpath .artifacts)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES='' "$r/env/dixtral-gpu/bin/python" tools/verify_nemo_chime_headset_sources.py
CUDA_VISIBLE_DEVICES='' "$r/env/nemotron/bin/python" tools/verify_nemo_headset_batch_order.py
for role in moss moss-independent; do
    ali=moss-ali-mean
    ais=moss-aishell-original
    if [[ $role == moss-independent ]]; then
        ali=moss-alimeeting-independent
        ais=moss-aishell-original-independent
    fi
    CUDA_VISIBLE_DEVICES='' "$r/env/$role/bin/python" recipes/moss_release_eval.py alimeeting "$r/outputs/$ali" --score --score-prefix 17
    CUDA_VISIBLE_DEVICES='' "$r/env/$role/bin/python" recipes/moss_release_eval.py aishell "$r/outputs/$ais" --aishell-original --score --score-prefix 17
done
python tools/verify_moss_ali_chain.py --prefix 17
python tools/verify_moss_aishell_prefix.py --prefix 17
python tools/verify_dixtral_proceedings.py
```

마지막 명령은 ISCA의 HTML과 PDF를 `.artifacts/docs/dixtral-isca/` 아래 원래 파일명으로 읽는다. [ISCA HTML](https://www.isca-archive.org/interspeech_2026/polok26b_interspeech.html) · [PDF와 SHA-256](evidence/inputs/dixtral-isca-proceedings.json)

## MOSS 회의 정답 순서 및 Podcast 종료 확인

원 배포 TextGrid 40개, 각 회의 코퍼스의 앞 17개에 대한 양 환경의 출력, Podcast B의 앞 16개 출력으로 실행했다. 외부 TextGrid 변환기는 별도 CPython 3.12.3 환경에 설치한 TextGrid 1.6.1과 setuptools 84.2.1을 사용한다. 아래 두 회의 검사는 고정한 M2MeT 커밋의 변환기 Git blob을 검산한다.

```bash
r=$(realpath .artifacts)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CUDA_VISIBLE_DEVICES='' "$r/env/moss/bin/python" tools/verify_moss_meeting_turn_order.py --pilot
CUDA_VISIBLE_DEVICES='' "$r/env/moss/bin/python" tools/verify_moss_meeting_turn_order.py
python tools/verify_moss_podcast_terminal_pair.py --observed-through 15
```

ArrayDPS 400단계의 기존 실행과 Dixtral 저자 지정 환경의 원음 1,024쌍은 다음 명령으로 검증했다.

```bash
r=$(realpath .artifacts)
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$r/env/arraydps-gpu/bin/python" tools/profile_arraydps_runs.py
"$r/env/dixtral-gpu/bin/python" tools/verify_dixtral_lsmix_references.py --count 1024 --pinned-runtime
```

## 2026-11-28 야간 실행 명령

`r=$(realpath .artifacts)` 기준이다. GPU 주 작업은 `$r/large-gpu.lock`으로 직렬화되고, 보조 GPU 작업은 한 번에 하나만 실행한다(RTX 5080 16 GB에서 Dixtral 9.6 GB와 보조 작업 두 개를 겹치면 메모리가 부족하다).

```bash
# 독립 환경 화자 분할 반복(GPU 재개): DiariZen v2 NOTSOFAR·VoxConverse, Community-1 VoxConverse, AISHELL-4 고정 시드 변환
bash recipes/night_side_diar.sh diarizen-nsf        # → python tools/results.py --model diarizen
bash recipes/night_side_diar.sh diarizen-vox
bash recipes/night_side_diar.sh community-vox       # → python tools/results.py --model community
for j in aishell-r-base-a aishell-r-base-b aishell-r-v2-a aishell-r-v2-b; do bash recipes/night_side_diar.sh $j; done

# LS-EEND: 공식 test 출력값(100 ms)과 배포 metrics.py(10 ms) 재채점, 두 환경
"$r/env/lseend/bin/python" -I -B tools/lseend_frame_rescore.py test --out evidence/inputs/lseend-frame-rescore-test-primary.json
LSEEND_OVERLAY=lseend-independent-lightning-overlay "$r/env/lseend-independent/bin/python" -I -B tools/lseend_frame_rescore.py test \
    --run 'lseend-native-independent-{split}' --out evidence/inputs/lseend-frame-rescore-test-independent.json   # dev도 동일
python tools/results.py --model lseend

# Dixtral Table 3, PyTorch 2.10 고정 런타임: 환경 A 순서, 환경 B는 A가 허용 오차 안일 때만 시작
python -u tools/run_dixtral_asr.py --pinned-runtime ami-sdm lsmix-2 nsf lsmix-3
python -u tools/night_dixtral_b.py ami-sdm lsmix-2 nsf lsmix-3
python tools/results.py --model dixtral

# MOSS Podcast 종료 위치 통제(앞 600초 제거, 나머지 설정 동일)
flock "$r/large-gpu.lock" python recipes/scheduled_gpu.py "$r/env/moss/bin/python" -u recipes/moss.py \
    "$r/outputs/moss-podcast-token-budget-control/val_000000_from600s.wav" \
    "$r/outputs/moss-podcast-token-budget-control/val_000000_from600s.json" --max-new-tokens 65536

# Community-1 AliMeeting 한 회의의 dither 민감도(CPU)
"$r/env/community/bin/python" tools/community_ali_perturbation.py "$r/outputs/community-ali-dither-sensitivity" none 0 1 2 3 4 5 6 7

# 네 단계 상태표, 공통 화자 분할 평가와 채점기 교차 검증(모델 추론 없음)
python tools/status_levels.py
"$r/env/community/bin/python" research_baseline/diarization_benchmark.py --workers 8
"$r/env/community/bin/python" research_baseline/crosscheck_scorer.py
```
