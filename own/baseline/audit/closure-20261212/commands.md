# 재실행 패키지

기준 디렉터리는 `own/baseline`이다. 기존 코드, 다운로드·환경 설치 절차, 원시 예측, 등록 지표·공차, 학습·복원 및 독립 검산을 그대로 사용한다. 새 출력은 별도 경로에 만든다. `.artifacts`의 원음과 설치 환경은 Git 외부 의존성이다. 실행 전 기존 공유 자산을 연결한다. [기존 실행 패키지](../completion-20261212/commands.md) · [환경 lock](../../locks/environments/) · [공식 모델 원장](../../evidence/ledgers/official_protocol_manifest.json) · [Practical 기준과 조건 ID](../../evidence/ledgers/PRACTICAL_REPRODUCTION_LEDGER.csv)

```bash
d=audit/closure-20261212
pc=local/by_model/phasecoder
nm=local/by_model/nemotron
py=.artifacts/env/phasecoder-gpu/bin/python
npy=.artifacts/env/nemotron-official-cu13/bin/python
rev=ca3f93a516ff172e32951928aea6f96a977a7600
src="$PWD/.artifacts/src/Speech-$rev"
run=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
gpu () {
    env JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=.15 \
        XLA_FLAGS='--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true' \
        flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock "$py" -IB "$@"
}
cpu () { env JAX_PLATFORMS=cpu "$py" -IB "$@"; }
```

## Nemotron

공식 checkpoint SHA-256은 `867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d`다. 저장된 예측의 세션별 화자 수와 140셀 원장을 재검산한다. `nemo_complete_metrics.py`는 전달받은 전체 조건만 재채점하고 기존 원장과 같은 지표 순서로 새 CSV를 쓴다. 빈 인자 목록은 동결된 CSV를 복원한다.

```bash
"$npy" -B "$nm/nemo_count_sessions.py" "$run/counts.json"
cmp "$d/counts.json" "$run/counts.json"
PYTHONPATH="$src:$PWD/.artifacts/tools/nemo-ivan-logger" "$npy" -B "$nm/nemo_complete_metrics.py" "$run/cells.csv" audit/ivan-20261212/ca3f93a/ali-near-30.4
```

저자 준비 음원이 들어온 경우 아래 형식으로 **입력이 달라진** 조건만 실행한다. `HEADSET_DIR`에는 해당 녹음 ID의 16 kHz mono WAV가 있어야 한다. runner가 reference와 길이, sample format, 해시, 미사용 파일을 기록한다. 저자 명령만 확보된 경우에도 해당 입력 계약과 기존 바이트를 대조할 수 있다. 동일 시간축의 입력 계약 확인과 수치 허용오차를 함께 원장에 반영한다.

```bash
"$npy" -B "$nm/nemo_revision_eval.py" "$src" "$rev" ali-near 30.4 --prepared-headsets "$HEADSET_DIR" --root "$run/headset"
PYTHONPATH="$src:$PWD/.artifacts/tools/nemo-ivan-logger" "$npy" -B "$nm/nemo_complete_metrics.py" "$run/headset-cells.csv" "$run/headset/ca3f93a/ali-near-30.4"
```

기관 담당자에게 `LDC2022S14` Eval 음원·RTTM·UEM과 `LDC2001S97` 중 저자 명단 250건의 이용 권한 및 읽기 가능한 승인 경로를 요청한다. 보유 계약이 없으면 기관 승인 후 배포처 견적·라이선스를 진행한다. Disc 8은 기존 레시피의 후보 위치다. 저자 회신은 제품 ID와 manifest를 확인했고 실제 disc와 파일 대응은 배포본에서 확인해야 한다. `DIHARD_ROOT`는 배포 루트, `CALLHOME_ROOT`는 해당 자료 디렉터리, `PRIVATE_RESULTS`는 승인된 비공개 상위 경로다. 기존 1건을 포함해 259/259와 250/250일 때만 4개 latency를 시작한다. 저자 manifest의 offset/duration을 사용하며 배포 UEM 사용 여부는 별도 보존한다. [DIHARD 배포처](https://catalog.ldc.upenn.edu/LDC2022S14) · [CALLHOME 포함 배포처](https://catalog.ldc.upenn.edu/LDC2001S97) · [누락 파일 및 기존 기관 요청](../completion-20261212/author-requests.md)

```bash
pinned="$PWD/.artifacts/src/nemo-eval-$rev"
if ! test -d "$pinned"; then git -C .artifacts/src/nemotron worktree add --detach "$pinned" "$rev"; fi
"$npy" "$nm/nemo_revision_deps.py" "$pinned" "$rev"
"$nm/run_licensed_split.sh" dihard3 "$DIHARD_ROOT" "$pinned" "$PRIVATE_RESULTS/dihard-full"
"$nm/run_licensed_split.sh" callhome2 "$CALLHOME_ROOT" "$pinned" "$PRIVATE_RESULTS/callhome-full"
PYTHONPATH="$pinned:$PWD/.artifacts/tools/nemo-ivan-logger" "$npy" -B "$nm/nemo_complete_metrics.py" \
    "$PRIVATE_RESULTS/all-cells.csv" "$PRIVATE_RESULTS"/{dihard-full,callhome-full}/{30.4,1.04,0.64,0.32}
```

## PhaseCoder 공식 평가

Upstream `7db2e47c4653041d5a526236f6f61e44debf3efa`, 공개 v1 checkpoint 파일 명단 SHA-256 `53c4e4fa4618c54f8e656d82b8ab6d3543d04d5429788932a9c9ada776b5f707`. 저자의 명단을 정확한 녹음 ID와 250 ms 시작 시각의 CSV로 옮긴 후 아래와 같이 네이티브 예측을 결합한다. 마스크·가중치·정답 등 추가 열을 보존한다. 새 음원이 실제 명단에 포함되면 누락 key를 보고한다. 저자 scorer와 실제 입력 key를 확인한 이후 공식 점수를 등록한다. [공식 평가 설명](https://arxiv.org/html/2601.21124v2#S4.SS1) · [기존 공식 decoder 예측](../completion-20261212/)

```bash
python "$pc/phase_author_windows.py" rsl-test "$AUTHOR_WINDOW_CSV" "$run/native.csv"
cpu "$pc/phase_task3_alignment.py" "$run/task3.json"
cmp "$d/task3.json" "$run/task3.json"
cpu "$pc/phase_author_small.py" "$SMALL_ORBAX" "$SMALL_HPARAMS_JSON" "$run/author-small"
archive=.artifacts/data/rsl2019-archive-20261202/RSL2019.tar.gz
cpu "$pc/phase_small_endpoint.py" "$run/author-small/weights.npz" locata test dev --archive "$archive" \
    --dev-probes audit/phase-learning-20261211/rsl-cache-verification.json --output "$run/author-small/local-roster"
cpu "$pc/phase_pipeline_compare.py" endpoint --folder "$run/author-small/local-roster" --checkpoint "$run/author-small/weights.npz"
```

`phase_author_windows.py`의 dataset은 `rsl-dev`, `rsl-test`, `task12`, `task3`다. 공식 Small 제공 전에는 임시 Orbax로 exporter와 네 head/latent 출력의 수치 동등성을 검사했다. 이 테스트의 4개 출력은 방위·고도·거리 head와 latent다. 위 `local-roster` 점수에는 기존 로컬 평가 contract가 적용된다. 모델 설정이 다르면 importer가 실제 저자 설정과 구현 대조를 요구한다.

Gemma는 공식 revision과 adapter/projector, 변경 가중치, spatial token 설정, SFT 생성법·curriculum, 공식 질문·정답·parser·generation 설정이 있어야 Table 3 전체를 채점할 수 있다. 저자가 배포할 scorer 진입점은 현재 미상이다. 실제 로컬 11,000회 체크포인트 복원·G3 평가 진입점과 24개 측정 위치는 다음 자료에 있다. [로컬 Gemma 명령](../final-20261206/gemma.sh) · [로컬 24셀](../resolution-20261207/gemma-local-final.json) · [공식 24셀 등록](../../evidence/ledgers/FINAL_GEMMA_METRICS.csv)

## Small의 음향 입력과 학습

학습 시 RTX 5080 allocator 15%, 시작 전 디스크 여유 25 GB를 유지한다. 임시 RIR은 RAM 파일시스템을 사용한다. 사전 생성 명령은 요청한 범위만 저장한다. 설치된 배포판·공식 소스·이전 학습 parent·LibriSpeech·ESC-50·독립 검증 bank는 기존 패키지와 같다. 공개 측정 RIR은 SOFA URL과 원본 해시를 manifest와 대조한다. 실측 RIR에 합성곱한 음성과 실제 RSL/LOCATA 녹음은 별도 데이터다.

```bash
cache=/dev/shm/phase-shuffle-cache-v1
rooms=/dev/shm/phase-multibearing-v1
cpu "$pc/phase_reverb_ladder.py" --prepare
cpu "$pc/phase_reverb_ladder.py" --output "$run/ladder"
env OPENBLAS_NUM_THREADS=1 .artifacts/env/diarizen-gpu/bin/python -IB "$pc/phase_dechorate_data.py" /dev/shm/phase-dechorate "$run/dechorate-manifest.json"
cmp "$d/dechorate-manifest.json" "$run/dechorate-manifest.json"
cpu "$pc/phase_measured_eval.py" "$run/measured" --measured /dev/shm/phase-dechorate "$run/dechorate-manifest.json" --extra transfer4096 "$d/transfer/weights-4096.npz"
cpu "$pc/phase_multibearing_rooms.py" "$rooms" --first 0 --count 768
cpu "$pc/phase_prepare_compact.py" "$cache" 0 48 --receipt "$run/cache.json"
```

무작위 초기화 모델의 전체 계획은 670,000 clean update와 30,000 noisy update다. 실제 도달 단계는 보고서 C에 있다. 아래는 별도 새 디렉터리부터의 훈련 명령이다. 같은 출력 경로에서 목표 step을 높이면 저장된 파라미터·AdamW·update에서 재개한다. 기존 체크포인트를 이어가려면 첫 인자를 `"$d/scratch"` 등 해당 보존 경로로 지정한다. clean 전체 목표는 확인된 데이터 일반화 개선과 자원에 따라 결정한다.

```bash
gpu "$pc/phase_shuffle_train.py" "$run/scratch" --until 2048 --cache "$cache" --mode hybrid
gpu "$pc/phase_multibearing_train.py" "$run/transfer" "$rooms" --until 12288
gpu "$pc/phase_multibearing_train.py" "$run/distilled" "$rooms" --distill-parent "$run/transfer/resume.npz" --until 28672
gpu "$pc/phase_reverb_noise.py" "$run/noisy" "$rooms" "$run/transfer/weights-12288.npz" --until 4096
cpu "$pc/phase_noisy_pair.py" "$run/noisy-pair.json" --checkpoints "$run/transfer/weights-12288.npz" "$run/noisy/weights-4096.npz"
cpu "$pc/phase_ladder_verify.py" "$d/ladder" "$d/measured" "$d/new-ladder" --output "$run/independent.json"
cmp "$d/independent-ladder.json" "$run/independent.json"
```

원래 첫 256회와 cache 3경로의 독립 재실행은 아래 명령을 사용한다. 예전 코드로 최초 학습할 때와 현재 코드의 데이터·optimizer 설정을 영수증에서 대조한다. cache 실험 3건의 update는 학습 진척에서 제외한다.

```bash
mkdir "$run/pilot"
for name in config.json resume.npz; do
    git show "77b6e5d84b:own/baseline/$d/scratch/$name" > "$run/pilot/$name"
done
gpu "$pc/phase_compare_cache_routes.py" "$run/pilot" "$cache" "$run/routes.json"
sha256sum --quiet -c audit/completion-20261212/SHA256SUMS
sha256sum --quiet -c "$d/SHA256SUMS"
```

새 연구용 noisy stage는 공개 6M의 clean 입력을 교사로 사용한다. 양성창의 방향 후보에만 보조 loss를 적용하며, 하나의 물리 장면에 같은 레벨 변화를 적용한다. 조절 폭은 독립 dEchorate 대조에서 얻었다. 공식 Small에는 이 objective를 적용하지 않는다.

```bash
gpu "$pc/phase_reverb_noise.py" "$run/distilled-noisy" "$rooms" "$run/distilled/weights-28672.npz" --speech-teacher --until 8192
gpu "$pc/phase_shuffle_train.py" "$run/scratch" --until 2560 --cache "$cache" --mode hybrid
cpu "$pc/phase_draw_activity.py" "$d/noisy" "$run/dry-activity.json"
cpu "$pc/phase_verify_author_inputs.py" "$run/author-input-test.json"
cpu "$pc/phase_level_control.py" "$d" /dev/shm/phase-dechorate "$run/gain-control"
cpu "$pc/phase_closure_receipt.py" "$d" "$run/exposure.json"
cpu "$pc/phase_verify_closure.py" "$d" "$run/verification.json"
cpu "$pc/phase_training_cost.py" "$d" "$run/training-cost.json"
```

`phase_shuffle_train.py`에서 2,048회부터 시작하는 넓은 재혼합은 이미 방문한 block의 고정된 해시 순위를 사용한다. 재개 시 이전 입력을 재생성할 수 있다. 휘발성 캐시를 사용하는 이번 실행에서 재개 작업의 78–94번 block도 미리 만들었다. 사전 생성하지 않은 block은 hybrid 실행 중 생성한다. 누적 노출량·고유 발화·RIR은 실제 draws에서 산출한다. [학습 데이터 정의](../../local/by_model/phasecoder/phase_shuffle_train.py)

배치 512의 from-scratch noisy stage는 670,000회 clean 가중치와 노출 영수증이 실제로 존재한 뒤 기존 bounded noisy trainer로 연결된다. 외부 `flock`을 중첩하지 않도록 아래 진입점이 GPU lease와 preflight를 관리한다. 45분 구간 단위로 동일 명령을 재실행해 AdamW를 복원한다. 이 전체 stage는 현재 미실행이다.

```bash
env JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=.15 \
    XLA_FLAGS='--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true' \
    "$py" -IB "$pc/phase_shuffle_stage2.py" "$run/scratch" "$run/b512-stage2" --until 30000 --minutes 45
```

최초 B512 update에서 실제 선택한 32개 slot·발화·crop·RIR·dropout을 복원하고 독립 SciPy 합성곱으로 250 ms 다채널 파형을 저장했다. 참조 좌표와 세 head label을 같은 NPZ에 보존했다. 원발화는 LibriSpeech train-clean-100이며 manifest에 원본 발화 ID와 시작 sample이 있다. [검증용 실물 표본](training-fixture/manifest.json) · [LibriSpeech](https://www.openslr.org/12)

```bash
cpu "$pc/phase_draw_fixture.py" "$d/scratch" "$cache" "$run/training-fixture"
cmp "$d/training-fixture/batch.npz" "$run/training-fixture/batch.npz"
cmp "$d/training-fixture/manifest.json" "$run/training-fixture/manifest.json"
```

연구용 noisy 8,192회 시점에 32창의 speech dropout을 4개 paired view에 공유했기 때문에 8,192 update 중 5,447회가 음성 부재 표본을 하나도 받지 못했다. 동일한 5% 주변 비율을 유지하면서 다음 5개 update에 부재 표본을 2·2·2·1·1개씩 분산하는 후속 실험을 같은 AdamW에서 재개했다. 새 방을 다음 명령으로 준비한다.

```bash
cpu "$pc/phase_multibearing_rooms.py" "$rooms" --first 768 --count 192
gpu "$pc/phase_reverb_noise.py" "$run/distilled-noisy" "$rooms" "$run/distilled/weights-28672.npz" --speech-teacher --until 12288
cpu "$pc/phase_noisy_pair.py" "$run/spread-evaluation.json" --checkpoints "$run/distilled/weights-28672.npz" "$run/distilled-noisy/weights-12288.npz"
```

Nemotron from-scratch 원훈련용 원음·train/dev manifest·저자 전체 학습 상태는 확보하지 못했다. 고정 NeMo revision에는 streaming 8-speaker 훈련 진입점과 자동 재개가 있다. 아래 `--cfg job`을 실행해 config 구성을 검증했다. 실제 train/dev manifest와 학습 자원이 준비되면 같은 고정 경로에서 사용할 수 있다. 이 진입점의 존재만으로 공식 checkpoint의 학습을 재현했다고 판정할 수 없다.

```bash
diar="$src/examples/speaker_tasks/diarization"
nemo_train () {
    env PYTHONPATH="$src:$PWD/.artifacts/tools/nemo-ivan-logger" "$npy" -B \
        "$diar/neural_diarizer/streaming_sortformer_diar_train.py" \
        --config-path="$diar/conf/neural_diarizer" --config-name=sortformer_streaming_8spk "$@"
}
nemo_train --cfg job
# 원훈련 자료와 실제 장비 할당이 있는 환경에서 사용
nemo_train "model.train_ds.manifest_filepath=$NEMO_TRAIN" "model.validation_ds.manifest_filepath=$NEMO_DEV" \
    "exp_manager.exp_dir=$NEMO_RUNS" exp_manager.name=nemotron8
# 명시적 Lightning checkpoint에서 이어가는 경우
nemo_train "model.train_ds.manifest_filepath=$NEMO_TRAIN" "model.validation_ds.manifest_filepath=$NEMO_DEV" \
    "exp_manager.exp_dir=$NEMO_RUNS" exp_manager.name=nemotron8 "exp_manager.resume_from_checkpoint=$NEMO_LIGHTNING_CKPT"
```

PhaseCoder 공개 6M은 추론 경로와 checkpoint를 사용했다. 저자 원훈련 데이터·6M optimizer 이력은 현재 패키지에 없다. 실제 from-scratch update는 위 Small 경로로만 집계한다.

최종 두 신규 endpoint는 Dev archive를 한 번 읽어 두 가중치를 같은 waveform에 평가한다. RSL Test 80개, Dev 25,919개, LOCATA의 결과를 각 체크포인트 경로로 분리한다. 저장 클래스와 native no-source를 독립 프로세스로 재채점한다.

```bash
gpu "$pc/phase_small_endpoint.py" "$d/scratch/weights-2560.npz" locata test dev --output "$run/scratch-real" \
    --also-native "$d/distilled-noisy/weights-12288.npz" "$run/teacher-noisy-real" \
    --archive "$archive" --dev-probes audit/phase-learning-20261211/rsl-cache-verification.json
cpu "$pc/phase_pipeline_compare.py" endpoint --folder "$run/scratch-real" --checkpoint "$d/scratch/weights-2560.npz"
cpu "$pc/phase_pipeline_compare.py" endpoint --folder "$run/teacher-noisy-real" --checkpoint "$d/distilled-noisy/weights-12288.npz"
```

별도 GPU 프로세스에서 학습 때 사용한 batch와 정밀도로 개발 방과 미사용 배열의 native 출력을 복원한다. 각 입력 가중치의 SHA-256, 패널별 적중 수와 원시 방향 logits를 보존한다.

```bash
gpu "$pc/phase_verify_endpoints.py" "$run/verified-scratch" --training-precision --batch-size 32 \
    --weights scratch2048 "$d/scratch/weights-2048.npz" --weights scratch2560 "$d/scratch/weights-2560.npz"
gpu "$pc/phase_verify_endpoints.py" "$run/verified-transfer" --training-precision --batch-size 16 \
    --weights transfer5120 "$d/transfer/weights-5120.npz" --weights transfer12288 "$d/transfer/weights-12288.npz" \
    --weights distilled28672 "$d/distilled/weights-28672.npz" --weights noisy4096 "$d/noisy/weights-4096.npz" \
    --weights teacher8192 "$d/distilled-noisy/weights-8192.npz" --weights teacher12288 "$d/distilled-noisy/weights-12288.npz"
cmp "$d/verified-scratch-gpu/scores.json" "$run/verified-scratch/scores.json"
cmp "$d/verified-transfer-gpu/scores.json" "$run/verified-transfer/scores.json"
```
