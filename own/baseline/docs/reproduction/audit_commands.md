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
| Dixtral QA | `stage dixtral-score`는 ASR 전용 AMI 16개와 QA 758개 요약을 재채점한다. 새 ASR 추론은 아래에 있다. 원 7,861개 문항의 Gemini 판정은 별도다. |
| SpatialNet | `stage spatialnet-score`는 54개 세션, 4,479개 발화의 원 BLSTM/Kaldi 인식 결과를 다시 집계한다. `bash scripts/replay_audit_16.sh spatialnet-train "$OUT" "$WORK/spatialnet_train"`는 확인된 10,010번째 업데이트의 optimizer를 복원해 10,110번째까지 진행한다. |
| PhaseCoder | `stage phase`. 체크포인트가 복원된 JAX로 동결된 LOCATA eval/task3의 5개 benchmark2 녹음을 다시 처리한다. 원 논문의 NAO task1/2와 다른 입력이다. |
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
