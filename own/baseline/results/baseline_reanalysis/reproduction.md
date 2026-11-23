# 재현 절차와 원자료 사전

작업 디렉터리는 `own/baseline`이다. 회의 원본·가중치·종전 점수는 읽기 전용 입력이다. 새 결과는 `results/baseline_reanalysis`에 모았다. 기존 결과를 보존하고 별도 작업 복사본에서 실행한다. 스크립트가 요구하는 `.venv`, `.venv-gpu`, `.venv-phasecoder`, Kaldi·원래 ASR·vendor·체크포인트·데이터 마운트가 필요하다. 로컬 환경, 라이브러리 버전과 Git 원본은 [환경 목록](../metrics/independent_audit/receipt.json)과 [동결 소스](sources.json)에 있다. 데이터 전송, 대규모 재학습, 서비스 등록은 실행 절차에 없다.

## 1. 정리와 검증

`git diff --name-status 41b77abb9 9d803d44c -- .`로 113개 추가 파일을 확인한다. 설정 1, 패키지 21, shell 1, 결과 90이다. `git show 9d803d44c:own/baseline/experiments/scope/README.md`로 과거 방법을 열 수 있다. 현재 결과 90개의 Git blob이 모두 보존 커밋과 같다. 서비스 `multispeaker-baselines.service`의 실행 대상은 공통 serial_experiments다. SCOPE 전용 유닛이나 크론은 확인되지 않았다. [파일별 목록](cleanup.json)

~~~bash
export INDEPENDENT_AUDIT_DIR=results/baseline_reanalysis/validation
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
gpu() {
  .venv-gpu/bin/python -u -c 'import runpy,sys; sys.path.append(".venv/lib/python3.11/site-packages"); runpy.run_module(sys.argv.pop(1),run_name="__main__")' "$@"
}
mkdir -p "$INDEPENDENT_AUDIT_DIR"
.venv/bin/python -m pytest -q tests
bash scripts/independent_audit.sh tests
bash scripts/independent_audit.sh equations
gpu experiments.reanalysis.prepare_patse
bash scripts/independent_audit.sh patse
bash scripts/independent_audit.sh mca
bash scripts/independent_audit.sh phase
bash scripts/independent_audit.sh spatial --stop-batch 1
gpu experiments.independent_beyond_audit
gpu experiments.independent_beyond_batch_fix
gpu experiments.reanalysis.regression
gpu experiments.reanalysis.gradients tiger
gpu experiments.reanalysis.gradients mca
JAX_PLATFORMS=cpu .venv-phasecoder/bin/python -m experiments.reanalysis.gradients phase
bash scripts/independent_audit.sh rescore
~~~

PATSE의 원래 방 테스트는 `/dev/shm/four_model_patse`에 등록된 native render NPZ가 있을 때 실행한다. 누락된 캐시는 인터넷 접근 없이 로컬 원본 FLAC 106개·배경 소음 12개와 [고정 방 명세](../metrics/four_model_validation/patse/plan.json)로부터 재생성할 수 있다. 이번 실행에서는 12개 방·6개 단일 화자 대조군의 모든 혼합·참조·활동 배열을 로컬 원본으로 재생성하고 캐시의 모든 샘플과 일치함을 검증했다. [render 로그](validation/patse_offline_render.log) `patse_after_fix.log`는 누락 방을 검출하도록 고친 후의 재실행이다.

ArrayDPS는 3개 입력을 다시 렌더하고 0번 장면에서 release adapter와 공식 CLI를 각각 400단계 실행했다. 1·2번의 scored output은 이전 release prior가 낸 PCM을 사용했다. 현재 native CLI 비교 도구는 과거 버전도 나란히 검사하므로 보존 어댑터 디렉터리의 읽기 전용 링크가 필요하다. 새 출력 위치에서 아래를 실행한다. 기존 로그와 출력은 [scene0](validation/arraydps/scene0)에 있다. WAV 컨테이너의 PEAK 작성 시각은 달라질 수 있다. 원본과 재생성한 입력은 PCM 및 reference ndarray의 모든 샘플을 비교했다.

~~~bash
.venv/bin/python -m experiments.independent_array_audit render
gpu experiments.independent_array_audit corrected 0
ln -srf results/metrics/independent_audit/arraydps/scene0/adapter "$INDEPENDENT_AUDIT_DIR/arraydps/scene0/adapter"
gpu experiments.independent_array_release_cli
~~~

`validation/real_rescores.json` 안의 `array`는 종전 도구가 함께 계산한 구버전 graph 진단이다. 이번 ArrayDPS 수치의 출처는 `array_sdr.csv`, `acoustics/paired.csv` 및 `results/metrics/independent_audit/arraydps/meetings/case_*/score.json`의 release graph다. 각 case의 receipt와 prior parameter graph를 코드에서 검사한다.

## 2. 데이터와 전이 평가

~~~bash
.venv/bin/python -m experiments.reanalysis.census
gpu experiments.reanalysis.matched spatial
gpu experiments.reanalysis.matched mca
gpu experiments.reanalysis.mca_libricss
gpu experiments.reanalysis.mca_identity
gpu experiments.reanalysis.acoustics
gpu experiments.reanalysis.bearing
.venv/bin/python -m experiments.reanalysis.rttm_turns
.venv/bin/python -m experiments.reanalysis.latency
~~~

데이터 루트는 `../data/libricss`, `../data/mcorec`, `../data/notsofar`, `../../wolf-dataset`이다. 어댑터는 원래 manifest가 가진 절대 경로와 raw 시간축을 이용한다. 채널별 gain 보정·지연 보정·불완전 채널 padding을 하지 않는다. 배열별 순서·헤더·동기성 근거와 주석 이슈는 [세션 manifest](../manifests_20261122/sessions.jsonl)와 [문제 목록](../manifests_20261122/issues.jsonl)에 있다. 중복 대용량 중간 파형은 /dev/shm의 case별 임시 폴더에서 처리했다.

## 3. A–E 분석과 Figure

~~~bash
.venv/bin/python -c 'from pathlib import Path; from experiments import notsofar_recovery_reaudit as a; a.ROOT=Path("results/baseline_reanalysis/historical_arrays"); a.main()'
.venv/bin/python -m experiments.reanalysis.observations
.venv/bin/python -m experiments.reanalysis.spatial_stability
.venv/bin/python -m experiments.reanalysis.recovery
.venv/bin/python -m experiments.reanalysis.contrasts
.venv/bin/python -m experiments.reanalysis.attribution
.venv/bin/python -m experiments.reanalysis.paired_activity
.venv/bin/python -m experiments.reanalysis.damage
.venv/bin/python -m experiments.reanalysis.all_action_budget
.venv/bin/python -m experiments.reanalysis.extra_tables
.venv/bin/python -m experiments.reanalysis.fidelity
.venv/bin/python -m experiments.reanalysis.figures
~~~

실제 전사·배열·순서를 시드와 함께 고정했다. `matched`의 raw control은 ch0, channel1은 같은 물리 배열의 ch1, SpatialNet은 일곱 채널 및 2출력, ArrayDPS는 [0,1,2]와 알려진 K=2, MCA는 일곱 채널 및 추정 enrollment다. 각 등록 구간의 결정 규칙과 식별자는 [원래 계획](../metrics/independent_audit/arraydps/meetings/protocol.json)에 있다. 새 합성 각도 시험에서는 6개 방의 SIR 0 dB, SNR 15 dB, 4채널 반지름 0.025 m, 시드 231116, 원래 기준 음원과 잡음 seed를 고정하고 방해 화자를 회전시켰다. 해당 SNR·RT60은 합성 조건에서만 알려져 있다.

## 4. 공통 기록 읽기

| 파일 | 1행의 단위와 연결 |
|---|---|
| [utterances.csv.gz](utterances.csv.gz) | dataset/session/recording/utterance_id. 참조·예측 화자, 초 단위 시간·활동량, 동시성·겹침, ID별 recall/오류, weight와 원 예측 경로. 평가 가능한 90,922개 turn |
| [speakers.csv](speakers.csv), [recordings.csv](recordings.csv), [concurrency.csv.gz](concurrency.csv.gz) | 세션 내 화자별 UEM 시간·recall/never, 녹음별 DER 분자·분모·first-stop, 시간 구간별 고유 활성 화자 수. recording DER을 turn별로 합산하지 않는다 |
| [libricss_asr.csv.gz](libricss_asr.csv.gz) | 4,479개 발화 × raw/energy/stream oracle. 참조, 가설, I/D/S, 선택 슬롯, 모델과 예측 파일. 동일 turn ID로 diarization에 연결 |
| [feature_turns.csv.gz](feature_turns.csv.gz), [spatial_stability_pairs.csv.gz](spatial_stability_pairs.csv.gz) | 5특징 × 12,778 등록된 ID query와 별도의 1초 창 × 21 마이크 쌍. 좌표의 권위, oracle enrollment, 실제 sample offset, per-pair 시간 안정성 |
| [matched_turns.csv.gz](matched_turns.csv.gz), [success_matrix.csv](success_matrix.csv) | case/utterance_id/action. 원래 화자, 전체 turn과 채점 crop 경계, 원시 가설 경로·weight; 세션 transcribed ID와 crop-optimal slot은 구분. 부분 발화는 partial_clip. 내용이 바뀌고 처음과 끝이 모두 부정확한 경우 false_recovery로 표시 |
| [mca_fixed_identity.csv](mca_fixed_identity.csv), [mca_rttm_turns.csv.gz](mca_rttm_turns.csv.gz) | 전체회의 reference/estimated activity로 1회 매핑한 ID와 구간 cp 배정 비교. 별도 4회의의 organizer tcpWER alignment를 원래 turn에 연결. 남는 슬롯의 삽입은 별도 CSV |
| [word_diagnostics.csv](word_diagnostics.csv), [matched_cost.csv](matched_cost.csv) | crop/action별 모든 출력의 I/D/S, 남는 슬롯, 반복 trigram 후보, 소요시간·RTF·peak. 동일한 단어가 실제로 반복된 경우도 있으므로 trigram 자체를 가짜 발화로 세지 않는다 |
| [all_action_policies.csv.gz](all_action_policies.csv.gz), [compute_policies.csv.gz](compute_policies.csv.gz), [channel_budget_replay.csv](channel_budget_replay.csv) | 전체 행동/두 행동의 lexical replay와 별도 통계적 공간처리 activity replay. 선택 목록·지출·추가 지출당 순이득. 복구율 분모와 정책의 처리 단위가 다름 |
| [acoustics/paired.csv](acoustics/paired.csv), [bearing_sweep.csv](bearing_sweep.csv), [array_sdr.csv](array_sdr.csv) | scene/target/action별 source image·SI-SDR·정답 순열, 공간 intervention 및 각도별 방향 반응. 데이터셋과 단위가 다른 발화들과 강제 결합하지 않는다 |
| [historical_arrays](historical_arrays) | 과거 NOTSOFAR 2개 물리 기기 전신의 증거. turns, fixed-ID 매핑, gain/damage 원인·시간, oracle. SCOPE 결과는 별도 보존 경로에 있음 |

DER은 화자시간 기준 (miss+FA+confusion)/reference, no collar이고 overlap을 포함한다. 정답과 activity를 UEM 안에서 전 세션의 최대 중첩시간 일대일 대응으로 매핑한다. 논문식 참조 발화 miss는 할당 화자 coverage <5%, 회복된 활동의 역사적 기준은 ≥50%이다. 발화를 모두 놓친 세션 화자는 해당 ID의 검출 시간이 0인 화자다. 같은 구간에서 다른 실제 화자가 말한 경우도 잘못된 슬롯과 시간적으로 겹칠 수 있다.

lexical recovery는 처음에 편집이 있고 행동 후 편집 0, damage는 반대다. cpWER 최적 순열은 평가 oracle이다. 구간 셋의 precision은 신규 정답/(신규 정답+바뀌었으나 여전히 틀린 가설)이라는 명시적 대리지표다. 시스템에 독립적인 복구 선언·물리적 artifact 정답이 없어 보편적인 false-positive rate를 산출할 수 없다. 단어 삽입·삭제·치환 및 잘못 추가된 activity에는 각각 직접 측정값이 있다.

95% 구간은 2,000회 cluster bootstrap, 시드 20261123. LibriCSS는 9개 parent, NOTSOFAR는 회의, 합성 각도는 같은 방의 차이를 재표집한다. 비율은 각 draw에서 분자·분모를 다시 합산한다. 조건부 손상률의 작은 분모, 합성 3장면, 원래 4회의 등에서는 모집단 효과를 확정할 수 없다. 50개 random seed 범위는 정책의 변동이다. 빈 측정값은 N/A이며 0으로 채우지 않는다.

측정 호스트는 RTX 5080 한 대다. 전체회의 MCA activity 표의 runtime은 분리까지 포함한 native run의 공유 비용이다. ASR 단어와 활동의 스코어링 분모가 같지 않다. 공통 구간 WER는 CPU int8 ASR을 사용했다. 비용에는 해당 구간에서 측정한 I/O·추출·분리·ASR/채점 시간, 원래 ArrayDPS의 sampling/postfilter와 ASR, 선택 특징 및 selector를 가능한 범위에서 포함했다. MCA는 전체회의 front end를 필요로 하므로 네 행동 분석에서는 1 crop/recording에 전 회의 비용을 청구했다. 미리 계산된 SC가 있으면 그 비용을 더했다. 동시 실행과 파일 캐시 영향이 있고 코퍼스 전체의 cold latency·완전한 FLOPs·전 시스템 GPU peak는 미측정이다. 등록 18번 4초 구간에서는 독립 프로세스 시작부터 전사 작성 및 종료까지 다섯 행동을 별도로 실측했다. [실측 조건·실제 전사](latency) 분리기 peak와 원래 연산자 단위 프로파일을 별도로 제공한다. 서로 다른 연산자의 프로파일을 전 코퍼스의 실제 FLOPs로 외삽하지 않았다. [추가 비용](mca_charged_cost.csv) · [원시 연산자 측정](../metrics/native_compute)

두 보고서 PDF는 시스템 Python에서 `/usr/bin/python3 -m experiments.reanalysis.report_pdf`로 생성한다. Figure는 모두 [재생성 코드](../../experiments/reanalysis/figures.py)와 같은 이름의 CSV·영문 caption·PDF·SVG·360 DPI PNG를 제공한다. 12번의 파형·스펙트로그램은 CSV에 기록한 원본 파일/해시·표시 구간에서 재계산한다. 그래프 표현에는 요청된 MobiSys/MobiCom 참고 모음의 축·범례·패널 배치를 참고했다.

보존된 산출물은 `.venv/bin/python -m experiments.reanalysis.verify`로 행 개수, 모든 crop 편집 합계, 예산, 원자료 링크와 SHA-256을 검증한다. [해시 목록](receipt.json)
