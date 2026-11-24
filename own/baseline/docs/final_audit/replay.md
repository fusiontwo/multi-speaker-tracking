# 재실행과 증거의 범위

이 문서는 과거 여섯 모델 감사 시점의 기록이다. 아래 과거 통합 감사 명령은 Git 커밋 `3e334d8de078c3888489ddb047be5c4dc273de46`의 소스와 당시 데이터를 사용한다. 현재 개별 모델의 독립 실행과 사용 가능한 데이터는 [재구축 실행 절차](../rebuild/replay.md)에 정리했다.

작업 디렉터리는 `own/baseline`이다. 이번 실행은 RTX 5080 16 GB, Python 3.11, PyTorch 2.7.1+cu128, 별도 JAX CPU 환경, Kaldi 실행 파일에서 진행했다. 시작 시 영구 파일시스템은 약 3.9 GB, RAM scratch는 약 18 GB가 비어 있었다. 로컬에 있던 원본 입력과 동결 가중치를 읽고, 재생성하는 WAV와 임시 모델을 분리했다. 디스크에 840k-step 학습용 신규 가중치를 쓰지 않았다. 체크포인트·원본 디렉터리가 준비된 이 호스트에서의 재현 절차다. [체크포인트·입력 설정](../../results/metrics/final_implementation_audit/checkpoints.json) · [공식 소스 버전](../../results/metrics/final_implementation_audit/sources.json)

아래 명령의 출력 경로는 비어 있는 새 디렉터리로 정한다. 첫 묶음은 논문 수식·실제 데이터·원 CLI 재실행이고, 두 번째는 이번 감사에서 추가한 대조다. SpatialNet은 40개 batch 전체를 실행해야 전체 WER가 작성된다. BLSTM/Kaldi 원음 제어군, MCA의 전체 ASR 전사, RSL의 logits 등 과거 출력을 읽어 재채점한 항목은 본문에 해당 범위를 명시했다.

```bash
export INDEPENDENT_AUDIT_DIR=results/metrics/final_audit_replay
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
out="$INDEPENDENT_AUDIT_DIR"
mkdir -p "$out"
gpu() {
  .venv-gpu/bin/python -c 'import runpy,sys; sys.path.append(".venv/lib/python3.11/site-packages"); runpy.run_module(sys.argv.pop(1),run_name="__main__")' "$@"
}
gpu baselines.patse.prepare_validation_audio --verify-existing
for stage in equations patse mca beyond phase array rescore spatial tests; do
  bash scripts/independent_audit.sh "$stage" || exit 1
done
```

```bash
gpu experiments.final_torch_verification "$out/model_gradients.json"
gpu experiments.final_mca_joint_gradient "$out/mca_joint_gradient.json"
gpu experiments.final_component_controls "$out/component_controls.json"
gpu experiments.final_beyond_profiles "$out/beyond_profiles.json"
JAX_PLATFORMS=cpu .venv-phasecoder/bin/python -m experiments.final_phase_verification "$out/phasecoder/cli_and_gradient.json"
.venv/bin/python -m experiments.final_mca_scoring "$out/mca_tcpwer.json"
gpu experiments.final_mca_asr "$out/mca_asr_replay.json"
.venv/bin/python -m experiments.final_array_meetings "$out/real_array.json"
PYTHONPATH=.runtime/arraydps_training .venv-gpu/bin/python -m experiments.final_array_prior_training "$out/array_train.json"
.venv/bin/python -m experiments.final_spatial_release_score "$out"
gpu experiments.final_audit_index "$out"
.venv-gpu/bin/python -c 'import json,sys; from pathlib import Path; sys.path.append(".venv/lib/python3.11/site-packages"); from experiments.reanalysis.gradients import mca,tiger; Path(sys.argv[1]).write_text(json.dumps(dict(mca=mca(),tiger=tiger()),indent=2))' "$out/submodule_parity.json"
```

- **합성 재생성**. PATSE의 원 dry waveform·noise digest·RIR·gain을 확인하고 mix, target, activity를 샘플 단위로 다시 렌더한다. ArrayDPS의 원 dry speech와 room/geometry seed에서 manifest·clean reference·mix를 다시 만든다. 큰 scratch 파형은 Git 패키지에서 제외하며 원시 PCM·분석 결과의 해시를 남겼다.
- **실제 식별**. `spatialnet/*.json`은 각 발화의 원음 및 두 출력의 hash, energy와 ASR 전사를 담는다. `mca/pairwise_stages.csv`에는 창별 여섯 쌍의 차이가 있다. `mca_tcpwer.json`은 원 녹음·slot·RTTM에서 양쪽 crop을 실제 재구성한 뒤 채점한 결과다.
- **비교 기준**. 동일 코드 호출 결과만으로 독립 수식 증명을 하지 않았다. PATSE MCFF·TPD·active/silent 도함수, Beyond DER의 permutation 열거·loss·first-stop·BN, ArrayDPS EDM·source별 SDR, SpatialNet 독립 두 순열 loss, MCA KD와 재생 PCM, PhaseCoder 원 loader/output을 각각 분리해 기록했다. 같은 구현의 반복성으로만 볼 수 있는 확인에는 해당 범위를 붙였다.
- **보존**. 수정 전 코드와 당시 평가 결과는 `f1759f6ae`에 있다. 실제 모델 파일은 로컬 자산으로 유지되며 3.24 GB ArrayDPS 파일 등을 Git에 복제하지 않았다. [SHA-256 및 phase tree의 개별 파일](../../results/metrics/final_implementation_audit/checkpoints.json)

실행 당시의 [환경 버전](../../results/metrics/final_implementation_audit/environment.json)과 [산출물 SHA-256 목록](../../results/metrics/final_implementation_audit/SHA256SUMS)은 함께 보관했다. 저장소의 baseline 디렉터리에서 다음과 같이 파일을 검산할 수 있다.

```bash
sha256sum --quiet -c results/metrics/final_implementation_audit/SHA256SUMS
```
