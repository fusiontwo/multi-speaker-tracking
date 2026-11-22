# raise

**네 로컬 코퍼스 평가**. 분기 실행 검증 · 로컬 추론 정답 부재. 네 코퍼스 모두 원 태스크의 음향 추론 질문·정답이 없어 RAISE 정확도나 복구 실패에 관한 로컬 결론은 유보했다. [전체 평가와 데이터별 적용 조건](../../results/observations/reproduction_status_ko.md)


Run the baseline-specific regression suite with `bash baselines/raise/test.sh` from the workspace root. [Latest measured scope and outstanding experiments](../../results/observations/reproduction_status_ko.md)

**Status: Original Qwen2-Audio DIRECT evaluated on all1000 MMAR and1000public MMAU questions. Authorized original Stable Audio50-step auditory-imagination generation now executes. Actual four-reference IMAGINE joint reasoning and durable full-cohort runner also verified; full RAISE remains incomplete.**

Full architecture, equation–code map and differences: [specification](../../docs/specs/raise.md).

Remaining: router API setup and full semantic routing evaluation; original prompts/energy convention; full-agent MMAR/MMAU and model variants.

Run commands from the workspace root. Original data are never modified.

## Component verification

```bash
.venv/bin/python -m pytest -q tests/test_raise.py
```

`run.py --mode direct --audio-model LOCAL_QWEN_PATH --fixture results/fixtures/mmar/fixture.json --output OUTPUT.json` runs the real original-backbone DIRECT component. `--mode full` additionally requires the router key, SAM model, Stable Audio config/checkpoint and backend environments. Full mode fails preflight when dependencies are absent. Prompts are reconstructed, energy is explicitly RMS, and these differ from unconfirmed author details. See docs/commands.md for the actual local-model discovery command.

## Evidence and environment

- `results/logs/raise_direct_smoke.json`

- `results/logs/raise_backend_access.json`


CPU analysis: `.venv`; PyTorch/CuPy CUDA: `.venv-gpu`; JAX: `.venv-phasecoder`; native Kaldi: `.kaldi`. Dependency snapshots and source/checkpoint hashes are in `results/logs`; the Kaldi Conda environment also has an explicit platform lock. Python inventories are not clean-machine installation locks. Original full training and original-task held-out benchmarks remain incomplete; the PhaseCoder cross-task diagnostic separately covers all eligible dev/test meetings.

Latest complete component evidence: `results/metrics/mmar_direct_full/summary.json`. See [commands](../../docs/commands.md).

## Authorized auditory imagination

The real Stable Audio Open1.0 checkpoint was acquired at revision `f21265c1e2710b3bd2386596943f0007f55f802e`, SHA256 `7b20458a071231aaf32613b6fbc7945f28f34dbba4f295bb49bad56f5f66b57e`. The current copy is in a volatile RAM filesystem because the disk is nearly full; `results/logs/raise_stable_audio_acquisition.json` records reacquisition details. No other generator is substituted.

```bash
PYTHONPATH=.runtime/stable_audio_dependencies:vendor/stable_audio_tools \
  .venv-gpu/bin/python -m baselines.raise.validate_imagination
```

The completed standalone run uses50sampling steps,CFG7 and5s conditioning. It retains220500stereo samples at44100Hz from the original configured full output, using float WAV without clipping. Output, hash, actual stage cost and library versions are saved under `results/metrics/raise_imagination_validation/`. This is neither semantic-quality grading nor QA accuracy. The optional `validate_imagination_branch` entry point additionally executes original Qwen candidate validation and joint reference inference on a fixed question; it explicitly requests one branch and does not pretend to execute the semantic router.

For private API setup, run `.venv/bin/python -m scripts.configure_openai` in an interactive terminal. The key is hidden on input and saved outside the project with0600permissions. `scripts.with_openai_key -- COMMAND` passes it only via the child environment. Do not put keys in logs, configuration files, command arguments or the chat.

After setup, `.venv/bin/python -m scripts.with_openai_key -- .venv/bin/python -m scripts.check_raise_api` checks authentication and access to `gpt-4o-mini` without requesting a generation or printing credentials/error bodies. This does not verify billing balance or generation quota. ChatGPT subscription billing is separate from API billing.

## Original SAM extraction validation

After the pinned authorized checkpoint download completes:

```bash
PYTHONPATH=.runtime/sam_audio_dependencies:vendor/dacvae:vendor/perception_models:vendor/sam_audio \
  .venv-gpu/bin/python -m baselines.raise.validate_extraction
```

The separate dependency overlay is pinned in `requirements-raise-sam-runtime.txt`; source repository commits are in `results/logs/raise_sam_environment.json`. `sam_runtime.py` retains all original checkpoint weights and float32 arithmetic, using CPU offload for the original transformer blocks. Optional external rankers/span predictors are not initialized for the original one-candidate/no-predicted-span path. This choice is explicit because RAISE does not publish those SAM settings. A completed extraction receipt, not the presence of this command, establishes actual execution.

Actual EXTRACT execution is now complete: original Qwen description, original3.82B-parameter SAM-large with1,345original float32 checkpoint tensors, the RMS gate, and original Qwen reasoning. The original full DiT CPU-versus-offloaded small-input check passed the declared5e-4tolerance (maximum absolute difference0.000321). The16s fixture produced768000target/residual samples at48kHz. `results/metrics/raise_extraction_validation/` retains audio and all stage receipts; this is one explicit component branch without the GPT router or a dataset-accuracy claim. Post-execution answer-key analysis records an incorrect final answer despite the positive energy gate; no acoustic hallucination label is invented.

## Current full-cohort entry point

Use `scripts.run_raise_benchmark` for the current full-agent runner. It records both backend dependency overlays, resumes verified stages and distinguishes execution errors from algorithmic fallback. The earlier `run.py` entry and strict-format component results remain historical profiles. See [commands, real IMAGINE result and precise limits](../../docs/raise_full_workflow.md). Two1,000-item full-agent plans are prepared but not inferred without GPT authentication. Actual structured IMAGINE produced4references and a5-audio Qwen answer; the one exposed fixture was incorrect.

### Offline access to the original MMAR waveforms

The full, unmodified author tarball is retained locally. All 1,000 expanded waveform cache entries were compared against the archive by SHA256 and now read the corresponding member through a read-only local mount. After a reboot, restore the mount with the following command before running MMAR. The second command can independently reconstruct ordinary WAV files from the archive if FUSE is unavailable. It requires 3.73 GB for the duplicate PCM files.

```bash
.venv/bin/python -m scripts.mmar_archive_view mount
# To materialize a second, ordinary-file copy instead:
.venv/bin/python -m scripts.mmar_archive_view restore
```

The archive mount uses the isolated `.runtime/archive_access` environment with ratarmount 1.3.0 and indexed_gzip. [Source and SHA256 receipt](../../data_external/mmar/archive_view.json)
