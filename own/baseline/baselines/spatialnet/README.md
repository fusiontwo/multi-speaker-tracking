# SpatialNet

Official Small architecture with a local 10k-update checkpoint. LibriCSS energy-only selection uses utterance boundaries. [Paper](https://doi.org/10.1109/TASLP.2024.3357036)

[nbss at cc42fc8ad](https://github.com/Audio-WestlakeU/NBSS/tree/cc42fc8ad2e6642c09b8f4169a85b4766dc22b7e)

Registered checkpoint `results/metrics/spatialnet_full_source_recovery/epoch_001.pt`, SHA-256 `c8171efb401ba7e7f436bb48d392921a28e8bd41c6c8a3ef5fd8178838a50c8c`. PhaseCoder uses a deterministic tree hash. The audit records source, dependencies, training status and observed scores. [Checkpoint provenance](../../results/metrics/final_implementation_audit/checkpoints.json) · [Measured results and limitations](../../docs/final_audit/report.md)

Run `bash baselines/spatialnet/test.sh` from the baseline root.

## Executed entry point

```bash
.venv-gpu/bin/python -m baselines.spatialnet.run --smoke --device cuda --output results/logs/spatialnet_gpu_smoke.json
```

Trained inference requires `--checkpoint`, matching `--config`, `--input`, and `--sample-rate`. Strict loading; random weights only under `--smoke`. Default 8 kHz / 6-channel / 2-source config is not the paper LibriCSS 16 kHz / 7-channel recipe.

## Evidence and environment

- `results/logs/spatialnet_gpu_smoke.json`
- `results/metrics/spatialnet_supervised_contract_small_v3/summary.json`
- `results/metrics/spatialnet_supervised_contract_large/summary.json`

## Full supervised execution

Install only the isolated training extras, preserving the existing environment:

```bash
.venv-gpu/bin/python -m pip install --no-deps --target .runtime/spatialnet_dependencies -r baselines/spatialnet/requirements-training.txt
.venv-gpu/bin/python -m pytest -q tests/test_spatialnet_continuous.py
.venv-gpu/bin/python -m baselines.spatialnet.validate_supervised --size small --output results/metrics/spatialnet_small_new_contract
.venv-gpu/bin/python -m baselines.spatialnet.validate_supervised --size large --output results/metrics/spatialnet_large_new_contract
```

The two examples come from the original NOTSOFAR ten-second sample, including an actually empty output stream. The target is direct-plus-early speech; this is **not** the paper LibriCSS direct-path training corpus. Contract checkpoints are rejected by ordinary inference. Both full networks execute batch2, four-second Adam updates with original SA-SDR, finite gradients, checkpoint/recomputation parity, exact next-update optimizer resumption, and four-chunk ten-second continuous inference. No quality score is inferred.

`training.py` uses the unmodified original LibriCSS simulator, sampler, SA-SDR and PIT. The legacy asset JSON requires LibriSpeech train-clean-100/360, REVERB ambient-noise files and seven-channel gpuRIR files in the author's train/validation structure. `train_streaming.py` adds the full original source inventory with on-demand original gpuRIR generation and durable mid-epoch resume. The active local-corpus configuration is `configs/spatialnet_local_original.json`; the generic null template `assets.required.json` is not its active configuration. No substitute corpus is selected automatically. A legacy precomputed-RIR command is:

```bash
.venv-gpu/bin/python -m baselines.spatialnet.training --assets /path/to/verified_assets.json --output /path/to/new_run --size small --epochs 100 --profile paper_recipe --validation-command baselines/spatialnet/session0_asr_command.json --checkpoint-layers
```

100 epochs here is an **explicit example budget**, not a reported author stopping epoch. The command JSON is an argv list with `{checkpoint}` and `{output}` placeholders. `validate_asr.py` now runs original seven-channel oracle utterances through the checkpoint and the actual author BLSTM/Kaldi AM/LM. It writes checkpoint SHA256, split/session identity, word counts and complete ASR provenance. The validator requires all544 session0 utterances and rejects diagnostic contract checkpoints. The two-utterance contract integration and raw-channel full-dev ASR executed successfully; full trained separation is still absent. Exact-ID/dev-selection corrections to two author reporting bugs are explicit. See [original ASR implementation, assets and differences](../../docs/original_asr_followup.md). `local_simulation_validation` separately selects by simulated dev SA-SDR and cannot reproduce paper WER selection. Resume the unchanged command with `--resume`.

The driver saves optimizer/scheduler/all RNG states and input/source hashes, clips norm5, decays LR0.001 by0.99 per epoch, and averages the **ten consecutive epochs ending at the best validation epoch**. It refuses to invent an averaging rule if the best epoch precedes ten epochs. Activation recomputation preserves full layers and batch2. Model configurations are in `libricss_small.json` and `libricss_large.json`; the driver generates and records those same settings internally.

```bash
.venv-gpu/bin/python -m baselines.spatialnet.continuous --checkpoint /path/to/run/averaged.pt --input /path/to/7ch_16k.wav --output /path/to/new_inference --device cuda
```

Continuous inference uses estimate-only overlap assignment and midpoint seams, with no GT speaker matching. Seam details are explicit reconstruction choices. See the specification for original/reconstruction distinctions.


CPU analysis: `.venv`; PyTorch/CuPy CUDA: `.venv-gpu`; JAX: `.venv-phasecoder`; native Kaldi: `.kaldi`. Dependency snapshots and source/checkpoint hashes are in `results/logs`; the Kaldi Conda environment also has an explicit platform lock. Python inventories are not clean-machine installation locks. Original full training and original-task held-out benchmarks remain incomplete; the PhaseCoder cross-task diagnostic separately covers all eligible dev/test meetings.

Latest qualified execution and source corrections: [original ASR / NSD-spatial follow-up](../../docs/original_asr_followup.md). Full trained reproduction remains incomplete.

### Frozen early-checkpoint measurements

The first native update can be replayed from the retained initial state. The eighth update is retained as `results/metrics/spatialnet_eight_updates_libricss/model.pt`. The ASR evaluation uses the first original utterance per held-out recording with the released oracle boundaries, seven microphones and both output streams. The separate representation evaluation uses three original simulation scenes each for probe training and validation.

```bash
.venv-gpu/bin/python -m experiments.spatialnet_first_update
.venv-gpu/bin/python -m experiments.spatialnet_native_simulation
.venv-gpu/bin/python -m experiments.spatialnet_partial_libricss
.venv/bin/python -m experiments.spatialnet_probe_figure
```

[Paired word errors and timing](../../results/metrics/spatialnet_eight_updates_libricss/summary.json) · [Source SI-SDR and representation readouts](../../results/metrics/spatialnet_original_sim_transfer/summary.json)


### Author-trained outputs and longer local training

All 110 public example WAVs have been located and hashed. Ten original LibriCSS mixtures are waveform-matched to the local seven-channel release. The study includes both trained output streams from Small and Large, speaker attribution and ten real REVERB examples with near/far microphone conditions. Local Small also has independently frozen 100- and 1,000-update states. The original task-specific weights and completed local Small/Large training remain outstanding. [Commands](../../docs/commands.md#original-trained-spatialnet-demonstration-outputs) · [LibriCSS and REVERB evidence](../../docs/specs/spatialnet.md#verification-using-the-authors-trained-outputs) · [Local training evaluation](../../results/metrics/spatialnet_thousand_updates_libricss/)

## Rebuild verification

**Partially Reproduced.** LibriCSS separation using the locally trained Small network. The checkpoint and duration of training differ from the reported system. The verified checkpoint digest is SHA-256 `c8171efb401ba7e7f436bb48d392921a28e8bd41c6c8a3ef5fd8178838a50c8c`. [Measured runs and weight verification](../../docs/rebuild/preserved_models.json) · [Scope and cost](../../docs/rebuild/report.md)

**현재 전체 학습 데이터의 가용성.** 기존 LibriSpeech 460시간 학습 뷰의 FLAC 링크 132,553개가 이전 휘발성 캐시를 가리키며 이번 전수검사에서 대상이 없었다. 체크포인트·설정·추론 및 테스트는 검증했다. 원 학습의 재실행에는 이전에 검산한 train-clean-100/360 원본 복원이 필요하다(압축 29.44 GB, 추출 약 30.51 GB). [링크와 파일 전수검사](../../docs/rebuild/storage_audit.json) · [이전 훈련 및 입력 근거](../../docs/spatialnet_full_source_training.md)
