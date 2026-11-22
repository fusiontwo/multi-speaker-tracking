# patse

**네 로컬 코퍼스 평가**. 구조·감독 경로 검증 · 최종 가중치와 타깃 DOA 부족. 네 코퍼스에서 신뢰할 수 있는 화자별 DOA 조건을 구성할 수 없어 PATSE 실패율을 산출할 수 없다. [전체 평가와 데이터별 적용 조건](../../results/observations/reproduction_status_ko.md)


Run the baseline-specific regression suite with `bash baselines/patse/test.sh` from the workspace root. [Latest measured scope and outstanding experiments](../../results/observations/reproduction_status_ko.md)

[2026-11-22 공개 자료, 실제 감독 학습, 동일 음원의 복구·화자 ID 검증 및 실행 명령](../../docs/measured_recovery_followup.md)

The paper-based PATSE connects the original TIGER backbone, MCFF, spatial attention, FiLM and a target decoder. A locally supervised 28-update checkpoint ran on 260 physical LibriReplay recordings and 616 target streams. A separate 50 h training and 6 h validation reconstruction reached a durable checkpoint after 70 rooms. [Paired steering and ASR results](../../results/metrics/replay_steering_choice/all/summary.json) · [Room training state](../../results/logs/serial_experiments/state.json)

Full architecture, equation–code map and differences: [specification](../../docs/specs/patse.md).

Unpublished spatial/MCFF/decoder choices are explicit in `model.ReconstructionConfig`. Outstanding work includes full supervised training, the authors’ original simulations and weights, and verified target conditioning for the four requested datasets.

The supervised PT+FT driver and trained-checkpoint inference are now implemented. The local room simulation supplies aligned speech supervision. Its reconstruction choices are explicit in the simulation config. The new analytic software fixture tests Eq12–14 through the complete network; it is not speech or an empirical result.

Run commands from the workspace root. Original data are never modified.

## Component verification

```bash
.venv/bin/python -m pytest -q tests/test_losses.py -k patse
```

## Executed entry point

```bash
.venv-gpu/bin/python -m baselines.patse.run
.venv-gpu/bin/python -m baselines.patse.validate_network
.venv-gpu/bin/python -m baselines.patse.validate_recomputation
```

## Evidence and environment

- `results/logs/patse_tiger_backbone_smoke.json`
- `results/logs/patse_connected_network_validation.json`
- `results/logs/patse_checkpointing_parity.json`

- `results/logs/unit_tests.log`


CPU analysis: `.venv`; PyTorch/CuPy CUDA: `.venv-gpu`; JAX: `.venv-phasecoder`; native Kaldi: `.kaldi`. Dependency snapshots and source/checkpoint hashes are in `results/logs`; the Kaldi Conda environment also has an explicit platform lock. Python inventories are not clean-machine installation locks. Original full training and original-task held-out benchmarks remain incomplete; the PhaseCoder cross-task diagnostic separately covers all eligible dev/test meetings.

Complete-recording component validation:

```bash
.venv-gpu/bin/python -m baselines.patse.validate_session
```

The actual full5.449s LOCATA fixture preserves87190resampled samples through two4s/2s-overlap chunks, with supplied fixed target DOA and no permutation alignment. Midpoint seam selection and zero tail padding are explicit reconstruction choices. New modules remain untrained; this is not separation quality evaluation.

## Supervised training and saved-model inference

```bash
.venv/bin/python -m pytest -q tests/test_patse_supervision.py
.venv-gpu/bin/python -m baselines.patse.validate_supervised --output results/metrics/patse_new_software_contract
```

The executed contract is in `results/metrics/patse_supervised_contract_v3/`. Four-channel analytic plane waves have known synthetic geometry, reference and silent samples; none is assigned to a real recording. The full27,660,971-parameter model runs Eq12–14, Adam5e-4 and exact saved-state next-update comparison. The observed comparison is bitwise equal, but original adaptive-pooling/attention CUDA backward can be nondeterministic: warnings and declared tolerances are preserved. Ordinary inference refuses this software checkpoint.

For actual training, provide the manifest described in [supervision schema](supervision_schema.md). Original-data adapters do not fabricate missing supervision. The following is an explicit **local reconstruction recipe**, not published author batch/optimizer/epoch settings:

```bash
.venv-gpu/bin/python -m baselines.patse.training --manifest /path/to/verified_manifest.json --output /path/to/new_run --epochs 100 --batch-size 1 --samples 64000 --epsilon 1e-8 --optimizer Adam --clip-norm 5 --batch-reduction mean_per_example --seed 2026
```

All options above except LR5e-4/alpha0.005 are unpublished choices. The driver uses original pretrained TIGER initialization, full connected blocks, fixed LR, per-example Eq12–14 mean, disjoint Train/Dev groups, dev-loss selection, strict checkpoints and model/optimizer/CPU/CUDA/NumPy/Python RNG resume. Repeat the unchanged command with `--resume` for epoch-boundary continuation. The published local training manifest and examples are under `data_external/patse_simulation/first_1_each_split/`.

```bash
.venv-gpu/bin/python -m baselines.patse.supervised_inference --checkpoint /path/to/run/best.pt --input /path/to/4ch_16k.wav --conditioning /path/to/verified_geometry_and_directions.json --output /path/to/new_output
```

Conditioning JSON requires `ordered_microphones_m` (4×3 metres), positive `sound_speed_m_s`, `targets` (`id` and `unit_direction` in the same Cartesian frame), `geometry_provenance`, `target_direction_provenance`, and `conditioning_kind` (`oracle` or `estimated`). No automatic direction or channel-order inference occurs. Outputs keep supplied target identities. This command produces audio only; full original Silero-VAD/Whisper evaluation remains pending.

Original TIGER `UConvBlock.forward` computes its last `loc_glo_fus` output but never consumes it. The exact18 disconnected parameter tensors are retained, reported and independently verified against unchanged upstream execution. All other gradients must exist and be finite. No disconnected weights are removed to make a smaller model.

The empirical steering transfer covers 65 speaker-disjoint LibriReplay dialogues, all 260 four-channel recordings and 616 target streams. Recovered words, cross-stream phrase attribution and duration budgets have separate records. The physical Eq. 7 path uses a board pose calibrated on separate dialogues. Both paths use the 28-update checkpoint. [Source scores](../../results/metrics/patse_replay_transfer/summary.json) · [Physical conditioning](../../results/metrics/patse_replay_geometric/first_dialogue/lexical_summary.json) · [Word-error budgets](../../results/metrics/replay_processing_budget/summary.json)
