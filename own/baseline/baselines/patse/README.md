# PATSE

Local TIGER-initialized target extractor with target DOA. The final author code and PATSE-trained weights are unavailable. [Paper](https://arxiv.org/abs/2606.29497)

[tiger at 9f18d4a10](https://github.com/JusperLee/TIGER/tree/9f18d4a10a7137e1ce8052cfb62215179f1287b6)

Registered checkpoint `results/metrics/four_model_validation/patse/rooms_77.pt`, SHA-256 `485ea58d863d99ebd5751eb623d19d633fc8c902827ed4241b9c586e2e74b937`. PhaseCoder uses a deterministic tree hash. The audit records source, dependencies, training status and observed scores. [Checkpoint provenance](../../results/metrics/final_implementation_audit/checkpoints.json) · [Measured results and limitations](../../docs/final_audit/report.md)

Run `bash baselines/patse/test.sh` from the baseline root.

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

The empirical steering transfer covers 65 speaker-disjoint LibriReplay dialogues, all 260 four-channel recordings and 616 target streams. The earlier phrase attribution and duration-budget diagnostics are retained in the LibriReplay recovery ref. The physical Eq. 7 path uses a board pose calibrated on separate dialogues. Both paths use the 28-update checkpoint. [Source scores](../../results/metrics/patse_replay_transfer/summary.json) · [Physical conditioning](../../results/metrics/patse_replay_geometric/first_dialogue/lexical_summary.json) · [Historical diagnostic recovery](../../docs/rebuild/replay.md#restore-retired-experiments)

## Rebuild verification

**Partially Reproduced.** Local supervised TIGER initialization and an oracle target bearing. The authors’ final PATSE task weights and training recipe are unavailable. The verified checkpoint digest is SHA-256 `485ea58d863d99ebd5751eb623d19d633fc8c902827ed4241b9c586e2e74b937`. [Measured runs and weight verification](../../docs/rebuild/preserved_models.json) · [Scope and cost](../../docs/rebuild/report.md)
