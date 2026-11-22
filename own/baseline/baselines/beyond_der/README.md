# beyond_der

**네 로컬 코퍼스 평가**. 로컬 학습 모델 평가 완료. TA·EDA 및 hybrid의 화자 누락과 혼동을 세 데이터셋에서 대조했다. 개발 집합은 가중치 선택에 사용했다. [전체 평가와 데이터별 적용 조건](../../results/observations/reproduction_status_ko.md)


Run the baseline-specific regression suite with `bash baselines/beyond_der/test.sh` from the workspace root. [Latest measured scope and outstanding experiments](../../results/observations/reproduction_status_ko.md)

[2026-11-22 공개 자료, 실제 감독 학습, 동일 음원의 복구·화자 ID 검증 및 실행 명령](../../docs/measured_recovery_followup.md)

**Status: Full paper-based EEND-TA/EDA architecture, losses and trainer; full-size local EEND-TA training and held-out evaluation executed. Original pretrained reproduction remains incomplete.**

Full architecture, equation–code map and differences: [specification](../../docs/specs/beyond_der.md).

Remaining: Original pretraining/fine-tuning corpora and jobs or exact trained weights; unconfirmed frontend/padding/PIT/clipping choices; original trained EDA/objective ablation tables. Local EEND-TA results do not replace these requirements.

Run commands from the workspace root. Original data are never modified.

## Component verification

```bash
.venv/bin/python -m pytest -q tests/test_beyond_der_model.py tests/test_losses.py
```

## Executed entry point

```bash
.venv-gpu/bin/python -m baselines.beyond_der.run smoke --device cuda --output results/logs/beyond_der_architecture_smoke.json
```

`run.py infer` requires a trained reconstruction checkpoint. `train.py` provides explicit `paper_finetune` and `local_supplemental` profiles and split guards. `train_config.json` serializes full architecture/frontend/training choices. The paper profile requires original pretraining provenance. `run.py average` requires ten validation-ranked checkpoints. `run.py real-smoke --device cuda --output OUTPUT.json` repeats the recorded real-audio optimizer check with exact input/config provenance. Original pretrained training has not run; completed local runs are recorded separately below.

The full 13,147,905-parameter TA model completed three 150-epoch stages: decoupled baseline, speaker-weighted hybrid alpha=1, and alpha=2 initialized from the averaged alpha=1 model. All use 128 training recordings and 61 separate development recordings. Alpha=2 therefore has more total training compute. Each model uses the frozen average of its ten best estimated-count Dev-DER checkpoints and was evaluated on all 129 NOTSOFAR test meetings and 54 LibriCSS test recordings. All 549 recording scores agree with original NIST DER and dscore JER. Results, per-utterance activity coverage/damage, failure strata, cluster intervals, existence-query calibration and figures are under `results/metrics/beyond_der_local/analysis_triple/`, `calibration_triple/` and `results/figures/beyond_der_local_triple_*`; the earlier pair comparison is retained. Actual completion and the separately recorded alpha=2 interruption/resumption are in `results/logs/beyond_der_local_workflow.json` and stage receipts.

These local runs lack the paper's 80,000-hour pretraining. Original architecture size does not establish original-paper accuracy. The completed Dev-only checkpoint-averaging diagnostic preserves both the original best-checkpoint metrics and the worse averaged-checkpoint metrics; Test policy and predictions remain unchanged. One seed, explicit frontend choices and per-recording BatchNorm limit generalization of the observed objective differences.

## Evidence and environment

- `results/logs/beyond_der_architecture_smoke.json`

- `results/logs/beyond_der_real_audio_smoke_v2.json`


CPU analysis: `.venv`; PyTorch/CuPy CUDA: `.venv-gpu`; JAX: `.venv-phasecoder`; native Kaldi: `.kaldi`. Dependency snapshots and source/checkpoint hashes are in `results/logs`; the Kaldi Conda environment also has an explicit platform lock. Python inventories are not clean-machine installation locks. Original full training and original-task held-out benchmarks remain incomplete; the PhaseCoder cross-task diagnostic separately covers all eligible dev/test meetings.

## Development-fitted confidence follow-up

The unchanged local checkpoints were evaluated on all61development recordings for temperature fitting, followed by fixed scoring of the saved129NOTSOFAR/54LibriCSS Test probabilities. This changes no first-stop count or activity prediction and is not false-recovery calibration. [Commands, measured outcomes and limits](../../docs/existence_calibration_followup.md).

### Source-labelled simulation at every paper speaker count

The local simulation driver invokes the cited EEND project's original planning and rendering programs. It uses actual OpenSLR 16 kHz impulse responses, the EEND project's original MUSAN background package, Kaldi reverberation and SoX. The eight published silence parameters and the shared-silence shortening rule are applied. A sample-exact comparison with the unmodified renderer checks all emitted speaker intervals. The current measured study uses the verified 460-hour clean source pool, WebRTC utterance endpoint trimming, and one independently seeded scene per roster size. These are disclosed reconstruction choices. The released eight scenes do not constitute training the 800,000-mixture backbone.

```bash
.venv-phasecoder/bin/python -m baselines.beyond_der.simulated_pretraining
.venv-gpu/bin/python -m experiments.beyond_der_simulation_evaluation
```

The published EEND simulator is pinned at `b851eecd8d7a966487ed3e4ff934a1581a73cc9e`. The validated local SoX Ubuntu packages are enumerated in `.runtime/eend_sox/packages.json`. Corpus, sampling, noise and RIR identities appear in the simulation receipts. Evaluation uses an independent, frozen local model and each recording’s first 220 seconds, with the shorter recording scored in full. [Simulation manifest](../../results/metrics/beyond_der_simulation_audit/complete.json) · [Original cited simulator](https://github.com/hitachi-speech/EEND) · [Cited pretraining recipe](https://www.isca-archive.org/interspeech_2025/broughton25_interspeech.pdf)

## Simulated pretraining

The cited EEND generator and renderer at commit `b851eecd8d7a966487ed3e4ff934a1581a73cc9e` produced eight recordings covering one through eight speakers. The 531 source placements matched the native sample indices. The source manifests record the actual 460-hour LibriSpeech clean source pool, MUSAN noise, SLR26 room responses, WebRTC source trimming and global silence processing. The original training mixtures and pretrained weights remain unavailable in the inspected sources.

```bash
.venv-gpu/bin/python -m baselines.beyond_der.simulated_pretraining --scenes-per-count 1 --output results/metrics/beyond_der_simulation_audit
.venv-gpu/bin/python -m baselines.beyond_der.pretrain_scenes --corpus results/metrics/beyond_der_simulation_audit --output results/metrics/beyond_der_pretraining_native_pilot --profile pilot --steps 3 --global-batch 2 --noam-scale 1 --device cpu --save-every 3 --resume
```

The checkpoint supports the standard inference loader, local finetuning and optimizer resume. Omit `--resume` for a fresh output directory. A three-step pilot establishes training and serialization. The paper-budget mode requires 100,000 recordings per roster size, global batch 256 and 2.5 million updates. Noam scale, source trimming and optimizer settings are local choices recorded in the protocol. [Training receipt](../../results/metrics/beyond_der_pretraining_native_pilot/completion.json) · [Independent evaluation of three previously trained models on the eight scenes](../../results/metrics/beyond_der_simulation_audit/frozen_evaluation/summary.json)

The 150-epoch EDA and three local TA profiles have a full recording-level independent NIST comparison on LibriCSS and NOTSOFAR. Evaluation on original AMI, VoxConverse, AISHELL-4 and AliMeeting partitions has independent receipts. Mono MCoRec test evaluation uses the published participant roster. [Paired scorer checks](../../results/metrics/beyond_der_local/nist_all_local/summary.json) · [Attractor comparison](../../results/metrics/beyond_der_local/analysis_eda/summary.json)

Whole-session EDA uses a deterministic permutation of encoder frames for each AMI meeting. The paired distant microphone and headset mix use the same permutation seed and separately verified original WAVs, RTTMs and UEMs. The previous frozen TA scores supply an input- and reference-matched comparison. [Runner](../../experiments/beyond_der_ami_eda.py) · [Commands](../../docs/commands.md)

The AMI EDA evaluation on 16 held-out original meetings accepts `MULTISPEAKER_AMI_VERIFIED_TRANSPORT=1` for bounded range transfer. Each waveform must match the SHA256 from the previous full GET on the same microphone. The transport changes the time spent acquiring inputs. The model timing excludes transfer. [Source transport check](../../results/logs/ami_source_transport/IS1009d_Array1-01.json)
## Local loss comparison and missed speakers

From the project root, the following commands run the two Table III training
objectives that were missing from the local comparison. Each uses the same TA
architecture, initialization seed, 128 training meetings and 61 development
meetings as the existing local control, with 150 epochs and 2,400 updates.
The held-out cohorts were previously used for evaluation of the earlier
objectives. The local closeout uses the four already fitted objectives. The two additional loss comparisons below are available for manual reproduction and were removed from the active queue.

```bash
.venv-gpu/bin/python -m experiments.beyond_der_loss_comparison gated_duration
.venv/bin/python -m experiments.beyond_der_loss_table gated_duration
.venv-gpu/bin/python -m experiments.beyond_der_loss_comparison hybrid_duration
.venv/bin/python -m experiments.beyond_der_loss_table hybrid_duration
.venv/bin/python -m experiments.beyond_der_missed_speakers
```

The local gated-only setting uses duration-weighted reduction. The paper does
not specify that reduction for the standalone gated row. The comparison keeps
the fixed inference thresholds and ten-checkpoint development selection.
[Per-speaker outcomes for the earlier four models](../../results/failure_analysis/beyond_der_missed_speakers/speakers.csv) and
[paired crowded-cohort changes](../../results/failure_analysis/beyond_der_missed_speakers/paired_crowded.csv)
distinguish zero recall from the paper's below-5% threshold. MCoRec development
has scored intervals. Its test partition supplies a target roster, and the local
WOLF release has no verified per-speaker timeline.

For each additional duration-reduced checkpoint, run `experiments.beyond_der_loss_mcorec` with the same profile name under `.venv-gpu/bin/python -m`. This evaluates the original mono central input on the 25 labeled development meetings and compares the counts on all 67 held-out recordings with the publisher's target rosters. The development speaker-time components are independently checked with NIST md-eval. Running the same command with `baseline` verifies identical output boundaries and first-stop counts against archived control inference for one actual recording from each split. Test rosters identify participants, some of whom may be silent.
