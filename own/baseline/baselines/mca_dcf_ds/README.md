# mca_dcf_ds

The active four-stream entry point uses the repaired local MC weights and the fixed-identity acceptance receipt. It produced distinct float PCM on MTG_32000. The three-speaker and earlier four-speaker checkpoints below document previous pipeline stages. The previous 230.05% tcpWER is labeled as a failed implementation. [Current execution and results](../../docs/active_baselines_ko.md) · [Stage-level diagnosis](../../results/metrics/baseline_qualification/mca_spatial_repair/MTG_32000/mask_diagnosis.json) · [Per-source functional tests](../../results/metrics/baseline_qualification/mca_acceptance/identity_stitched/transfer/sources.csv)


**네 로컬 코퍼스 평가**. 구성요소 평가 완료 · 완성 모델 미확보. 채널 변경·복구에 따른 이득과 기존 화자 훼손, 단어 삽입을 같은 녹음에서 검증했다. [전체 평가와 데이터별 적용 조건](../../results/observations/reproduction_status_ko.md)


Run the baseline-specific regression suite with `bash baselines/mca_dcf_ds/test.sh` from the workspace root. [Latest measured scope and outstanding experiments](../../results/observations/reproduction_status_ko.md)

**Status: Original cited SC initializer, qualified spatial refinement and NSD components evaluated on all60 LibriCSS recordings; all25,026synthesized mixtures have verified native frontend features. Full MCA remains incomplete.**

Full architecture, equation–code map and differences: [specification](../../docs/specs/mca_dcf_ds.md).

The original RTM, independently trained MC weights, author teacher, complete source training and benchmark scores remain outstanding. The measured local-teacher adaptation on actual original meeting devices, the channel-fusion experiment and the estimated-prior spatial analysis have separate, dated evidence. [Current implementation status](status.json) · [Recent native device runs](../../results/metrics/notsofar_device_adaptation/)

Run commands from the workspace root. Original data are never modified.

## Component verification

```bash
.venv/bin/python -m pytest -q tests/test_mca_spatial_clustering.py tests/test_losses.py tests/test_nsd_real.py tests/test_author_vad.py tests/test_mca_adaptation_prior.py tests/test_initial_clustering.py
```

## Executed entry point

```bash
.venv-gpu/bin/python -m baselines.mca_dcf_ds.run smoke --output results/logs/mca_dcf_ds_architecture_smoke_v2.json
```

`kaldi_features.py` uses pinned native Kaldi and the author i-vector extractor with an explicitly provided estimated/oracle prior. `run.py nsd` accepts fbank/ivector/prior NPZ plus timing/global-ID metadata and converts original logits to probabilities. `experiments.nsd_real_diagnostic` performs full-session overlap aggregation for four actual enrolled speakers. Independent NSD FBANK uses 10 ms; DCF separation uses 16 ms and resizes external NSD masks. The SC checkpoint tensors are not the separately trained RTM NSD model. Real MCoRec dev execution is an oracle-conditioned component test, not MCA or blind counting. `official_spatial.py` runs author WPE/guided-cACGMM; its 90 s command is in `results/fixtures/mca_spatial/command.json`. `run.py spatial-cluster` is the separate pb_bss diagnostic.

`initial_clustering.py --input AUDIO_ONLY_JSON --output NEW_DIRECTORY` runs original ESPnet VAD/cosine/NME/RTTM scripts with native Kaldi and the specified model0012. LibriCSS dev6/test54 are completed without GT inputs; see [initializer audit](../../docs/sc_initializer.md). `experiments.mca_estimated_spatial` executes the original spatial predecessor on two prespecified dev conditions using these estimated priors. This is not full MCA or the NOTSOFAR ResNet initializer.

## Evidence and environment

- `results/logs/mca_dcf_ds_architecture_smoke_v2.json`

- `results/metrics/mca_author_spatial_smoke/run.json`

- `results/metrics/mca_real_frontend_10ms/metadata.json`

- `results/metrics/nsd_real_oracle_diagnostic_10ms/summary.json`

- `results/logs/author_vad_parity/summary.json`

- `results/metrics/mca_author_full_vad/summary.json`

- `results/metrics/initial_clustering_analysis/summary.json`

- `results/metrics/mca_estimated_spatial_dev/summary.json`

- `results/logs/sc_initializer_scorer_parity/summary.json`


CPU analysis: `.venv`; PyTorch/CuPy CUDA: `.venv-gpu`; JAX: `.venv-phasecoder`; native Kaldi: `.kaldi`. Dependency snapshots and source/checkpoint hashes are in `results/logs`; the Kaldi Conda environment also has an explicit platform lock. Python inventories are not clean-machine installation locks. Original full training and original-task held-out benchmarks remain incomplete; the PhaseCoder cross-task diagnostic separately covers all eligible dev/test meetings.

## Estimated NSD and Eq.10–13 execution

`session_nsd.py` and `adaptation_prior.py` execute the predeclared two-session estimated-prior diagnostic. See [the complete equation/source/timing audit](../../docs/mca_adaptation_prior.md) for exact commands,1195 inference windows,474 utterance records,3934 candidate audits and qualified choices. Padding uses original training i-vectors. The SC checkpoint branch is not verified RTM; no full MCA or adaptation training completion is claimed.

## Full-cohort execution

All60 original SC/spatial-predecessor recordings,60count-only oracle outputs and the session-budget study are complete. [Evidence, equation/code mapping, numerical differences and commands](../../docs/sc_initializer.md). These component evaluations do not establish full trained MCA reproduction.


Full LibriCSS qualified NSD and Eq10–13 candidate-prior follow-up: [execution, equation-to-code scope and limits](../../docs/nsd_full_cohort.md). This does not supply independently trained RTM/MC weights or complete MCA training.


## Actual Eq.14 synthesis and KD-core extension
All60 LibriCSS recordings now have actual seven-channel synthesis and independent full waveform replay: 25,026 mixtures / 240.292h. The full original NSD architecture also completes one real-input KD optimizer contract; reusable five-epoch training code is present. **Original MCA teacher training and full five-epoch adaptation are still incomplete.** [Exact equations, configuration, commands, quality measurements and limits](../../docs/mca_adaptation_synthesis.md). The global requirement audit is `results/observations/completion_audit.json`; no incomplete target baseline is marked complete.

The [complete native-feature audit](../../docs/mca_native_adaptation_features.md) documents86,455,081frames and203,704training windows,2,100independent bitwise frontend comparisons,400retained per-mixture enrollment failures, and the separately declared real source-session enrollment profile. `train_adaptation.py` requires a real independently trained teacher; the software-test SC copy is explicitly rejected.

Latest qualified execution and source corrections: [original ASR / NSD-spatial follow-up](../../docs/original_asr_followup.md). Full trained reproduction remains incomplete.

API 비용으로 해당 RAISE 경로는 사용자 지시에 따라 보류합니다. 실제 mask 목적함수·공식 MVDR 검증, reference 정렬 재검증, 무손실 캐시 보관의 결과와 명령은 [비API 후속 작업](../../docs/non_api_followup.md)에 있습니다. 전체 재현 완료를 의미하지 않습니다.

### Supervised MC pilot on original NOTSOFAR simulation shards

The following commands read 12 fixed three-second crops from the authors’ original train and validation partitions. The range reader preserves the ternary activity, original per-column PCM scales, channel layout and time indices. It checks the mixture against all speech, reverberation and noise components. Six training clips supervise the full separation Conformer using the printed mask loss and oracle activity. The six validation clips come from three other original scenes. Post-training inference uses the cited 7-channel MVDR, with SI-SDR against the direct/early image at the reference microphone. Receipts record the original LFS object identifiers, fetched byte intervals, model weights and per-target scores.

```bash
.venv/bin/python -m scripts.acquire_notsofar_simulation_crops
.venv-gpu/bin/python -m experiments.mca_original_simulation
.venv-gpu/bin/python -m experiments.mca_simulation_beamforming
```

The pilot uses the predecessor Conformer dimensions and fixed oracle activity. The unverified independent RTM, the teacher, joint training and the original adaptation remain outstanding. [Objective evaluation](../../results/metrics/mca_original_simulation/summary.json) · [Beamforming evaluation](../../results/metrics/mca_original_simulation/beamforming/summary.json)

The local reconstruction of the specialized teacher uses annotated single-speaker regions of NOTSOFAR training recordings, actual full-size NSD optimization, separate development evaluation and a session-isolated five-epoch KD driver. Run state, commands, storage and the original-teacher distinction are documented in the [teacher and adaptation protocol](../../docs/mca_native_adaptation_features.md).

## NOTSOFAR evaluation devices and trained teacher

The original spectral initializer and the available DCF NSD branch now run with estimated speaker priors on original evaluation microphones. Their windowed decoder reproduced all 60,377 posterior frames of a previously saved LibriCSS recording exactly. Original native Whisper words feed both activity assignments. The distinct spatial run applies the original seven-channel WPE/cACGMM procedure and the MCA clean-activity equations. Each run records its own benchmark scope. [Commands](../../docs/commands.md) · [Posterior parity](../../results/metrics/notsofar_challenge_sc_nsd/parity.json) · [Native device scores](../../results/metrics/notsofar_challenge_sc_nsd/test/scores_first_pair/summary.json)

The independently optimized local teacher completed three epochs on 72 training meetings, with 36 separate development meetings and 2,472 optimizer updates. It supplies soft labels for per-recording five-epoch KD. Its initialization, simulation volume and optimizer are reconstruction choices. [Teacher configuration](../../configs/mca_reconstructed_teacher.json) · [Actual trained state](../../results/metrics/mca_reconstructed_teacher/completion.json)

For the source-supervised Eq. 5 joint NSD and MC baseline, run `.venv-gpu/bin/python -m experiments.mca_joint_original_crops` after the native acquisition and frontend commands. Score the same source samples with `experiments.mca_joint_source_eval`. The full local run contains 20 epochs on 12 original training windows with fixed validation scenes. The three-second central separator receives actual predicted NSD probabilities with a verified nonzero separation gradient. [Source, commands and independent scoring](../../docs/commands.md) · [Joint training settings](../../configs/mca_joint_original_crops.json)

### Near-field training data and equal-update comparison

Six native seven-channel rooms from the reconstructed NF-Sim training schedule use original annotated training voices. The dataset driver reruns the published simulator, verifies every output WAV against the existing room receipt and projects the organizer's word intervals into mixture time. Unlabeled gaps within a turn are ambiguous. The original Kaldi frontend produces enrollment i-vectors. The registered comparison replaces six of twelve windows in the existing 12.8-second training branch and evaluates the same six official validation scenes. This locally specified experiment uses a bounded source corpus and oracle enrollment.

```bash
.venv/bin/python -m experiments.mca_near_field_training_data
.venv-gpu/bin/python -m experiments.mca_joint_nf_comparison train
.venv-gpu/bin/python -m experiments.mca_joint_nf_comparison score
```

The validated inputs, training epochs and per-target SI-SDR outputs are tracked under `results/metrics/mca_joint_near_field/`. Completion requires a separate receipt for each command. [Sampling and supervision protocol](../../configs/mca_joint_near_field.json)

Some reconstructed rooms have digital silence. In the equal-update mixed-source study a training frame contributes to both joint losses only when its source annotations are determinate and every mixture-frequency denominator is positive. The full real waveform still enters the model. Counts of excluded frames and zero-magnitude bins are saved for each training room. The original simulation control has positive denominators throughout.
