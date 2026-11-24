# Execution commands and evidence locations

이 문서는 이전 연구 실행 기록이다. 이미 정리한 실험은 원본 Git 커밋 `3e334d8de078c3888489ddb047be5c4dc273de46`에서 확인할 수 있다. 현재 모델 실행 명령은 [재구축 실행 절차](rebuild/replay.md)에 있다.

[2026-11-22 공개 자료, 실제 감독 학습, 동일 음원의 복구·화자 ID 검증 및 실행 명령](measured_recovery_followup.md)

Run from `/home/yereum/proj/multi-speaker/own/baseline`. The original datasets are read only. These commands correspond to operations executed in this artifact; dependencies are recorded as installed snapshots rather than an asserted clean-machine lock.

## Data, components and diagnostics

```bash
.venv/bin/python scripts/fetch_sources.py
.venv/bin/python -m evaluation.datasets
.venv/bin/python -m experiments.characteristics
.venv/bin/python -m pytest -q tests
.venv/bin/python scripts/scorer_parity.py
.venv/bin/python -m scripts.audit_clean_references
.venv/bin/python -m experiments.spatial_probe
.venv/bin/python -m experiments.figures
.venv/bin/python scripts/reference_audit.py
```

Logs: `source_acquisition.json`, `dataset_adapters.log`, `characteristics.log`, `unit_tests.log`, `spatial_probe.log`, `figures.log`, `reference_audit.log` in `results/logs`. Original source download hashes and Git commits are recorded; rerunning downloads later may retrieve changed sources, so use the recorded commits/hashes for reproduction. Local file/header inventories are retained from the initial read-only audit.

## Official model execution

```bash
.venv-phasecoder/bin/python -m baselines.phasecoder.run --smoke
.venv-gpu/bin/python -m baselines.spatialnet.run --smoke --device cuda --output results/logs/spatialnet_gpu_smoke.json
.venv/bin/python -m experiments.arraydps_batch
.venv/bin/python -m experiments.arraydps_asr --wait-for-batch
.venv/bin/python -m experiments.arraydps_analysis
```

PhaseCoder smoke is synthetic with the official example geometry; SpatialNet smoke has random weights. Neither command is a dataset accuracy evaluation. ArrayDPS batch defaults to corrected `arraydps_overlap_v2`; the exact command for each full 400-step real-audio run is saved in its `case_*/command.json`. Input cohort/seed/source-count provenance are preserved. ASR uses the downloaded pinned revision `0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf` of `mobiuslabsgmbh/faster-whisper-large-v3-turbo`, checkpoint SHA256 `e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da`. The separator prior hash is in every run.json. The initial incorrect mixed-setting run remains separate and marked superseded.

The original single four-second ArrayDPS pilot is retained under `results/metrics/arraydps_libricss_pilot` and is also excluded from corrected-cohort statistics.

## Reports and provenance

```bash
.venv/bin/python -m scripts.publish_measured_results
.venv/bin/python -m scripts.requirement_register
.venv/bin/python scripts/availability.py
.venv/bin/python scripts/reports.py
.venv/bin/python scripts/validate_artifacts.py
.venv/bin/python scripts/provenance.py
```

Each figure has PDF/SVG/600 dpi PNG, caption text and source CSV under results/tables; qualitative signal arrays are NPZ. The two reports are saved as PDF plus editable Markdown in `results/observations`. Every unsupported requested figure has an entry in `results/figures/requested_figure_status.json`.

## Prepared commands not yet executed on model predictions

```bash
.venv/bin/python -m evaluation.run --predictions REAL_PREDICTIONS.jsonl --output results/metrics/RUN_ID
.venv/bin/python -m experiments.recovery_analysis --actions MEASURED_ACTIONS.jsonl --protocol FROZEN_POLICY.json --output results/recovery_oracle/RUN_ID
```

These are interfaces, not claims of completed evaluations. Completed supplementary local Beyond DER TA predictions are now available for both full held-out cohorts; original trained Beyond DER/MCA/PATSE/SpatialNet reproduction and the full seven-model C–E matrix remain incomplete. Format/rules are in docs/evaluation_protocol.md. Missing provenance, labels or measured cost fields cause an error rather than placeholder scores.

## Additional implemented architectures and original-source integration

```bash
.venv-gpu/bin/python -m baselines.beyond_der.run smoke --device cuda --output results/logs/beyond_der_architecture_smoke.json
.venv-gpu/bin/python -m baselines.beyond_der.run real-smoke --device cuda --output results/logs/beyond_der_real_audio_smoke_v2.json
.venv-gpu/bin/python -m baselines.mca_dcf_ds.run smoke --output results/logs/mca_dcf_ds_architecture_smoke_v2.json
.venv-gpu/bin/python -m tests.integration_mca_author
.venv-gpu/bin/python -m baselines.patse.run
```

Beyond DER executes full-size TA/EDA networks and optimizer updates; original training has not run. The repeatable 30 s MCoRec optimizer validation is recorded in `beyond_der_real_audio_smoke_v2.json`, including exact sample range, decoded waveform hash, full configuration, finite gradients and measured cost. The earlier ad hoc run remains in `beyond_der_real_audio_smoke.json`; the new run uses the checked-in alpha=1 training-loss configuration and saves no model checkpoint. MCA smoke strictly loads the public SC precursor NSD and runs an untrained MC separator backward; it does not evaluate trained MCA. PATSE entry point runs the original trained TIGER two-source backbone, not full PATSE.

The author WPE/cACGMM 90 s real-audio command is preserved exactly as an argument array at `results/fixtures/mca_spatial/command.json`. It invokes `baselines.mca_dcf_ds.official_spatial` with explicitly oracle initialization; output is `results/metrics/mca_author_spatial_smoke`. Its output directory must be new to avoid overwriting a run. Numeric parity/STFT reconstruction evidence is `results/logs/mca_author_numeric_parity.json`.

## Additional actual spatial and recovery diagnostics

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python -m experiments.mvdr_oracle_pilot
.venv/bin/python -m experiments.recovery_pilot_analysis
.venv-phasecoder/bin/python -m experiments.phasecoder_probe
.venv/bin/python -m experiments.phasecoder_analysis
```

The 30 MVDR runs use `configs/mvdr_oracle_pilot.json` and the same frozen 10 ArrayDPS segments. This separate pb_bss/Hann/noWPE/GT-initialized diagnostic is not the author SI-SSD pipeline. Segment-level cost is charged once for both reference utterances. Analysis revision 2 freezes nested policy prefixes, an exact lexicographic MILP and a fixed-action oracle scheduling control. Shared baseline ASR and missing candidate detection are explicit in outputs.

PhaseCoder uses the official NOTSOFAR nominal geometry function with its unresolved TODO retained. `configs/phasecoder_probe.json` defines the separate identity diagnostic; no localization ground truth is invented. Exact snippet sample indices, original channel paths, all head outputs and learned embeddings are retained. These initial experiments use development data. The subsequent frozen full dev/test identity diagnostic below is reported separately, without claiming original localization accuracy.

## RAISE original-backbone DIRECT execution

The local directory name contains a Unicode zero-width character; discover it using the literal glob below instead of guessing the path. This command was executed successfully; the single answer was wrong and is retained.

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import subprocess
matches=list(Path('/home/yereum/proj/multi-speaker/own').glob('acoustic-spatial-linguistic*/models/audio'))
assert len(matches)==1
subprocess.run(['.venv-gpu/bin/python','-m','baselines.raise.run','--mode','direct',
 '--audio-model',str(matches[0]),'--fixture','results/fixtures/mmar/fixture.json',
 '--output','results/logs/raise_direct_smoke.json'],check=True)
PY
```

At the initial access check, official generator/extractor weights returned 403; the historical response is retained in `raise_backend_access.json`. Both repositories are now authorized, and original Stable Audio generation and the Qwen → SAM-Audio-large → Qwen extraction path have actually executed. Their commands and evidence are recorded later in this document. Full router-driven mode remains unexecuted because GPT-4o-mini API credentials are not configured; component execution is not a full-agent accuracy result.

## Prepared full training interface — not executed

```bash
.venv-gpu/bin/python -m baselines.beyond_der.train --manifest ORIGINAL_CORPORA_TRAIN_DEV_MANIFEST.jsonl --datasets ORIGINAL_CORPUS_NAMES --config baselines/beyond_der/train_config.json --profile paper_finetune --initialize ORIGINAL_PRETRAINED_RECONSTRUCTION.pt --output results/training/beyond_der
.venv-gpu/bin/python -m baselines.beyond_der.run average --index VALIDATION_INDEX.json --output AVERAGED.pt
```

These illustrate validated argument interfaces, not a claim of original-corpus reproduction: the original-corpus manifest is a placeholder, and `paper_finetune` requires explicit original-pretraining provenance. The exact paper-corpus manifest and pretrained model remain unavailable here. `local_supplemental` must be used for local-corpus training and reported separately. Alpha 2 requires the prescribed alpha 1 warm-start. No test split may select checkpoints or thresholds.


## Executed native Kaldi and NSD component diagnostic

```bash
.venv/bin/python -m baselines.mca_dcf_ds.kaldi_features --dataset mcorec --session session_56 --recording central --prior results/fixtures/mca_real_frontend/oracle_prior.json --output results/metrics/mca_real_frontend_10ms --fbank-frame-shift-ms 10 --allow-pcm16-cache
.venv/bin/python -m experiments.nsd_real_diagnostic --frontend results/metrics/mca_real_frontend_10ms --output results/metrics/nsd_real_oracle_diagnostic_10ms
```

Both output paths must be new when repeating; current files are completed execution evidence. Conda native Kaldi package5.5.1172/cpu_ha6a0dec_2 is pinned in `results/logs/environment_kaldi.explicit.txt`; `kaldiio==2.18.1` reads features in the analysis environment. Native command arrays, configurations, source/extractor/binary hashes and every stage log are retained. FLOAT input requires an explicitly permitted derived PCM16 cache, with measured quantization error and no resampling or normalization. The original waveform remains unchanged.

The supplied prior is explicitly oracle. The public SC checkpoint NSD tensors are not established as the independently trained RTM NSD model. Whole-session output probabilities, scoring records and correction history are under `nsd_real_oracle_diagnostic_10ms` and `results/logs/nsd_fidelity_corrections.json`. The earlier16ms variants remain separate and must not be reported as exact NSD/MCA reproduction. Known input count4 is not an evaluated counting capability.

## Executed frozen PhaseCoder full eligible dev/test cohorts

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv-phasecoder/bin/python -m experiments.phasecoder_probe --config configs/phasecoder_probe_all_dev.json --output results/metrics/phasecoder_probe_all_dev
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv-phasecoder/bin/python -m experiments.phasecoder_probe --config configs/phasecoder_probe_all_test.json --output results/metrics/phasecoder_probe_all_test
.venv/bin/python -m experiments.phasecoder_full_analysis
```

The actual dev/test jobs ran concurrently on CPU, so runtime files are execution evidence rather than a controlled efficiency comparison. Completed outputs reject overwrite. Models/features/classifier were frozen before test inference. Exactly36dev/129testmeetings and4,638/12,778probes were processed; every eligible meeting contributes one complete seven-channel device. This is an oracle-enrolled identity diagnostic on new meetings, not blind discovery, original localization or a seven-model ranking. The enrolled-only stratification was added post-hoc to expose missing-enrollment confounding; all primary predictions remain unchanged. Source CSVs and three additional figures come from the saved results.

An accidentally unscoped pytest run attempted to collect external vendor suites with dependencies unavailable in the analysis environment. Its error log is retained as `unscoped_pytest_vendor_collection.log`; project tests are in `tests/` and now explicitly selected by `pytest.ini`. Independent upstream numerical/integration checks remain separate evidence, not implied by project unit-test success.

## ArrayDPS recipe sensitivity and literal author postprocessing

```bash
.venv/bin/python -m experiments.arraydps_batch --recipe paper_hyperparameter_ablation --output-root results/metrics/arraydps_paper_parameters
.venv/bin/python -m experiments.arraydps_batch --recipe paper_c2_qualified --output-root results/metrics/arraydps_paper_c2
.venv/bin/python -m experiments.arraydps_asr --root results/metrics/arraydps_paper_parameters
.venv/bin/python -m experiments.arraydps_asr --root results/metrics/arraydps_paper_c2
.venv/bin/python -m experiments.arraydps_recipe_analysis
.venv/bin/python -m tests.integration_author_vad
.venv/bin/python -m experiments.mca_author_full_analysis
```

The source-mask generation command, including the complete603.794375s real session and explicitly oracle priors, is stored as an argument array in `results/fixtures/mca_full_spatial/command.json`. Execute that array before `mca_author_full_analysis`; it creates a new output directory. The actual sequential job arrays and logs are `results/logs/reproduction_extension_commands.json`, `reproduction_extension_jobs.log` and `reproduction_extension_stage*.log`. The ArrayDPS batch rejects resuming a different recipe into existing outputs.

The four-parameter and qualified C.2 conditions are fixed in their respective configs before inference. The latter's paper ambiguities are documented in `docs/reproduction_extensions.md`; it retains original FCP stabilizers and is not an exact original-table reproduction. Each condition executes400steps on the same ten cases. The expanded recovery analysis is separate from the earlier pilot, with140reference/action records and50prespecified random-policy seeds. Algorithmic percentile bands are not population confidence intervals.

Octave9.4 is installed in `.octave`, with `environment_octave.explicit.txt` recording exact packages. The parity script applies the package-required `OCTAVE_HOME` prefix, executes original MATLAB numerical functions and preserves hash-logged driver overlays. Initial Octave activation and ArrayDPS pandas ABI failures are retained separately; the GPU environment has a local pandas2.2.3 compatible with its NumPy. No base environment was replaced.

## Controlled ArrayDPS normalization follow-up

```bash
.venv/bin/python -m experiments.arraydps_batch --recipe independent_guidance_ablation --output-root results/metrics/arraydps_independent_guidance
.venv/bin/python -m experiments.arraydps_asr --root results/metrics/arraydps_independent_guidance
.venv/bin/python -m experiments.arraydps_guidance_analysis
```

The actual sequential argument arrays are in `results/logs/guidance_ablation_commands.json`, with stage and per-case execution logs. Configuration revision2 retains the original shared clipping attenuation; revision1 failed preflight before any sampling step. Only the normalization expression changes relative to the four-parameter control. This was a development hypothesis chosen after the earlier comparison, not a held-out test. Its40reference/condition records are separate from the earlier140-row expanded action matrix. See `docs/reproduction_extensions.md` for equations and the additional clipping difference in the qualified C.2 profile.


## Estimated SC initialization and real spatial recovery

The exact archived sources, original model0012 download/hash, audio-only plans, complete executed commands and output paths are in [sc_initializer.md](sc_initializer.md). New inference runs refuse overwrite. The actual commands and per-stage return codes are preserved in every `results/metrics/espnet_libricss_sc_{dev,test}/NNN/commands.json` and `mca_estimated_spatial_dev/NNN/commands.json`. `.venv/bin/python -m experiments.initial_clustering_analysis`, `-m experiments.estimated_spatial_analysis`, `-m experiments.sc_failure_case` regenerate the four measured figure bundles. `.venv/bin/python -m scripts.sc_initializer_scorer_parity` independently checks all60real SC outputs.

## Measured-coordinate PhaseCoder LOCATA extension

The data/coordinate/physical-label contracts are documented in [phasecoder_locata.md](phasecoder_locata.md). Executed commands:

```bash
.venv/bin/python scripts/fetch_locata.py --download
OMP_NUM_THREADS=4 .venv-phasecoder/bin/python -m experiments.phasecoder_locata --split dev
OMP_NUM_THREADS=4 .venv-phasecoder/bin/python -m experiments.phasecoder_locata --split eval
.venv/bin/python -m experiments.locata_analysis
OMP_NUM_THREADS=4 .venv-phasecoder/bin/python -m experiments.locata_ablation
OMP_NUM_THREADS=4 .venv-phasecoder/bin/python -m experiments.locata_contract_diagnostic
.venv/bin/python -m experiments.locata_ablation_analysis
OMP_NUM_THREADS=4 .venv-phasecoder/bin/python -m experiments.phasecoder_cost
.venv/bin/python -m scripts.validate_locata
```

Inference refuses overwrite; use a separate checkout/output root for independent reruns. The contract diagnostic is post-hoc/dev-only and must not replace frozen original predictions. Logs: `results/logs/phasecoder_locata_*.log`, `locata_download*.log`, `locata_validation.log`, `phasecoder_cost.log`. A mistaken preflight expected-recording count failed before inference and was corrected from the archive inventory; its log remains. Download restarts improved transport only, validating cached members again. Full archive MD5 is not asserted by selected-member downloads. The native original WAVs are unchanged.

The isolated PhaseCoder environment additionally installs `pandas==3.0.3` for metadata parsing. Its exact current inventory is `environment_phasecoder_current.lock.txt`; the installation log is retained. LOCATA annotation metadata is read only. Individual inference metadata retains the acquisition-manifest hash seen at start; the top-level acquisition manifest grows as eval downloads complete. Final stable per-member SHA256/CRC values, rather than an earlier partial manifest's whole-file hash, govern downloaded content integrity.

## Estimated NSD and MCA adaptation-prior equations

[Complete command/provenance and output guide](mca_adaptation_prior.md). Exact frontend, NSD and adaptation_v2 command arrays are retained under `results/metrics/mca_estimated_nsd_dev/{000,005}/`. The analysis command is `.venv/bin/python -m experiments.adaptation_prior_analysis`; the complete project suite is `.venv/bin/python -m pytest tests -q`. These commands executed real estimated-prior component inference, not full MCA training. Original parser/provenance errors and a test collection attempt in the wrong environment remain logged.

## Fixed five-sample ArrayDPS and full MMAR DIRECT follow-up

These commands preserve earlier completed runs. The ArrayDPS cohort stays fixed;
seed2026 is reused and seeds2027–2030 add40actual400-step samples.

```bash
.venv/bin/python -m experiments.arraydps_five_trial_batch
.venv/bin/python -m experiments.arraydps_five_trial_asr --wait
.venv/bin/python -m experiments.arraydps_five_trial_batch --verify-only
.venv/bin/python -m experiments.arraydps_five_trial_analysis
```

The original batch commands for this follow-up are saved individually in
`results/metrics/arraydps_five_trials/case_*/command.json`; `protocol.json`
records the five seeds and the GT-free selection rule before sampling.
The ASR process can overlap sampling on CPU, so times are measured stage costs,
not an isolated end-to-end speed benchmark. Analysis uses exactly the existing
0.5-second timed-phrase boundary tolerance. SDR-based A-Max is unavailable;
the reported lexical oracle is a separately labeled evaluation bound.

```bash
.venv/bin/python -m scripts.fetch_mmar
.venv/bin/python -m experiments.mmar_direct prepare
# Run only after the other CUDA batch exits: the RTX5080 has16GB.
.venv-gpu/bin/python -m experiments.mmar_direct run
.venv/bin/python -m experiments.mmar_direct_analysis
.venv/bin/python docs/sources/mmar/evaluation.py --input results/metrics/mmar_direct_full/author_grader_input.jsonl
```

`prepare` refuses to overwrite a frozen protocol. `run` resumes only matching
completed prediction IDs/hashes. The inference plan contains no answers,
reasoning, cues, rubric or category fields. The full1,000-item prediction set
must exist before the separate grader will run. The unchanged original scorer
is pinned to author commit3bce090a967db576c8ad433b290a8da582d6d2a0.
Seventeen native clips exceed30seconds; the explicitly logged prefix matches
the official frontend crop, as verified in`mmar_frontend_crop_parity.json`.
This run evaluates the original Qwen DIRECT backbone with a fixed reconstructed
prompt, not full RAISE. The original403access failures are recorded again in
`results/logs/raise_backend_access_20261121.json`.

After both analyses complete:

```bash
.venv/bin/python -m scripts.finalize_extended_evidence
.venv/bin/python -m scripts.availability
.venv/bin/python -m pytest tests -q
.venv/bin/python -m scripts.reports
.venv/bin/python -m scripts.render_report_previews
.venv/bin/python -m scripts.validate_artifacts
.venv/bin/python -m scripts.provenance
```

Preview rendering does not by itself constitute visual review. Inspect the
actual standalone figures and report pages, then record their final hashes.

The public MMAU partition uses the same frozen original-Qwen runner:

```bash
.venv/bin/python -m pip install pyarrow==20.0.0
.venv/bin/python -m scripts.fetch_mmau
.venv/bin/python -m experiments.mmau_direct prepare
# Sequential GPU execution, after MMAR releases the GPU.
.venv-gpu/bin/python -m experiments.mmau_direct run
.venv/bin/python -m experiments.mmau_direct_analysis
.venv/bin/python docs/sources/mmau/evaluation.py --input results/metrics/mmau_direct_full/author_grader_input.json
```

`fetch_mmau` pins and verifies the official1.213GB parquet SHA256, preserves
embedded encoded audio bytes, and checks all1,000question/choice/answer fields
against the pinned author Git metadata. The source script requires
`model_output`; its README calls this field`model_prediction`. The actual
script is the scoring authority. This is the public test-mini partition,
not the9,000answer-withheld test. No external leaderboard submission is made.
The original RAISE partition/revision is unspecified. Final documentation and
validation now require both1,000-question outputs and the five-sample ArrayDPS
analysis, so missing completed results cannot silently pass as delivery.

The frozen primary QA metric counts format-invalid outputs as incorrect. The
unchanged author text scorer is a separate secondary metric and can credit an
invalid-format raw response without changing it. The distinction was documented
while MMAR inference was running after inspecting response formats, before
aggregate ground-truth grading (`results/logs/qa_scoring_policy_clarification.json`).
No prompt, parser, model, or prediction was changed. Both scores and separate
cluster intervals are preserved; not every descriptive analysis is preregistered.

## Existing SC speaker-miss attribution

```bash
.venv/bin/python -m experiments.sc_miss_mechanisms
```

This post-hoc audit reads saved VAD, predictions, and GT solo intervals for all 480 dev/test speaker instances. It does not change inference or tune thresholds. All nine exact-zero test misses are shown, with no cherry-picked case subset.

The original author scorers tokenize answers into unordered word sets. A separate
post-hoc audit evaluates every wrong choice against this unchanged scoring rule;
`author_choice_collision_audit.json` records all collisions and
`author_scoring_disagreements.jsonl` records observed disagreements. MMAR has
20 questions with at least one wrong choice accepted by this rule; 9 actual valid
but incorrect option outputs received author credit. Both official and strict
scores remain visible, and the original scorer is not patched.

MMAU analysis initially stopped on 13 original `category` annotations represented
as `["Reasoning"]` rather than a string. The grouping adapter now uses the sole
label while preserving raw annotations; a regression test covers this case and
rejects unsupported multi-label collapse. The failed log is retained as
`mmau_direct_analysis_failed_category_list.log`. No model inference was repeated.
`header_decode_audit.json` separately records 38 MP3 assets whose header estimates
differ slightly from actual decoded durations; inference and cost calculations
use decoded samples. Original encoded audio bytes and the frozen plan are intact.

## Full-cohort spatial, count and budget execution

```bash
.venv/bin/python -m tests.integration_spatial_streaming
.venv/bin/python -m experiments.sc_count_oracle prepare
.venv/bin/python -m experiments.sc_count_oracle run
.venv/bin/python -m experiments.sc_count_oracle_analysis
.venv/bin/python -m scripts.full_cohort_scorer_parity --root results/metrics/sc_count_oracle
.venv/bin/python -m experiments.spatial_full_cohort prepare
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv-gpu/bin/python -m experiments.spatial_full_cohort run
# Original batch OOM is retained. Same frozen numerical code resumed in fresh processes:
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv-gpu/bin/python -m experiments.spatial_full_resume
.venv/bin/python -m evaluation.run --predictions results/metrics/estimated_spatial_full/dev/predictions.jsonl --output results/metrics/estimated_spatial_full/dev/evaluation
.venv/bin/python -m evaluation.run --predictions results/metrics/estimated_spatial_full/test/predictions.jsonl --output results/metrics/estimated_spatial_full/test/evaluation
.venv/bin/python -m experiments.spatial_full_analysis
.venv/bin/python -m scripts.full_cohort_scorer_parity --root results/metrics/estimated_spatial_full
.venv-gpu/bin/python -m experiments.spatial_memory_profile
.venv/bin/python -m experiments.spatial_budget_features prepare
.venv/bin/python -m experiments.spatial_budget_features run
.venv/bin/python -m experiments.spatial_session_budget
.venv/bin/python -m experiments.spatial_turn_dynamics
.venv/bin/python -m experiments.spatial_channel_ablation prepare
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv-gpu/bin/python -m experiments.spatial_channel_ablation run
for profile in channel2 channel4; do
  for split in dev test; do
    .venv/bin/python -m evaluation.run --predictions results/metrics/estimated_spatial_channels/$profile/$split/predictions.jsonl --output results/metrics/estimated_spatial_channels/$profile/$split/evaluation
  done
  .venv/bin/python -m scripts.full_cohort_scorer_parity --root results/metrics/estimated_spatial_channels/$profile
done
.venv/bin/python -m experiments.spatial_channel_analysis
.venv/bin/python -m experiments.spatial_channel_budget
.venv/bin/python -m experiments.spatial_channel_uncertainty
.venv/bin/python -m experiments.spatial_channel_posterior_audit
.venv/bin/python -m scripts.validate_spatial_channels
.venv/bin/python -m scripts.validate_full_cohort
.venv/bin/python -m scripts.finalize_full_cohort
.venv/bin/python -m scripts.availability
.venv/bin/python -m scripts.reports
```

All prepare/new-run directories are exclusive. Do not overwrite immutable runs to rerun; use a separate copy/output root. Actual original commands, count-analysis failed assertion and correction, OOM/recovery, independent NIST, memory counters and tests remain in `results/logs`. Count evaluation used the same `evaluation.run` command with root `sc_count_oracle` for both splits. The initial count-analysis exact floating sum assertion was corrected to a1e−7 roundoff tolerance; scoring data/settings were unchanged. Feature definitions were frozen before full spatial analysis. Runtime includes successful observed work, not an invented failed-attempt total.

## Final source version and delivery verification

After source edits and explicit visual review are complete:

```bash
.venv/bin/python -m scripts.snapshot_sources
.venv/bin/python -m scripts.provenance
.venv/bin/python -m scripts.validate_artifacts
.venv/bin/python -m scripts.verify_delivery
```

The snapshot creates a new local Git repository under `results/logs/source_snapshots/`,
commits the explicit source/configuration/documentation manifest, and verifies every
committed blob against its SHA256. It does not modify the enclosing repository or
publish anything. The snapshot commit versions the delivered source files; vendor
commits, environments, checkpoints and experimental outputs have separate manifests.
An existing successful artifact validation may be reused if its inputs have not
changed. `verify_delivery` also requires the report/figure hashes to match the actual
visual review. None of these checks declares unfinished paper reproductions complete.


## Exploratory LOCATA transfer and full qualified NSD follow-up

See `docs/phasecoder_transfer.md` for frozen profile commands and limits. Full NSD execution uses `experiments.nsd_full_cohort --split dev --start 0 --stop 6`, then successful test batches `[0,9),[9,18),[25,30),[30,35),[39,42),[42,45),[45,48),[48,51),[51,54)`. Attempts `[18,27)` and `[35,40)` received SIGTERM after completing18–24 and35–38, respectively. Partial25/39 outputs are preserved under `interrupted/` and were reexecuted unchanged. The cause of SIGTERM is not established; incomplete-attempt time is excluded from successful-action costs. Exact commands are retained per recording under `results/metrics/nsd_full_cohort/{dev,test}/NNN/commands.json`; the final split evaluation runs only when all expected outputs exist. No reference activity/count is supplied. Subsequent commands: `experiments.adaptation_full_cohort --split dev/test`, `scripts.full_cohort_scorer_parity --root results/metrics/nsd_full_cohort`, `experiments.nsd_full_analysis`, `experiments.adaptation_full_analysis`, `experiments.nsd_spatial_budget`, `scripts.validate_nsd_full_cohort`. All these modules use `.venv/bin/python -m`; the NSD runner invokes the separately recorded GPU environment. New output directories are exclusive. The NSD branch is not a verified independent RTM/MCA checkpoint.

The structured follow-up observation export is executed with `.venv/bin/python -m experiments.export_transfer_observations`; its four records preserve research questions, setup, quantitative evidence, supporting artifacts, interpretation, method limits, design hypotheses and alternative explanations. This does not mark any missing full-model experiment complete.


## Actual Eq.14 synthesis and KD-core extension
All60 LibriCSS recordings now have actual seven-channel synthesis and independent full waveform replay: 25,026 mixtures / 240.292h. The full original NSD architecture also completes one real-input KD optimizer contract; reusable five-epoch training code is present. **Original MCA teacher training and full five-epoch adaptation are still incomplete.** [Exact equations, configuration, commands, quality measurements and limits](mca_adaptation_synthesis.md). The global requirement audit is `results/observations/completion_audit.json`; no incomplete target baseline is marked complete.


## Native adaptation corpus and connected PATSE follow-up

Complete source-session enrollment corpus and independent validation:

```bash
.venv/bin/python -m scripts.validate_adaptation_features
.venv-gpu/bin/python -m baselines.patse.validate_recomputation
.venv-gpu/bin/python -m baselines.patse.validate_network
```

Per-mixture enrollment failures are retained; the complete corpus uses the separately named source-session profile. All actual generation/frontend commands and receipts are linked in `docs/mca_native_adaptation_features.md`. A five-epoch adaptation driver is implemented but is not invoked with a copied, untrained substitute for the missing independent teacher.

## Full-size local Beyond DER training and frozen held-out evaluation

```bash
.venv-gpu/bin/python -m baselines.beyond_der.train_cached \
  --datasets mcorec notsofar --config baselines/beyond_der/train_baseline_config.json \
  --output checkpoints/beyond_der_local_baseline --device cuda
.venv-gpu/bin/python -m baselines.beyond_der.train_cached \
  --datasets mcorec notsofar --config baselines/beyond_der/train_config.json \
  --output checkpoints/beyond_der_local_hybrid_alpha1 --device cuda
.venv-gpu/bin/python -m scripts.finish_beyond_der_local
```

The actual first two jobs use `scripts.run_logged_job`; exact commands, completion codes and timestamps are in `results/logs/beyond_der_local_*_receipt.json`. The controller waits for both complete150-epoch runs, averages the10best dev checkpoints, evaluates both held-out cohorts, then starts the separate alpha2continuation and comparison. Do not start duplicate jobs while the saved workflow is running. Stage receipts and completed output hashes distinguish success from planned work. These are `local_supplemental` runs with absent original80khpretraining.

## Original RAISE backend integration and private API setup

```bash
PYTHONPATH=.runtime/stable_audio_dependencies:vendor/stable_audio_tools \
  .venv-gpu/bin/python -m baselines.raise.validate_imagination
PYTHONPATH=.runtime/stable_audio_dependencies:vendor/stable_audio_tools \
  .venv-gpu/bin/python -m baselines.raise.validate_imagination_branch
PYTHONPATH=.runtime/sam_audio_dependencies:vendor/dacvae:vendor/perception_models:vendor/sam_audio \
  .venv-gpu/bin/python -m baselines.raise.validate_extraction
```

Integration outputs are exclusive; use a new `--output` directory for a new attempt and retain original failures. Large gated weights live in volatile RAM, with pinned repository revisions and checksum manifests under `results/logs/raise_*_acquisition.json`. Both repository accesses are authorized. The original model components are retained; offload/configuration and missing original prompt details are documented.

Enter the OpenAI credential only in the user's interactive terminal:

```bash
.venv/bin/python -m scripts.configure_openai
```

This helper stores it outside the repository with0600permissions and does not echo input. Subsequent commands use `python -m scripts.with_openai_key -- COMMAND` to pass it through the process environment. Keys never belong in source, result files, command arguments or chat. Full semantic routing requires the original GPT-4o-mini API; an explicit component branch is not substituted for it.

Follow-up evidence checks:

```bash
.venv/bin/python -m scripts.validate_completion_followup
.venv/bin/python -m scripts.refresh_completion_audit
.venv/bin/python -m scripts.reports
```

A running or queued job is not a completed experiment. Refresh the final source snapshot, artifact validation and actual visual-review ledger only after the final report/results changes.

## Completed local three-stage follow-up

All three local Beyond DER stages now completed 150 epochs, ten-checkpoint Dev averaging and 183 held-out recording evaluations each. Independent NIST/dscore validation covers all 549 results. This is not the absent original pretrained experiment. Alpha=2 resumed from the saved epoch-83 state using `scripts.finish_beyond_der_local --resume-alpha2`; the interruption and successful continuation retain separate receipts in `results/logs/beyond_der_training_interruption_audit.json`.

The completed controller and postprocessor record their exact commands in `beyond_der_local_workflow_resume_v2_receipt.json` and `beyond_der_postprocessing_workflow_v3_receipt.json`. The postprocessor ran triple-profile failure analysis, paired observations, conditional error tables and ordered-query calibration. Final learning-curve legend refinements preserve byte-identical measured CSVs, with separate execution receipts. The final source snapshot and provenance are captured after these edits; `scripts.verify_delivery` cross-checks them against actual result and visual-review hashes.

API setup can be checked without a generation request:

```bash
.venv/bin/python -m scripts.with_openai_key -- .venv/bin/python -m scripts.check_raise_api
```

This checks authentication and GPT-4o-mini model metadata access, not generation billing/quota. No secret is printed or stored in the result logs.

## Original LibriCSS ASR and NSD-initialized spatial extension

Exact source/asset pins, binding changes, scorer corrections and commands are in [original_asr_followup.md](original_asr_followup.md). Actual executions retain `libricss_original_asr_*_receipt.json`, `spatialnet_original_asr_contract_receipt.json` and `nsd_initialized_spatial_*_receipt.json`. Inference refuses existing output directories; changing only a result filename does not change the protocol. Training callback: `baselines/spatialnet/session0_asr_command.json`. Software fixtures/subsets are rejected by the validation gate.

## Durable RAISE execution

현재 전체 실행 명령, 명시적 의존성 경로, 재개·채점 절차는 [raise_full_workflow.md](raise_full_workflow.md)에 있다. 실제 실행 receipt는 `results/logs/raise_imagine_structured_resume_receipt.json`, 검증은 `results/logs/raise_workflow_validation.json`이다. 전체2,000문항의 추론은 인증 부재로 미실행이다.

API 비용으로 해당 RAISE 경로는 사용자 지시에 따라 보류합니다. 실제 mask 목적함수·공식 MVDR 검증, reference 정렬 재검증, 무손실 캐시 보관의 결과와 명령은 [비API 후속 작업](non_api_followup.md)에 있습니다. 전체 재현 완료를 의미하지 않습니다.

## Development-only count-confidence calibration

See [the full protocol and fresh-output commands](existence_calibration_followup.md). Actual development/fit/evaluate executions and exit codes are in `results/logs/beyond_der_temperature_*_receipt.json`; independent validation is `results/logs/existence_calibration_validation.json`. The paid RAISE API remains user-deferred.

### Original-corpus localization, identity and lexical recovery

Run from the baseline root. The local FUSE mount is needed only for access to the project-acquired MMAR cache after a reboot. RSL inference reads the original archive's declared `test_data` directory; the full-release count follows the final archive checksum. The supervisor restarts registered incomplete jobs and runs scorers only after their prerequisites have completed.

```bash
.venv/bin/python -m scripts.mmar_archive_view mount
.venv/bin/python -m scripts.rsl_release_inventory
.venv/bin/python -m experiments.respeaker_geometry
env JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv-phasecoder/bin/python -m experiments.phasecoder_rsl --first-four
env JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv-phasecoder/bin/python -m experiments.rsl_test_localization --watch
.venv/bin/python -m experiments.replay_utterance_reference
.venv/bin/python -m experiments.replay_verified_words --progress
.venv/bin/python -m scripts.finish_original_corpus_runs
.venv/bin/python -m scripts.publish_measured_results
```

## Verified partial checkpoints and original-corpus transfers

```bash
.venv-gpu/bin/python -m experiments.spatialnet_first_update
.venv-gpu/bin/python -m experiments.spatialnet_native_simulation
.venv/bin/python -m experiments.spatialnet_probe_figure
.venv-gpu/bin/python -m experiments.spatialnet_partial_libricss
.venv-gpu/bin/python -m experiments.mandarin_meeting_transfer --corpus aishell4
.venv/bin/python -m experiments.mandarin_meeting_analysis --corpus aishell4
.venv-gpu/bin/python -m experiments.mandarin_meeting_transfer --corpus alimeeting
.venv/bin/python -m experiments.mandarin_meeting_analysis --corpus alimeeting
.venv-gpu/bin/python -m experiments.ramc_transfer
.venv/bin/python -m experiments.ramc_analysis
.venv-gpu/bin/python -m experiments.ramc_test_repack
.venv/bin/python -m experiments.ramc_analysis --repack
.venv/bin/python -m experiments.replay_channel_quality
.venv/bin/python -m experiments.replay_processing_budget
```

The last policy evaluation checks the full empirical-phase score receipt and all 260 four-microphone feature receipts before scoring. The test-only RAMC redistribution has its own directory and records exactly which test waveform hashes have been independently confirmed at OpenSLR. The larger original archive has a separate completion receipt.

```bash
.venv/bin/python -m experiments.beyond_der_local_nist
.venv-gpu/bin/python -m experiments.spatialnet_partial_libricss --updates 100
```

The latter command uses the first regular training checkpoint. The native weights are frozen independently before the long trainer can replace its periodic resume file.

```bash
.venv-gpu/bin/python -m experiments.mcorec_roster
.venv/bin/python -m scripts.audit_wolf_archives
.venv/bin/python -m experiments.replay_phrase_attribution
```

### Matched temporal context on the original NOTSOFAR arrays

```bash
.venv/bin/python -m scripts.acquire_notsofar_long_context
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv-gpu/bin/python -m experiments.mca_context
.venv/bin/python -m experiments.replay_target_angles
.venv-gpu/bin/python -m experiments.ramc_test_repack
.venv/bin/python -m experiments.ramc_analysis --repack
```

The first command selects six previously unused validation shards. Both contexts score the same central source samples. Acoustic recovery uses the direct/early microphone image for each target. The RAMC commands independently process all 43 official test IDs from the hash-pinned test redistribution. Direct publisher-archive identity is reported separately for each matched file.


### Confidence-selected original ASR and candidate attribution

```bash
.venv-gpu/bin/python -m experiments.spatialnet_selective_asr prepare
.venv-gpu/bin/python -m experiments.spatialnet_selective_asr run
.venv/bin/python -m experiments.spatialnet_selective_scoring
.venv/bin/python -m experiments.spatialnet_selective_figure
.venv/bin/python -m experiments.replay_proposed_phrases
```

The selective ASR driver writes each cold timing to a fresh directory. The stored development plan contains all 54 source-disjoint inputs and the threshold. The reference text enters the separate scoring command. The LibriReplay diagnostic enumerates all decoded candidates and checks reference support after recording the prediction-only duplication flag.

```bash
.venv-gpu/bin/python -m experiments.dihard_publisher_sample infer
.venv/bin/python -m experiments.dihard_publisher_sample score
```

The driver verifies the publicly linked DIHARD III evaluation audio, RTTM and speech labels before scoring. It uses a local full-waveform UEM for this one catalog example.

### Matched physical steering under a compute budget

```bash
.venv-gpu/bin/python -m experiments.replay_geometric_full
.venv/bin/python -m experiments.replay_patse_scoring --geometry
.venv/bin/python -m experiments.replay_steering_choice --ready
.venv/bin/python -m experiments.replay_matched_actions --cohort whole
.venv/bin/python -m experiments.replay_word_bounds --cohort whole
.venv/bin/python -m scripts.publish_measured_results
```

The comparison requires all four physical recordings per source dialogue in each registered overlap bracket. Both steering methods and the raw control use the same source texts and audio hashes. The recording-level oracle can retain raw, or pay for exactly one of two actions. Each decision and rounded cost is available in the per-bracket results. The strict utterance ledger also retains boundary-ambiguous cases.

### Intermediate SpatialNet on the full LibriCSS test partition

```bash
.venv-gpu/bin/python -m experiments.spatialnet_partial_cohort
.venv/bin/python -m experiments.spatialnet_partial_analysis
.venv/bin/python -m scripts.maintain_partial_cohorts
```

The evaluation uses the retained 1,000-update optimizer snapshot and its strict model-only state. All 54 original first utterances form the first group. Each subsequent group contains the remaining utterances of exactly one released recording. The raw comparator, speaker-activity initializer, per-source reuse flags and development decoder choices are frozen. The CPU/GPU partial cohort and the full training workflow have separate output directories and evaluations.

```bash
.venv-gpu/bin/python -m scripts.freeze_spatialnet_partial
.venv/bin/python -m scripts.run_matched_extractor_workflow
```

The first command independently checks all retained 1,000-update inference tensors against the native optimizer snapshot. The second runs ten full ArrayDPS samples when the registered LibriReplay geometric ASR job releases the shared GPU. It grades all methods against exactly aligned publisher source images. Its state and retry logs are under `results/logs/notsofar_matched_extractors_workflow/`.


### Original trained SpatialNet demonstration outputs

```bash
.venv/bin/python -m scripts.fetch_spatialnet_author_audio
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.spatialnet_author_demos prepare
test -f results/metrics/spatialnet_author_demos/decoding_complete.json || OMP_NUM_THREADS=2 .venv-gpu/bin/python -m experiments.spatialnet_author_demos infer
.venv/bin/python -m experiments.spatialnet_author_demo_scores
.venv/bin/python -m experiments.spatialnet_author_attribution
.venv/bin/python -m experiments.spatialnet_author_reverb
```

The acquisition uses the live page inventory and verifies WAV headers and hashes. The first experiment matches uncompressed waveforms before loading transcripts for scoring. The second uses the SRMR authors' open MATLAB implementation in the local GNU Octave environment. The original organizer fixture sheet contains 8 kHz files. Their 16 kHz conversion and the observed scorer discrepancies are retained, with the 16 kHz demo inputs used at their native rate.

The completed inference ledger and model/audio digests are checked by `.venv/bin/python -m scripts.validate_measured_recovery`. The original fixture spreadsheet reader is `xlrd==2.0.2`.

### Speaker and transcript consistency of recovered streams

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 /home/yereum/proj/multi-speaker/motivation_exp/.venv/bin/python -m experiments.spatialnet_demo_verification
.venv/bin/python -m experiments.spatialnet_demo_verification_scores
.venv/bin/python -m experiments.spatialnet_transcript_consistency
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 /home/yereum/proj/multi-speaker/motivation_exp/.venv/bin/python -m experiments.spatialnet_corpus_voice_choice
.venv/bin/python -m experiments.spatialnet_corpus_voice_scoring
```

The speaker encoder uses the locally verified public SpeechBrain model at revision `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286`. Python, PyTorch, SpeechBrain, model files and all acoustic selection decisions are recorded. The current-mixture comparison requires no speaker name. Prior-voice experiments explicitly supply the target identity. For the full test pass, only development enrollment source IDs absent from the entire test set are eligible. At 1,000 updates every rendered float32 stream must match the actual decoder-input PCM hash before any speaker result can be scored.

### Time-constrained recognition on NOTSOFAR meetings

```bash
.venv/bin/python -m scripts.acquire_libricss_asr
.venv-gpu/bin/python -m experiments.notsofar_timed_asr --split dev
.venv/bin/python -m experiments.notsofar_word_attribution --split dev
.venv/bin/python -m experiments.notsofar_original_word_scorer --split dev
.venv/bin/python -m scripts.finish_notsofar_timed_asr
.venv/bin/python -m experiments.notsofar_original_word_scorer --split test --watch
.venv/bin/python -m experiments.notsofar_word_failure
```

The first command initializes the released Kaldi and BLSTM assets in transient memory when needed. The time-constrained evaluation decodes whole recordings on a fixed 12 s clock, aligns the actual best path to 10 ms Kaldi frames and requires exact agreement with the original decoder words. Word-level timestamps come from the released NOTSOFAR reference. Three test lexical turns have no published word timing. The organizer scorer separately uses all original turn text and timing. The two scoring conventions and the raw single-stream control share the same ASR outputs. The per-meeting compressed ledgers keep word edits and time-stamped insertions.

### Full official archive identity

```bash
.venv/bin/python -m experiments.ramc_archive_identity
.venv/bin/python -m scripts.tabulate_task_performance
.venv/bin/python -m scripts.publish_measured_results
```

The independent archive pass checks every test-only Mandarin waveform and transcript against actual decompressed official members, using ordered validated byte ranges from the OpenSLR-listed mirrors. Original bytes, gzip verification and member hashes have a separate final receipt. Directory counts during acquisition are provisional. Performance rows with empty compute fields have no compatible measurement for that condition.

## 2026-11-22 커널 패닉 이후 직렬 실행

기본 실행 명령은 `systemctl --user enable --now "$PWD/configs/systemd/multispeaker-baselines.service"`이다. 현재 단계·시도·종료 코드는 `results/logs/serial_experiments/state.json`, 자원 표본은 같은 디렉터리의 `telemetry.jsonl`에 있다. 각 단계의 정확한 Python 인터프리터·모듈·인자·필수 영수증은 `configs/serial_experiments.json`에 기록한다. 앞 절에 남겨 둔 동시 실행 감독 명령의 기본 진입점도 직렬 서비스에 연결된다. [재부팅 증거 및 운영 한도](host_recovery.md)

### Original CHiME-8 Task 2 device roster and paired diarization

The bounded service executes the following stages in order. The first validates original waveforms against the publisher. The second preserves every model/device output, per-turn ledger and independent NIST score. The third pairs the same reference turns across devices.

```bash
.venv/bin/python -m scripts.notsofar_challenge_roster
.venv-gpu/bin/python -m experiments.notsofar_challenge_diarizers
.venv/bin/python -m experiments.notsofar_challenge_device_scores
```

The native continuous ASR comparison uses the organizer's `asr/asr.py` and `configs/inference/inference_v1.yaml` against each unchanged channel-zero input. These files specify Large-v3 and word timing. The organizer's requirements point to the Whisper repository without a commit. For this reconstruction the September 2024 release is pinned to `25639fc17ddc013d56c594bfbf7644f2185fad84`. The input, original-model SHA, dependency versions, model cache lifetime, per-word timestamps and scorer inputs have separate receipts. The local EEND comparison uses reference-channel ASR and both official arrays. MCA's trained multichannel separator is still required to score the original MCA system.

```bash
git clone --branch v20240930 --depth 1 https://github.com/openai/whisper.git vendor/whisper
.venv-gpu/bin/python -m pip install --no-deps --target .runtime/native_whisper tiktoken==0.7.0 more-itertools==10.5.0
.venv/bin/python -m scripts.notsofar_whisper_asset
.venv-gpu/bin/python -m experiments.notsofar_native_whisper --split dev
.venv/bin/python -m experiments.notsofar_native_whisper_scores --split dev
.venv-gpu/bin/python -m experiments.notsofar_native_whisper --split test
.venv/bin/python -m experiments.notsofar_native_whisper_scores --split test
```

## Original NOTSOFAR devices, predicted identities and continuous ASR

The following commands use the data and checkpoints listed in their native protocol files. The user services stage the pinned Whisper weight and serialize GPU work. Run a manual GPU reproduction in place of its scheduled stage to preserve the host memory budget.

```bash
.venv/bin/python -m scripts.notsofar_challenge_roster
.venv-gpu/bin/python -m experiments.notsofar_challenge_diarizers
.venv/bin/python -m experiments.notsofar_challenge_device_scores
.venv/bin/python -m experiments.notsofar_device_identity
.venv-gpu/bin/python -m experiments.notsofar_native_whisper --split dev
.venv/bin/python -m experiments.notsofar_native_whisper_scores --split dev
.venv-gpu/bin/python -m experiments.notsofar_native_whisper --split test --first-pair
.venv/bin/python -m experiments.notsofar_native_whisper_scores --split test --first-pair
.venv-gpu/bin/python -m experiments.notsofar_precursor --parity
.venv-gpu/bin/python -m experiments.notsofar_precursor --split dev
.venv/bin/python -m experiments.notsofar_precursor_scores --split dev
.venv-gpu/bin/python -m experiments.notsofar_precursor --split test --first-pair
.venv/bin/python -m experiments.notsofar_precursor_scores --split test --first-pair
.venv/bin/python -m experiments.notsofar_precursor_spatial --split dev
.venv/bin/python -m experiments.notsofar_precursor_spatial --split test --first-pair
```

The test-pair prefix comprises two different physical arrays from one meeting. Omitting `--first-pair` selects all 160 assigned arrays after a complete development run. The spatial worker verifies seven interleaved PCM channels against each original channel sample, uses the cited 90 s/45 s WPE and cACGMM computation and stores the exact sample clock and raw posterior hashes for each window. A result enters either PDF after its scored receipt exists. [Native recognizer](../results/metrics/notsofar_native_whisper/) · [SC and NSD on the same microphones](../results/metrics/notsofar_challenge_sc_nsd/) · [Full-timeline identity matching](../results/metrics/notsofar_device_identity/)

The original Whisper September 2024 Triton median kernel assigns a JIT source attribute that the installed runtime disallows. The wrapper translates this specific exception into the one that selects upstream’s native PyTorch median implementation. Word alignment heads, timing and original raw outputs remain in the run records. The failed pre-fix development attempt is preserved. [Traceback and original registration](../results/logs/host_incident_20261122/whisper_triton_dev_attempt/)

## Reconstructed MCA teacher and recording-specific KD

```bash
.venv/bin/python -m experiments.mca_teacher_corpus --first
.venv/bin/python -m experiments.mca_teacher_corpus
.venv-gpu/bin/python -m experiments.mca_reconstructed_teacher --first
.venv-gpu/bin/python -m experiments.mca_reconstructed_teacher
.venv-gpu/bin/python -m experiments.mca_local_kd_workflow --split dev --first
.venv-gpu/bin/python -m experiments.mca_local_kd_workflow --split test --first
```

Omit `--first` for all six LibriCSS development recordings or all 54 test recordings. The teacher uses the registered NOTSOFAR training cohort and the held-out development BCE. Each student sees only that recording's estimated adaptation corpus. Reports publish training and scoring separately. [Teacher manifest and learning curves](../results/metrics/mca_reconstructed_teacher/) · [Native epoch and inference outputs](../results/metrics/mca_five_epoch_local_teacher/)
# Recovered full-source SpatialNet Large and physical NSD channel fusion

The Large eight-update comparison used the same registered LibriSpeech source pool, seven channels and seed as Small. Both intermediate checkpoints were evaluated on 54 previously examined LibriCSS utterances with the original Kaldi recognizer. The full-training, averaging and validation commands below document a deferred local 100-epoch experiment. The authors' LibriCSS stopping epoch is unknown. The active workflow evaluates the saved Small checkpoints at 1,000 and 2,100 updates on the complete development session. [Training-time audit](training_time_audit_ko.md) · [Current job definitions](../configs/serial_experiments.json)

```bash
.venv-gpu/bin/python -u -m experiments.spatialnet_large_source first-eight
.venv-gpu/bin/python -u -m experiments.spatialnet_large_source evaluation
.venv-gpu/bin/python -u -m experiments.spatialnet_large_source full
.venv-gpu/bin/python -u -m baselines.spatialnet.validate_asr --checkpoint results/metrics/spatialnet_large_full_source/averaged.pt --output results/metrics/spatialnet_large_full_source/validation_averaged.json --selection-policy corrected_dev_min --asr-device cpu
.venv-gpu/bin/python -u -m experiments.spatialnet_trained_original_asr --training-run results/metrics/spatialnet_large_full_source --development results/metrics/spatialnet_large_full_source/validation_averaged.json --output results/metrics/spatialnet_large_full_source/test_original_ASR
.venv-gpu/bin/python -u -m experiments.notsofar_channel_fusion --split dev
.venv/bin/python -m experiments.notsofar_channel_fusion_figure dev/scores
.venv-gpu/bin/python -u -m experiments.notsofar_channel_fusion --split test --first-pair
.venv/bin/python -m experiments.notsofar_channel_fusion_figure test/scores_first_pair
.venv-gpu/bin/python -u -m experiments.notsofar_channel_fusion --split test
.venv/bin/python -m experiments.notsofar_channel_fusion_figure test/scores
```

For the NOTSOFAR ablation, one estimated microphone-zero spectral-clustering prior fixes the speaker slots. Each microphone supplies its actual native filterbanks and speaker i-vectors. The arithmetic mean over all channels follows Fig. 1(d) of MCA-DCF-DS. The 1-, 2- and 4-microphone interventions use the index sets in `configs/notsofar_channel_fusion.json`. All actions share the original Whisper word sequence and organizer scorer. The seven-channel WPE/cACGMM experiment has a separate implementation and results.

The following sequence uses the physical NOTSOFAR arrays to generate recording-specific adaptation data. Replace `--split dev` with `--split test --first-pair` or `--split test` for the corresponding registered cohorts. Figure cohort arguments are `dev/scores`, `test/scores_first_pair` and `test/scores`.

```bash
.venv/bin/python -u -m experiments.notsofar_adaptation_synthesis --split dev
.venv/bin/python -m experiments.notsofar_adaptation_support dev/scores
.venv-gpu/bin/python -u -m experiments.notsofar_device_kd --split dev
```

### Paired native NOTSOFAR activity and reference-word recovery

```bash
.venv/bin/python -m experiments.notsofar_native_actions dev/scores
.venv/bin/python -m experiments.notsofar_native_actions_figure dev/scores
.venv/bin/python -m experiments.notsofar_native_actions test/scores_first_pair
.venv/bin/python -m experiments.notsofar_native_actions_figure test/scores_first_pair
```

Use `test/scores` for the full official device roster. The fixed action is selected on development. Each stage verifies the same reference-channel transcript, original speaker assignment, input coverage and organizer-device roster. The per-turn ledger retains reference-token deletions and substitutions. Insertions remain in their own timestamped file. The unrestricted per-turn oracle uses evaluation labels. Source devices ineligible for native training are reported with their reason.

The six completed diarization corpora have a verified offline archive with a read-only service. To restore individual regular files when space permits, run `python3 -m scripts.compact_diarization_predictions restore`. [Placement and size](../results/prediction_archive/placement.json)

### Complete-meeting EDA transfer and newly recognized MC outputs

```bash
.venv-gpu/bin/python -m experiments.beyond_der_ami_eda available_pair
.venv-gpu/bin/python -m experiments.beyond_der_ami_eda all
.venv-gpu/bin/python -m experiments.notsofar_adapted_separation dev/scores
.venv-gpu/bin/python -m experiments.notsofar_adapted_separation test/scores_first_pair
```

The AMI integration cohort selects meetings having an original microphone on local disk and verifies both published inputs against the earlier TA experiment. Full AMI uses the original 16-meeting roster. All conditions share the unchanged local 150-epoch EDA checkpoint. The NOTSOFAR experiment instead reads whole synchronized seven-channel recordings. It feeds adapted NSD probabilities to the 3-second local MC checkpoint and applies the cited seven-channel beamformer, then recognizes each estimated speaker stream with the organizer's original Large-v3 settings. The program verifies the raw microphone round trip on every processed window and stores timestamps, true input checksums, recognized tokens, unaligned insertions, compute times and independently calculated organizer scores. Use `test/scores` for the complete target roster after its upstream adaptation receipts exist. [Separation settings](../configs/notsofar_adapted_separation.json)

The following commands reproduce joint training and the separation-to-recognition comparison. The serial service schedules the GPU tasks under the documented memory limits. The 12.8 s source contexts supply enrollment and 8 s NSD input around each 3 s MC training core.

```bash
.venv/bin/python -m scripts.acquire_mca_joint_context
.venv/bin/python -m experiments.mca_joint_features
.venv-gpu/bin/python -m experiments.mca_joint_original_crops
.venv-gpu/bin/python -m experiments.mca_joint_source_eval
.venv-gpu/bin/python -m experiments.notsofar_joint_checkpoint dev/scores
.venv-gpu/bin/python -m experiments.notsofar_joint_checkpoint test/scores_first_pair
.venv/bin/python -m scripts.mca_simulation_inventory
```

For both `dev/scores` and `test/scores_first_pair`, run the following after the separately scored six-update branch. Fit the acoustic model on development before evaluating the test recording.

```bash
.venv/bin/python -m experiments.notsofar_separation_damage dev/scores
.venv/bin/python -m experiments.notsofar_separated_case dev/scores
.venv/bin/python -m experiments.notsofar_word_consistency dev/scores
.venv/bin/python -m experiments.notsofar_available_streams dev/scores
```

The final command keeps the frozen development fit and permits a silent competing output when another competitor is audible. It verifies exact agreement on every previously scored probability. Supplying the test cohort evaluates a single held-out meeting recorded by two devices. The primary and sensitivity denominators and all exclusions are stored separately.

The source roster can be reconstructed without transferring 5.27 TB of waveform archives. The external near-field corpus and official simulation inventory have separate provenance. To reproduce the long-context joint comparison and the independent wearer analysis, run from the project root after the three-second joint feature stage.

```bash
.venv/bin/python -m scripts.mca_simulation_inventory
.venv/bin/python -m scripts.notsofar_close_talk_sources --cohorts
.venv-gpu/bin/python -m experiments.mca_joint_long_context
.venv-gpu/bin/python -m experiments.mca_joint_long_source_eval
.venv/bin/python -m experiments.notsofar_wearer_reference dev/scores
.venv/bin/python -m experiments.notsofar_wearer_reference test/scores_first_pair
.venv/bin/python -m experiments.notsofar_joint_checkpoint_figure dev/scores
.venv/bin/python -m experiments.notsofar_joint_checkpoint_figure test/scores_first_pair
```

For the additional training simulation, the original dependency URL in JSALT returns 404. The preserv­ing fork includes Marvin Ritter’s original C++/Cython revision in its Git history. The local build selects that author commit. The near-field schedule uses the USTC CHiME room and speech dynamics configuration, all eligible single-speaker regions of the original NOTSOFAR training transcripts and a separate verified-waveform renderer.

```bash
.venv/bin/python -m scripts.build_jsalt_rir
.venv/bin/python -m scripts.notsofar_close_talk_sources
.venv/bin/python -m scripts.notsofar_nf_schedule
.venv/bin/python -m scripts.notsofar_nf_audio
.venv/bin/python -m experiments.mca_near_field_render
.venv/bin/python -m experiments.mca_near_field_render --all
```

The schedule stores integer sample offsets per source. A room receives a waveform receipt only after the original mixer has produced and verified the seven-channel mixture and every speaker’s early image. Repeated training sources are expected. The author manifest for NF-Sim was unavailable. The first room retains PCM files, original parameters and the command transcript. With `--all`, later rooms retain hashes so that each room can be regenerated without permanently storing the entire waveform corpus. [USTC training script](https://github.com/rywang99/jsalt2020_simulate_modified) · [Preserved native RIR source](https://github.com/ty274/rir-generator/tree/a08df33971508d525fe706b94cce457c5fff747c)

## Training time, fixed speaker identity and the complete RSL release

```bash
.venv/bin/python -m experiments.spatialnet_training_timing
.venv/bin/python -m experiments.mca_adaptation_time
.venv/bin/python -m experiments.notsofar_fixed_word_identity
.venv/bin/python -m experiments.rsl_colab_decoder first60
```

The RSL worker starts native inference after the original compressed byte count and publisher MD5 agree. It verifies one original RIFF, the two JAX output archives, and the shared frame ledger for each test recording. A second evaluation replays one utterance recorded at 144 physical positions. Native output timestamps, coordinates and waveform order stay fixed.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_multi_thread_eigen=false .venv/bin/python -m scripts.rsl_completed_study native gain positions
.venv/bin/python -m experiments.rsl_colab_decoder whole
.venv/bin/python -m experiments.rsl_physical_conditions
```

The following commands reproduce the activity scoring on all 160 official NOTSOFAR test devices and the cross-array Oracle. The first command reads the original spectral-clustering and NSD stage outputs. The second uses each reference turn once, anchors evaluation to Plaza and links Rockfall speaker identities through prediction overlap. Both commands validate the measurements they read.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m experiments.notsofar_initializer_full
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m experiments.notsofar_sc_array_oracle
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m experiments.notsofar_nsd_support
.venv/bin/python -m scripts.guarded_publication publication_sc_array_oracle results/recovery_oracle/notsofar_sc_array/summary.json
```

To reproduce the native adaptation timers and the original LibriCSS development ASR evaluation for intermediate SpatialNet weights, run these from the project root. The development evaluator uses CPU separation and decoding, one frozen language-model setting, the two native speaker streams and all 544 original utterances. Each batch has its own receipt.

```bash
.venv/bin/python -m experiments.notsofar_adaptation_time
.venv/bin/python -m experiments.notsofar_adaptation_time --full
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 .venv-gpu/bin/python -m experiments.spatialnet_intermediate_dev 2100
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 .venv-gpu/bin/python -m experiments.spatialnet_intermediate_dev 1000
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 .venv-gpu/bin/python -m scripts.verify_spatialnet_dev_replay
```

The full timing command consumes the summary of actual training windows produced by the complete NOTSOFAR device synthesis run.

The RSL microphone ablation preserves original channel order and uses the registered raw input level and activity frames. Its first pass verifies all four full-array model outputs and records the released positional encoder’s singleton failure on real speech. It then scores the six pairs, four triplets and full array. The complete summary requires every recording.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_multi_thread_eigen=false .venv-phasecoder/bin/python -m experiments.rsl_channel_subsets --first
.venv/bin/python -m experiments.rsl_channel_subset_scores --first
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_multi_thread_eigen=false .venv-phasecoder/bin/python -m experiments.rsl_channel_subsets
.venv/bin/python -m experiments.rsl_channel_subset_scores
```

The device-level inference projection uses measured duration on the official full roster and separate timings from the first paired test recording. The confidence study compares the original RSL heads directly. The operation profile uses XLA compilation and synchronized CPU forwards.

```bash
.venv/bin/python -m experiments.notsofar_stage_time
.venv/bin/python -m experiments.rsl_confidence_verification
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_multi_thread_eigen=false .venv-phasecoder/bin/python -m experiments.rsl_subset_compute
```

The common-gain follow-up uses the original four-channel recording gain for each of the four triplets. Run native inference in the JAX environment and score the saved arrays in the evaluation environment.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_multi_thread_eigen=false .venv-phasecoder/bin/python -m experiments.rsl_gain_channel_interaction
.venv/bin/python -m experiments.rsl_gain_channel_interaction --score
```

## Publisher-verified RAMC and first original-scale SpatialNet epoch

```bash
.venv/bin/python -u -m experiments.ramc_archive_identity
.venv-gpu/bin/python -u -m experiments.ramc_eda_inference
.venv/bin/python -m experiments.ramc_reference_counts ta
.venv/bin/python -m experiments.ramc_reference_counts eda
.venv/bin/python -m experiments.notsofar_asr_timing 10
```

RAMC EDA explicitly ran on CPU with the Kaldi filterbank implementation in the PyTorch/torchaudio environment. The RTF command uses twenty completed physical arrays from ten meetings. Its separate 80-meeting mode requires all 160 stored ASR receipts.

The registered single-GPU job `spatialnet_first_original_epoch` resumes the existing Small optimizer with `--stop-after-update 10001` and the original supervision and batch order. Epoch 1 at 10,000 updates is validated with original session0 ASR before that stop. The earlier 100-epoch full-run commands remain deferred. [Actual job arguments and native output requirements](../configs/serial_experiments.json)
