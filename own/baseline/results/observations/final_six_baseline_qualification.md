# Six-baseline qualification for local multi-speaker comparisons

Two frozen systems support primary comparisons. Three additional systems support narrower, task-matched experiments. The local Beyond DER training remains a limited reproduction. The unit of comparison, ground-truth inputs and checkpoint are specified below.

| Model | Role | Arch. | Weights | E2E | Metrics | Repeat |
| --- | --- | --- | --- | --- | --- | --- |
| SpatialNet-Small | A | PASS | PASS | PASS | PASS | PASS |
| MCA-DCF-DS | A | PARTIAL | PASS | PASS | PASS | PASS |
| PATSE | B | PARTIAL | PASS | PASS | PASS | PASS |
| Beyond DER, local TA | C | PARTIAL | PARTIAL | PASS | PASS | PASS |
| PhaseCoder | B | PASS | PASS | PASS | PARTIAL | PASS |
| ArrayDPS | B | PARTIAL | PASS | PASS | PASS | PASS |

PASS applies to the stated comparison and released or locally trained artifact. Quantitative PASS means a valid measurement with named supervision and denominator. PARTIAL records a material restriction. BLOCKED is used for a specific unavailable measurement, such as calibrated elevation error. The weights column separately assesses fitness for the stated task.

[final_six_baseline_qualification.csv](../../results/tables/final_six_baseline_qualification.csv) · [final_six_axis_evidence.csv](../../results/tables/final_six_axis_evidence.csv) · [main_freeze.json](../../results/metrics/four_model_validation/main_freeze.json) · [independent_rescore.json](../../results/metrics/four_model_validation/independent_rescore.json)

## Frozen main systems

SpatialNet-Small. 4,479 utterances across nine test parents. Raw 26.45%; 10k energy 22.38%; transcript oracle 20.50%. Official narrow-/cross-band architecture and local supervised Small training. One epoch, no ten-epoch checkpoint average. Task-specific room and diffuse-transition settings were unpublished. Local stream stitching and maximum-energy selection with release boundaries.

MCA-DCF-DS (local MC branch). Four additional independent meetings, 5,194 words. Pooled tcpWER 37.79% raw, 29.21% separated. Locally supervised four-speaker plus noise separator. Reference-channel NSD, predecessor SC initialization. No independent author RTM teacher, all-channel NSD posterior fusion or final per-session adaptation in this scored branch.

The 10,000-update SpatialNet primary result uses an energy-based stream choice. The 20.50% transcript-selected test WER is an oracle. The local MCA study shares estimated RTTM intervals, the physical array, Whisper Large-v3 and the scorer across the two arms.

[scores.json](../../results/metrics/paper_qualification/spatialnet/test/scores.json) · [scores.json](../../results/metrics/paper_qualification/mca/scores.json) · [paper_baseline_qualification.csv](../../results/tables/paper_baseline_qualification.csv)

## PATSE target extraction

The local TIGER-initialized model applies MCFF, all ordered microphone-pair IPD and DOA phase similarity, band-wise attention, FiLM and a single-target complex mask. The supervision pairs each 60 s mixture with its reverberant target image at microphone zero, the renderer direction and an activity mask including the finite RIR tail. Speech/noise checksums and a common gain preserve the scale and clock. Eqs. 12–14 use alpha 0.005 and Adam at 0.0005.

The optimizer resumed at update 2,152. All 18 new training rooms and 513 updates took 9.6 measured minutes including room preparation and optimization. Six disjoint development rooms determined selection. Loss at 0, 6, 12 and 18 extra rooms was -2.985, -3.161, -3.136, -3.048. The first block won at 2,323 updates, after 77 cumulative training rooms. Two subsequent blocks failed to improve development loss.

| Speakers | Rooms / targets | SI-SDR, raw / output (dB) | Gain [95% room interval] (dB) | eSTOI raw / output | Target hits |
| --- | --- | --- | --- | --- | --- |
| 1 | 6 / 6 | 9.30 / 7.96 | -1.34 [-5.44, +2.17] | 0.835 / 0.781 | 6/6 |
| 2 | 6 / 12 | -1.58 / 4.16 | +5.75 [+4.33, +7.25] | 0.531 / 0.609 | 12/12 |
| 3 | 6 / 18 | -3.67 / 3.21 | +6.88 [+5.67, +8.04] | 0.398 / 0.522 | 18/18 |

All two- and three-source outputs were assigned by the input DOA before inference. Each was closest to its requested source by SI-SDR. The single-source identity check is trivial. Its observed loss in SI-SDR and intelligibility is material. Six single-source controls reuse the two-speaker room geometries. The twelve multi-speaker rooms contain nine distinct test speakers. Their speakers, source utterance checksums and DNS assets were withheld from this local training and validation. An upstream TIGER pretraining speaker overlap cannot be excluded.

At fixed oracle target times and DOAs, the earliest complete event for each of 30 target instances yielded 1089 reference words in 12 rooms. Raw and extracted target WERs were 69.42% and 14.05%. I/D/S were 116/106/534 and 15/32/106 with the same English Whisper Large-v3-turbo, CPU int8 and beam size five. This measures target transcription on prepared simulated segments.

The independent recorded LOCATA weights comparison used fixed microphone order, measured direction, and the earlier per-source delay for all 39 evaluation targets in 13 recordings. Mean eSTOI was 0.183 raw, 0.252 at room 71 and 0.245 at the selected room 77. The paired gain over raw was +0.062 [+0.048, +0.076]. The selected model scored -0.007 against room 71. Preserve both weights and report the development-selected model. The paper describes a 50 h simulated training set and 6 h of validation. Local optimization exposed 89 distinct one-minute training rooms in total. The official number of passes, exact decoder widths, training order, silence segmentation and stitching implementation remain unconfirmed. The inspected demo repository contained 16 WAVs, HTML and one image.

[selected.json](../../results/metrics/four_model_validation/patse/selected.json) · [supervision.json](../../results/metrics/four_model_validation/patse/supervision.json) · [plan.json](../../results/metrics/four_model_validation/patse/plan.json) · [targets.jsonl](../../results/metrics/four_model_validation/patse/targets.jsonl) · [asr_rows.json](../../results/metrics/four_model_validation/patse/transfer/asr_rows.json) · [locata_targets.csv](../../results/metrics/four_model_validation/patse/transfer/locata_targets.csv) · [patse_demo_repository.json](../../results/metrics/four_model_validation/patse_demo_repository.json) · [patse.md](../../docs/specs/patse.md)

## Beyond DER diagnosis

The implementation uses a six-block 256-wide Conformer, four attention heads, a 1024-wide feed-forward layer, conditioned Transformer queries or an LSTM EDA, and nine attractor slots. Eqs. 2–9 cover attractor normalization, Hungarian activity matching, first-stop counting, existence-gated BCE, empty-slot regularization, the 0.5 hybrid weight and per-speaker active/silent balance. The gate operates only during training. The per-recording matching domain and Kaldi frontend are local implementation choices.

| Profile | N | DER | Miss | FA | Conf. | JER | Count MAE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Decoupled, historical NOTSOFAR | 129 | 67.83% | 16.79% | 16.16% | 34.88% | 79.47% | 1.52 |
| Hybrid, historical NOTSOFAR | 129 | 73.94% | 12.94% | 23.00% | 37.99% | 81.73% | 3.35 |
| Decoupled, LOCATA eval | 26 | 55.19% | 21.81% | 28.19% | 5.19% | 42.57% | 3.04 |
| Hybrid, LOCATA eval | 26 | 77.16% | 57.39% | 18.22% | 1.55% | 69.66% | 3.46 |

Interval DER pools speaker-seconds, includes overlap, and uses zero collar and one assignment per meeting. JER averages over reference speakers. Count MAE uses the existence head before activity pruning. The previously examined NOTSOFAR release test has 129 meetings and 29,777 annotated turns. The frozen original and hybrid configurations also ran on all 26 previously unused LOCATA task1/2 evaluation recordings with source-specific native array VAD. LOCATA is a short static-array transfer condition.

The original decoupled raw posterior cache reproduced archived DER within 1.1e-16. The largest duration residual was 2.625 ms. At 0.5 on this model, miss was 93.53% and DER 95.35%. Development calibration to 0.25 lowered miss to 16.79% but left 34.88% confusion. Allowing a fresh ground-truth assignment every five seconds lowers confusion to 7.97% at the same activity decisions. This diagnoses the cost of sustaining speaker identity. The 5 s assignment is unavailable at inference.

On the same 129 sessions the decoupled model always estimated six speakers, and the hybrid always estimated eight. Annotated test counts span three through seven. All 36 development meetings had five through seven speakers. In the 24 archived waveform/timeline views the native threshold frequently suppressed all tracks. In MTG_32333 the calibrated output covers both alternating reference voices with one long identity. MTG_32021 also illustrates the loss of a concurrent reference voice. These outcomes coexist with correct clock and permutation checks.

The LSTM EDA control also has an independently trained local 150-epoch checkpoint and archived full-session inference. At its native threshold it yielded 83.35% DER over 129 NOTSOFAR meetings. The proposed speaker-weighted hybrid and the averaging diagnosis above use Transformer attractors.

[metrics.jsonl](../../results/metrics/beyond_der_local/eda_baseline/notsofar/metrics.jsonl) · [train_eda_baseline_config.json](../../baselines/beyond_der/train_eda_baseline_config.json)

The actual speaker-weighted alpha=2 hybrid used a separately trained alpha=1 initialization and its own 150-epoch run. Dev selected 0.475 for activity with existence fixed at 0.5. Its historical NOTSOFAR DER increased from 70.44% at the native 0.5 activity threshold to 73.94% at the Dev choice. The native result and the frozen Dev result are both retained.

A numerical defect in the training-only gate caused infinite float32 gradients at simultaneous logits of 100 and zero gradients at 120. Computing the log complement stably gives the expected silent-cell gradient 1/6 and existence gradient 1/3 in the balanced alpha=2 regression up to logits of 1,000. Existing weights were scored through their original inference graph. This stress case does not establish the cause of the real-session errors.

| Hybrid checkpoint diagnostic | Native Dev DER | Best Dev DER | Activity threshold | First-stop counts (count: meetings) |
| --- | --- | --- | --- | --- |
| native_average | 71.57% | 71.37% | 0.475 | {'8': 26, '7': 2, '6': 2, '5': 6} |
| best_single | 71.92% | 71.92% | 0.5 | {'8': 26, '6': 2, '5': 8} |
| population_bn | 75.75% | 75.75% | 0.5 | {'8': 26, '7': 3, '6': 5, '5': 1, '9': 1} |

For the batch-normalization diagnosis, sixteen running-mean and variance buffers were recalculated sequentially on the original 128 training recordings. All learned parameters were kept fixed. The same 36 Dev recordings selected the activity threshold independently for each profile. The single epoch is the original validation winner before averaging. The recalibrated average did not improve the registered Dev objective. Its test branch was therefore omitted.

Local supervised training used 56 MCoRec and 72 NOTSOFAR training meetings. Logged 150-epoch runtimes for decoupled, alpha=1 and alpha=2 were 0.88 h, 0.91 h, 0.54 h. The original backbone was pretrained on 800,000 mixtures or about 80,000 h, followed by multi-corpus supervision. The existing native pilot has eight pretraining scenes and three optimizer steps. The 128 local training recordings span about 13 h of annotated audio. Neither the author initialization nor the full matched fine-tuning corpus was available. No full-pretraining time estimate can be validated from three pilot steps.

[summary.json](../../results/metrics/four_model_validation/beyond/decoupled/summary.json) · [summary.json](../../results/metrics/four_model_validation/beyond/summary.json) · [dev.json](../../results/metrics/four_model_validation/beyond/averaging/dev.json) · [moments.json](../../results/metrics/four_model_validation/beyond/averaging/moments.json) · [index.json](../../results/figures/beyond_activity_review/index.json) · [beyond_der.md](../../docs/specs/beyond_der.md)

## ArrayDPS official prior

The registered cohort comprises two isolated overlapping transcript pairs per LibriCSS test parent, and one four-second grid excerpt from each of 18 NOTSOFAR test meetings. Complete LibriCSS utterances and NOTSOFAR word midpoints supply references. Both datasets use matched 8 kHz bandwidth, microphones 0/1/2 and the same CPU Whisper Large-v3-turbo settings as the earlier ArrayDPS comparison. cpWER optimizes one speaker permutation per excerpt at scoring. It imposes no cross-excerpt identity constraint. Reference text and permutation never select a separated stream.

| Dataset / action | Words | cpWER | I / D / S | Separator RTF | Warm total RTF | Sampler GiB |
| --- | --- | --- | --- | --- | --- | --- |
| libricss / raw | 409 | 61.12% | 80/144/26 | 0.00 | 0.42 | 0.00 |
| libricss / oracle | 409 | 85.82% | 93/84/174 | 7.07 | 7.93 | 2.04 |
| libricss / estimated | 409 | 85.82% | 93/84/174 | 7.07 | 7.93 | 2.04 |
| notsofar / raw | 259 | 61.78% | 24/113/23 | 0.00 | 0.59 | 0.00 |
| notsofar / oracle | 259 | 91.89% | 11/134/93 | 10.81 | 11.97 | 1.81 |
| notsofar / estimated | 259 | 91.89% | 11/134/93 | 10.81 | 11.97 | 1.81 |

libricss contributed 18 crops, 9 independent meeting groups and 112.76 seconds. With known count, the change in cpWER over raw was +24.69 percentage points, with paired 95% group-bootstrap interval [+7.99, +41.39]. The acoustic MDL estimator predicted zero/one/two sources in 0/0/18 cases. The entire cohort was selected for reference two-speaker overlap. That selection precludes a population counting-accuracy claim.

notsofar contributed 18 crops, 18 independent meeting groups and 72.00 seconds. With known count, the change in cpWER over raw was +30.12 percentage points, with paired 95% group-bootstrap interval [+15.75, +44.94]. The acoustic MDL estimator predicted zero/one/two sources in 0/0/18 cases. The entire cohort was selected for reference two-speaker overlap. That selection precludes a population counting-accuracy claim.

The non-oracle count uses a three-channel short-time covariance eigenvalue MDL estimate. A zero estimate returns no stream, one passes microphone zero, and two invokes the same deterministic sampler. Identical actions reuse the sampled waveform and charge the full measured cost. Warm processing RTF combines measured sampler preprocessing, sampling, refitting, source-count estimation when needed and ASR. It excludes checkpoint loading, common crop I/O, final disk writes and the shared crop conversion outside the timers. Per-run model load times are retained separately. These are conditional crop comparisons and do not evaluate detection of overlap in a continuous recording.

The published prior and blind FCP/IVA posterior run 400 steps with one fixed sample. Published executable settings use sigma_min 1e-4, churn 5, hop 128 and reference guidance 0.3. Appendix settings are 1e-6, 30, 64 and 1.3. The original five-trial mixture-likelihood comparison is preserved separately. The native real arrays lack aligned isolated microphone images. The five archived simulator crops do provide direct-plus-early target images.

| Native simulator mics | Targets | Raw / output SI-SDR (dB) | Raw / output upstream SDR (dB) | Raw / output waveform SDR (dB) |
| --- | --- | --- | --- | --- |
| 4 | 13 | -4.88 / -4.86 | -4.88 / -4.86 | -5.19 / -0.72 |
| 7 | 13 | -4.88 / -4.92 | -4.88 / -4.92 | -5.19 / -1.21 |

The simulator ledger covers 13 target instances from three scenes. The released SDR utility fits a scale to the reference. Waveform SDR here is the unfiltered, scale-dependent energy ratio. The same SI-SDR assignment is reused for all three metrics.

[protocol.json](../../results/metrics/four_model_validation/arraydps/protocol.json) · [summary.json](../../results/metrics/four_model_validation/arraydps/summary.json) · [aligned_source_summary.json](../../results/metrics/four_model_validation/arraydps/aligned_source_summary.json) · [four_array_paired_intervals.csv](../../results/tables/four_array_paired_intervals.csv) · [arraydps.md](../../docs/specs/arraydps.md)

## PhaseCoder official encoder and localization

The reusable JAX encoder restored all 95 arrays with exact name/shape matching. On 664 complete windows from 26 real LOCATA evaluation recordings, all three probability heads and the 256-dimensional embeddings matched the archived original forward pass. The maximum absolute difference was 0. A direct official notebook-length 4352-sample forward and a different batch partition also agreed within the recorded tolerances. The paper-duration profile uses 4,000 samples at 16 kHz. The input order is measured microphones 0–7 with measured coordinates in metres and synchronous resampling.

With original amplitude and official Colab decoding, 32 of 270 single-active LOCATA frames yielded an angle. Acc@10 including abstention was 0.00%, with 173.88 degree conditional MAE. The distance head gave a physical bin in 3 frames, with 1.77 m conditional MAE. The elevation head returned 18 class probabilities, including 246 no-source predictions. Physical elevation error is BLOCKED pending the trained bin-to-angle convention.

An earlier exploratory LOCATA profile with shared peak gain and a signed bin decoder scored 362/459 speech frames within ten degrees, including multi-source frames with closest-source association. Its denominator, gain and decoder differ from the single-active official-notebook audit. In the separate NOTSOFAR identity transfer, frozen embeddings scored 52.52% against 53.21% for IPD on 12,778 probes across 129 meetings. These identify the scope of the auxiliary feature comparison.

[summary.json](../../results/metrics/four_model_validation/phasecoder/summary.json) · [frames.jsonl](../../results/metrics/four_model_validation/phasecoder/frames.jsonl) · [summary.json](../../results/metrics/phasecoder_locata_transfer/analysis/summary.json) · [summary.json](../../results/metrics/phasecoder_full_probe/summary.json) · [README.md](../../baselines/phasecoder/README.md)

## Reproducing the comparisons

Run from the project root. The shared entry point scripts/four_model_validation.sh has individual stages for the four measured models. Exact prior commands for both frozen main systems, all six checkpoints and the local restrictions appear in the qualification CSV. The inherited Git source and the active environment manifests are archived alongside the delivery receipt. Each per-case ArrayDPS command and native sampler receipt is retained alongside its score. The PATSE source inventory preserves otherwise volatile FLAC and DNS data with SHA-256 checks.

| Stage | Commands after bash scripts/four_model_validation.sh |
| --- | --- |
| PATSE | patse, patse-recorded, patse-asr (sequential) |
| Beyond DER | beyond, beyond-diagnostics, beyond-averaging |
| ArrayDPS | array and array-source-images |
| PhaseCoder | phasecoder |
| Verification | test and report |

[final_six_baseline_qualification.csv](../../results/tables/final_six_baseline_qualification.csv) · [four_model_validation.sh](../../scripts/four_model_validation.sh) · [source_cache.json](../../results/metrics/four_model_validation/patse/source_cache.json) · [four_model_full_tests.log](../../results/logs/four_model_full_tests.log) · [paper_baseline_qualification.md](../../docs/paper_baseline_qualification.md)
