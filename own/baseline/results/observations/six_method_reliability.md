# Reliability of six multi-speaker baselines

Final methods qualification • 23 November 2026 • local Ubuntu / RTX 5080. Each verdict applies to the task and input contract shown. Held-out transfers, author-implementation agreement and original-paper numerical replication carry separate evidence.

| Model | Qualification | Use in a paper |
| --- | --- | --- |
| SpatialNet-Small | VALID LOCAL REPRODUCTION | Main / LibriCSS ASR |
| MCA-DCF-DS (local MC branch) | VALID LOCAL REPRODUCTION | Main / NOTSOFAR tcpWER (local MC branch) |
| PATSE | VALID LOCAL REPRODUCTION | Conditional / target extraction with supplied DOA |
| Beyond DER | LIMITED REPRODUCTION | Diagnostic / counting and identity failure |
| PhaseCoder | VALID LOCAL REPRODUCTION | Component / official embedding and specified localization decoder |
| ArrayDPS | VALID LOCAL REPRODUCTION | Conditional / 400-step excerpt separation, count policy specified |

| Model | Arch. | Weights | E2E | Perf. | Paper |
| --- | --- | --- | --- | --- | --- |
| SpatialNet-Small | PASS | PASS | PASS | PASS | PARTIAL |
| MCA-DCF-DS (local MC branch) | PARTIAL | PASS | PASS | PASS | PARTIAL |
| PATSE | PARTIAL | PASS | PASS | PASS | PARTIAL |
| Beyond DER | PARTIAL | PARTIAL | PASS | PARTIAL | BLOCKED |
| PhaseCoder | PASS | PASS | PASS | PARTIAL | PARTIAL |
| ArrayDPS | PARTIAL | PASS | PASS | PASS | PARTIAL |

PASS indicates quantitative or implementation evidence for the declared scope. PARTIAL identifies an unresolved component or narrower support. BLOCKED in the paper column identifies missing necessary pretraining assets. No model established equivalence to the entire publication. For the frozen main comparisons, SpatialNet-Small achieved 22.38% against 26.45% raw WER over 4,479 utterances of nine held-out LibriCSS parents; the ground-truth stream oracle was 20.50%. The local MCA MC branch achieved 29.21% against 37.79% raw pooled tcpWER on four additional locked NOTSOFAR meetings and 5,194 words.

PATSE with supplied target direction improved mean SI-SDR by 5.75 dB for two speakers and 6.88 dB for three across 30 held-out target requests. It lost 1.34 dB on the six single-speaker controls. Recorded LOCATA eSTOI rose from 0.183 to 0.245 with the stored alignment. Conditions, local training and unpublished architectural choices remain part of its comparison label.

## Speaker counting and whole-meeting identity

The cited 67.83% belongs to the decoupled TA control. It uses a Dev-selected activity threshold of 0.25 and a first-stop threshold of 0.5. All 129 NOTSOFAR test meetings emitted count six. Their reference counts ranged from three to seven. Miss, false alarm and confusion contributed 16.79%, 16.16% and 34.88%. The local speaker-hybrid alpha-two model is a separate checkpoint. Its historical native-threshold DER was 70.44%.

One native forward and one whole-session optimal ID assignment were used per recording. The largest clock residual was 2.625 ms. Allowing a new ground-truth permutation every five seconds on exactly the same binary predictions reduced confusion to 7.97%. This measures a long-range identity deficit. Crossings, merges and intermittent slots can all contribute; these scores cannot identify every crossing.

The preserved 24 hash-selected, 12-second timelines illustrate two failure modes. In MTG_32105 a detected uninterrupted talker occupies the wrong session-matched lane at 0.25. In MTG_32086 an overlap near 56 s is mostly absorbed into one track. Native 0.5 leaves long stretches empty. The six original panels remain in results/figures/beyond_activity_review.

| Decoupled control, 36 Dev meetings | Estimated count DER | GT-count DER |
| --- | --- | --- |
| Stored BN statistics | 67.62% | 68.08% |
| Per-record statistics, diagnostic | 85.11% | 83.12% |

On all 36 Dev sessions the raw existence probabilities had a local increase somewhere in the nine slots. None had a valid later slot above 0.5 after the first stop. Substituting the reference count while keeping the posteriors fixed barely changed DER. The session ID result and the Dev substitution constrain the contribution of count clipping.

### Synthetic supervision and the corrective training trial

| Model / BN | Updates | Counts 1/2/4 | DER, each clip | Passed |
| --- | --- | --- | --- | --- |
| TA / serial | 360 | 1, 2, 4 | 32.80% / 22.70% / 7.53% | False |
| TA / physical | 100 | 1, 2, 4 | 0.45% / 0.81% / 1.32% | True |
| EDA / serial | 360 | 0, 2, 4 | 100.00% / 13.20% / 0.44% | False |
| EDA / physical | 360 | 1, 2, 4 | 0.23% / 6.25% / 1.20% | False |

The same 32-second 1/2/4-speaker excerpts were rendered from known segment times. The test required two consecutive evaluations with correct first-stop count and DER at most 5% on each clip. PIT was checked against all label permutations. Holding the serial TA weights fixed and using live per-record statistics gave zero frame DER on its three training clips. This is an overfit diagnostic. Model capacity and running statistics both affect its result. The two stochastic serial replays had different final values.

## Transfer after changing training-batch normalization

Both arms started from the same trained local alpha-one average. Training had 128 sessions and Dev had 61. Stored feature and label hashes matched the original feature cache. Adam at 1e-5, eight examples, first-S PIT, alpha-two speaker-hybrid loss, clip norm five, 600-second cap and 10-second chunk shuffle were shared. Twelve epochs gave 192 updates per arm. Each arm averaged the ten checkpoints with lowest pooled Dev DER. Activity and existence thresholds were fixed at 0.5.

The corrected implementation normalizes across true frames of the whole batch once per layer, with no padding or attention across sessions. The control accumulates gradients with one BN update per recording. A native equal-duration batch matched outputs, gradients and BN buffers; unequal-duration inference matched separate original forwards.

| Batch / corpus | N | DER | MI | FA | CF | JER | Count MAE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| serial / notsofar_test | 129 | 70.23% | 19.09% | 12.60% | 38.54% | 85.09% | 3.35 |
| serial / locata_eval | 26 | 70.32% | 53.00% | 13.61% | 3.71% | 67.43% | 3.62 |
| physical / notsofar_test | 129 | 86.13% | 28.01% | 36.46% | 21.65% | 71.30% | 2.99 |
| physical / locata_eval | 26 | 72.34% | 16.03% | 49.85% | 6.45% | 35.90% | 3.27 |

Serial first-stop distribution on NOTSOFAR (count: meetings) is 8: 129. Training plus serial Dev validation took 3.53 minutes; peak allocated GPU memory was 1.55 GiB.

Physical first-stop distribution on NOTSOFAR (count: meetings) is 4: 1, 5: 8, 6: 5, 7: 8, 8: 107. Training plus serial Dev validation took 2.68 minutes; peak allocated GPU memory was 8.50 GiB.

On NOTSOFAR the simultaneous arm had more false-alarm time, lower confusion, and better JER despite worse DER. The paired meeting-bootstrap increase in DER was 15.90 percentage points (95% interval 13.48 to 18.44). The held-out meetings and LOCATA eval recordings are disjoint from these train/dev groups and were previously inspected in the project. These are diagnostic transfers, with no newly blinded test claim. Restoring true batches fixes a demonstrated optimization discrepancy; the real-data results still show a counting and identity failure. Local initialization lacks the 800,000-mixture, approximately 80,000-hour pretraining and matched fine-tuning corpus. Their individual causal effects remain unresolved. The frozen historical and both diagnostic checkpoints are retained.

## Physical localization with the released PhaseCoder

The strict JAX loader restores 95 leaves. Official and local outputs agreed for all 664 archived real frames, including all three heads and the 256-dimensional embedding. Localization uses 250 ms at 16 kHz, the first eight measured microphones of the 12-mic LOCATA benchmark2 recordings and a common 48-to-16 kHz resampler. Each of 26 static eval recordings contributes every eligible frame. The ground truth is its source-specific array VAD (at least 50% active) and tracked source position relative to the selected microphone centroid. Global +x, then counterclockwise toward +y, defines the azimuth. Circular residuals wrap at 180 degrees.

A label-independent propagation cross-check used 28 physical microphone pairs on each of 208 single-source task1 windows at 48 kHz. The average absolute GCC-PHAT discrepancy from measured geometry was 0.62 samples. Inverting the time difference gave 8.84 and reversing the geometry order gave 7.75. This supports native clock sign and channel ordering.

| Input level | Azimuth decoder | Hits / 270 | Finite / 270 | Finite MAE |
| --- | --- | --- | --- | --- |
| raw | colab | 0 / 270 | 32 / 270 | 173.88 deg |
| raw | signed | 31 / 270 | 32 / 270 | 4.54 deg |
| common | colab | 0 / 270 | 266 / 270 | 171.94 deg |
| common | signed | 235 / 270 | 266 / 270 | 5.40 deg |

The Colab display assigns k*360/37 degrees to finite bin k. The previously examined signed grid assigns -180+10k; bin 37 is an abstention. A single gain set peak to 0.9 across the aligned recording; observed factors were 11.81 to 78.25. With unchanged argmax logits, these decoder choices can place a prediction near the opposite bearing. The raw signed accuracy is also limited by 238 abstentions. The gain and signed convention are explicit local transfer conditions.

| 2 m direct-path control | Unsigned hits / 96 | Signed hits / 96 |
| --- | --- | --- |
| Native order, 12 bearings | 0 | 93 |
| Reverse samples and mic positions together | 0 | 90 |
| Rotate geometry and expected bearings +90 degrees | 0 | 93 |

Eight speech snippets from one recorded dry source were reused at twelve known spaced bearings on measured 3-D geometry, with spherical delays and distance decay. These 96 cells share the same source and snippets. The joint permutation and 90-degree rotation test the physical coordinate response. They do not establish invariance for every array. In the released model, frame-major acoustic patch ordering and the per-microphone repeat for positional embeddings differ. These controls do not isolate the causal effect of that implementation detail.

On multiple-active frames the single azimuth head was within 10 degrees of its nearest active reference on 127/189 frames, covering 127/484 active source instances (26.24%). This matching is diagnostic. A single output cannot localize every simultaneous source.

Distance uses the finite Colab mapping 0.1 + k*5.9/12 m. Single-source conditional distance MAE was 1.77 m on 3 raw frames and 1.02 m on 264 common-gain frames. The known 2 m direct-path control gave 1.89 m on 89/96 finite distance outputs. The elevation head's bins and no-source output are retained; the mapping from the trained elevation classes to physical angles remains undocumented. NOTSOFAR speaker-ID transfer uses different labels.

A second, existing RSL-1K result on 80 recordings and 12,220 active frames gave 0.33% Acc@10 with the Colab decoder and 77.42% with the signed decoder at the same common gain. These data and LOCATA were previously examined. At fixed common gain, switching decoder increased single-source Acc@10 by 87.04 percentage points (26-recording paired bootstrap 95% interval 81.86 to 91.58). The weights respond to real bearings; native 0/270 cannot isolate model or corpus mismatch. Distance, elevation, abstentions and multi-source coverage still constrain claims.

## ArrayDPS source fidelity and speech recognition

The public anechoic EMA prior, 8 kHz shared resampling, power-of-two padding, 100-iteration IVA initialization, 400 EDM steps with Heun correction and blind FCP filter fitting were retained. Reference images were fitted after trimming padding. The distributed executable uses minimum sigma 1e-4, churn 5, hop 128 and reference weight 0.3; the reported paper settings are 1e-6, 30, 64 and 1.3. Executable guidance uses a jointly normalized gradient, an early reference term with step/SNR gates and a filter switch at step 100. One fixed trial avoids the upstream clean-reference stopping rule.

Five aligned three-second crops from three released NOTSOFAR simulated validation scenes contain 13 target instances. The full reference image is direct/early plus late reverberation at mic 0, as in the original evaluator. Source metrics use the common annotated interior (32-sample edge guard at 8 kHz); sensor residuals use the full unpadded three seconds. Adding all released full images and noise reconstructs the mixture at a minimum 69.24 dB. Each source score uses a one-to-one optimal SI-SDR permutation on the same scored clock. The table gives target-macro dB. This set uses known speaker count.

| Mics | Estimates | SI-SDR | Released SDR | Waveform SDR | Target / interf. | Proj. / residual |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | Raw | -3.79 | -3.79 | -4.24 | -3.51 | 17.95 |
| 4 | IVA + refit | 2.86 | 2.86 | 5.18 | 17.07 | 3.92 |
| 4 | Posterior 400 | -3.44 | -3.44 | -0.15 | 6.60 | 0.14 |
| 7 | Raw | -3.79 | -3.79 | -4.24 | -3.51 | 17.95 |
| 7 | IVA + refit | -0.73 | -0.73 | 4.07 | 15.67 | 0.34 |
| 7 | Posterior 400 | -4.15 | -4.15 | -0.31 | 6.45 | -0.12 |

For the decomposition, each centered estimate was projected onto its target and onto the span of the known concurrent reference images. The additional projection energy represents correlated interference. The orthogonal residual can contain noise, time filtering, speech distortion and mismatch. These ratios give a diagnostic decomposition with instantaneous gains; they do not label individual acoustic artifacts.

The upstream data term is mean over microphones of the time-summed squared reconstruction residual. With the same final FCP operator it fell in all ten paired warm-start/final comparisons. Mean all-mic reconstruction SNR rose from 8.56 to 17.74 dB at four mics and from 5.79 to 17.51 at seven. CPU replay of the final image agrees with the stored CUDA image to at least 107.3 dB. A lower sensor residual can coexist with a worse target image. The full posterior density and monotonic per-step convergence were not measured.

| Corpus | Signals | Words | I | D | S | cpWER |
| --- | --- | --- | --- | --- | --- | --- |
| libricss | Raw mic 0 | 409 | 80 | 144 | 26 | 61.12% |
| libricss | Separated | 409 | 93 | 84 | 174 | 85.82% |
| notsofar | Raw mic 0 | 259 | 24 | 113 | 23 | 61.78% |
| notsofar | Separated | 259 | 11 | 134 | 93 | 91.89% |

The 18 LibriCSS crops came from nine parent sessions; the 18 NOTSOFAR crops came from 18 meetings. All cropped scenes had two known sources and the acoustic MDL counter also returned two in every case. The sampler received three microphones and emitted two reference images. CPU-int8 Whisper large-v3-turbo and MeetEval were identical in both conditions. On LibriCSS deletions fell while substitutions rose sharply. On NOTSOFAR both substitutions and deletions increased. Across the 36 excerpts there were no clipped reference-image samples at absolute amplitude 1, no empty separated hypothesis streams and two identical nonempty stream transcripts. These checks exclude a wholesale identical-stream or scoring-permutation explanation. The estimated cpWER increase was 24.69 percentage points on LibriCSS (nine-parent bootstrap 95% interval 7.73 to 41.41) and 30.12 on NOTSOFAR (18-meeting interval 15.85 to 45.63). Real source-image SDR is unavailable.

## Input-level and ASR-level controls

| Dataset | Processing condition | Errors / words | cpWER |
| --- | --- | --- | --- |
| libricss | Raw, native | 53/73 | 72.60% |
| libricss | Raw, increased at ASR | 66/73 | 90.41% |
| libricss | Sampler native, ASR native | 107/73 | 146.58% |
| libricss | Sampler native, ASR increased | 110/73 | 150.68% |
| libricss | Sampler increased, inverse gain at ASR | 11/73 | 15.07% |
| libricss | Sampler increased, ASR increased | 11/73 | 15.07% |
| notsofar | Raw, native | 31/43 | 72.09% |
| notsofar | Raw, increased at ASR | 36/43 | 83.72% |
| notsofar | Sampler native, ASR native | 43/43 | 100.00% |
| notsofar | Sampler native, ASR increased | 40/43 | 93.02% |
| notsofar | Sampler increased, inverse gain at ASR | 137/43 | 318.60% |
| notsofar | Sampler increased, ASR increased | 137/43 | 318.60% |

The upstream speech prior trains on scaled single sources, and warm initialization rescales each IVA source to standard deviation 0.057. The official meeting input path retains the decoded level. Median raw three-microphone RMS was -50.84 dBFS for LibriCSS and -55.43 dBFS for NOTSOFAR. The first, middle and last excerpt of each original 18-crop roster were selected by index. A single positive gain sets the input RMS across all three microphones to 0.057, using the published prior scale as a diagnostic level. Inverse scaling before ASR isolates the change within the sampler. Scaling the archived outputs before ASR changes recognition alone. Only these six excerpts were reprocessed with gain, the same seed, 400 steps, source count, model and scorer. The main 36-crop evaluation retains its original physical input levels and outputs. These six cases are a sensitivity check on an exposed cohort.

On libricss, changing just the input to the sampler replaces 107 word errors with 11. Changing only the ASR input level gives 110. Applying both changes gives 11. The reference denominator is 73 for every condition. Stage-specific sensitivity and the lack of real isolated speech references limit causal attribution of individual ASR errors.

On notsofar, changing just the input to the sampler replaces 43 word errors with 137. Changing only the ASR input level gives 40. Applying both changes gives 137. The reference denominator is 43 for every condition. Stage-specific sensitivity and the lack of real isolated speech references limit causal attribution of individual ASR errors.

NOTSOFAR case 26 alone produced 108 insertions under sampler gain with inverse scaling before ASR. Its second hypothesis contained 112 words with a long numeric sequence. Lacking an isolated reference for that stream, the data do not resolve whether the acoustic model, the recognizer, or their interaction produced the sequence. Independent scoring of the five author-curated released demos previously gave -0.04 dB raw and 16.31 dB for author-selected images. The authors produced those multichannel separation outputs; only their saved images can be rescored from the demonstration inputs. The difference in corpus and trial selection limits comparison with the local cohort.

## Evidence and replay

| Qualified checkpoint | SHA-256 prefix | Selection |
| --- | --- | --- |
| SpatialNet-Small | c8171efb401ba7e7 | Local epoch one, 10,000 supervised updates |
| MCA-DCF-DS (local MC branch) | e17ed3e672e7b243 | Locked local MC separator |
| PATSE | 485ea58d863d99eb | Local 77-room target extractor |
| Beyond DER | 0b1072dca04c5b85 | Historical local speaker-hybrid alpha two |
| PhaseCoder | 6e73fdfced023634 | Official v1 checkpoint tree |
| ArrayDPS | 34e10fb3f9e3ac08 | Official anechoic diffusion EMA |

| Additional Beyond DER weights | SHA-256 prefix |
| --- | --- |
| Historical decoupled TA | 0e9559b40d79f3f1 |
| Local EDA | fc13b70158c553a6 |
| Matched serial TA | 53c4b4e91dcc7a89 |
| Matched simultaneous TA | d1d08e793a42327c |

| Replay stage | Command at project root |
| --- | --- |
| TA and EDA on known targets | bash scripts/method_reliability.sh capacity |
| Matched batch-normalization training | bash scripts/method_reliability.sh training |
| Full-recording TA diagnostics | bash scripts/method_reliability.sh scoring |
| Physical direction and clock checks | bash scripts/method_reliability.sh phase |
| Array image and sensor residuals | bash scripts/method_reliability.sh array |
| Paired sampler / recognizer gain replay | bash scripts/method_reliability.sh array-level |
| Regenerate the PDF, tables and intervals | bash scripts/method_reliability.sh report |
| Read-only artifact verification | bash scripts/method_reliability.sh verify |

The model-level CSV carries exact immutable checkpoint paths, SHA-256, configs, legacy commands, extra diagnostic weights and scoring scope. The equation-code CSV lists the executed operations and raw measurement paths. The new batch training, inference, localization and separation controls have independent entry points in scripts/method_reliability.sh. The original data, prior reports and qualified weights are verified by the original delivery manifests. The updated sources and measured outputs are indexed in results/logs/method_reliability_delivery.json.

Primary sources: Samarakoon and Zhu, Beyond DER, arXiv 2609.27315, III–IV. Dementyev et al., PhaseCoder, ICML 2026, and google-deepmind/phasecoder. Xu et al., ArrayDPS, ICML 2025 and the official ArrayDPS distribution, commit 750ac2b7c75458f4ca5bad203dafda528f575e55. Original benchmark tables and local transfers have different data and supervision.
