# Independent reproducibility audit

Six multi-speaker baselines • Ubuntu / RTX 5080 • 23 November 2026

Use SpatialNet for seven-channel LibriCSS excerpt recognition and the local MC-DCF-DS branch for meeting recognition with estimated RTTM. PATSE and ArrayDPS support extraction or separation under explicit conditioning. PhaseCoder supports a spatial-feature or localization comparison. The frozen Beyond DER weights cannot support a comparison to the published counting method.

| Method | Final verdict | Scope of quantitative comparison |
| --- | --- | --- |
| SpatialNet | VALID LOCAL REPRODUCTION | Main • seven-channel supplied-excerpt ASR |
| MCA-DCF-DS | VALID LOCAL REPRODUCTION | Main • estimated-RTTM MC branch only |
| PATSE | VALID LOCAL REPRODUCTION | Conditional • known-DOA target extraction |
| Beyond DER | BLOCKED BY MISSING RESOURCES | Diagnostic • exclude from author-performance comparison |
| PhaseCoder | VALID LOCAL REPRODUCTION | Component • released embeddings and calibrated azimuth |
| ArrayDPS | VALID LOCAL REPRODUCTION | Conditional • count-informed separation at 8 kHz |

### How to read the evidence

Architecture measures correspondence of operations. Implementation checks tensors, gradients or execution paths. Model validity requires task-grounded outcomes. Paper reproduction also requires compatible initialization, data, training and scoring. None of the six meets the last requirement for a full-paper verdict.

Fresh waveform inference, rescores of frozen hypotheses and inherited training evidence are distinguished on each page. No large training run was started. A new physical render provides unseen geometry evidence. Repeated scoring of an exposed corpus retains its original exposure status.

The companion independent_qualification.csv records all four axes, weight hashes, configurations and commands. independent_paper_to_code.csv contains exact definitions and line numbers. primary_sources.json records the PDF hashes and the checked-out vendor revisions.

## Beyond DER | Counting and identity

[Samarakoon and Zhu • Eqs. 1–9 and experimental setup](https://arxiv.org/abs/2609.27315)

The frozen decoupled TA used a 23-bin, 25 ms / 10 ms frontend, six Conformers, a three-layer TA decoder, and nine ordered queries. Zero-based first-stop uses existence probability ≤0.5, including the paper’s fallback N when all nine exceed the threshold. No sorting or cap at six is present. EDA uses a separate sequential LSTM attractor.

baseline • full synthetic scenes with reference counts 1 through 8 yielded 5, 5, 5, 5, 5, 5, 5, 5. One waveform per roster limits count-specific inference.

hybrid_alpha2 • full synthetic scenes with reference counts 1 through 8 yielded 5, 6, 5, 4, 1, 6, 1, 1. One waveform per roster limits count-specific inference.

eda_baseline • full synthetic scenes with reference counts 1 through 8 yielded 4, 4, 4, 4, 4, 4, 4, 4. One waveform per roster limits count-specific inference.

Archived 129 NOTSOFAR test posteriors rescored at the development activity threshold 0.25. DER 67.83%, miss 16.79%, false alarm 16.16%, confusion 34.88%. All 129 counts were six. The 0.25 threshold changes activity decisions only. The 67.83% figure belongs to the decoupled local checkpoint.

| Fresh 15 s masks on 12 meetings | Miss | False alarm | Confusion |
| --- | --- | --- | --- |
| Full input, session assignment | 17.19% | 10.67% | 36.35% |
| Same emissions, window oracle ID | 17.19% | 10.67% | 16.16% |
| Re-infer crop, window oracle ID | 17.24% | 15.80% | 15.06% |

291 nonoverlapping windows, 5260.01 reference speaker-seconds. Each 11th session in sorted exposed test IDs contributed its complete 15 s windows. UEM and labels were held fixed. Every cropped inference still emitted six. Window matching uses truth and measures changing identity assignment. Increased false alarms on cropped inference preclude a claim that short windows solve diarization.

Independent exhaustive assignment and literal float64 gated BCE gave a hybrid loss discrepancy of 2.2e-16 and gradient differences under 5e-17. An arbitrary permutation tuple previously raised IndexError on the 1-D existence head. Lists were already used by production training. Canonicalizing the slot sequence corrected the failure.

Execution evidence under results/metrics/independent_audit/  •  beyond.json   •   beyond_batch_fix.json   •   beyond_capacity.json   •   real_rescores.json

## Beyond DER | Training-path correction

The paper specifies batch size eight. Its precise padding and BN policy is unpublished. The original local paper_finetune entry point updated BatchNorm on each recording, then accumulated its gradient. The corrected paper mode aggregates valid frames across the minibatch, keeps attention and speaker assignment recording-local, and averages per-recording losses before one backward call. The archived local run remains replayable using its original revision.

| Controlled full-size model, batch of three | Native | Serial legacy | Physical fix |
| --- | --- | --- | --- |
| BatchNorm counter increments | 1 | 3 | 1 |
| Hybrid loss | 1.4059249 | 1.4092540 | 1.4059248 |
| Maximum parameter-gradient difference | 0 | 0.108 | 2.38e-07 |

This mechanism check uses three 61-frame tensors and disables dropout. The previous matched 12-epoch comparison on 128 local training sessions and 61 development sessions already tested the training effect. At activity/existence 0.5, serial versus physical BN gave test DER 70.23% versus 86.13%, and JER 85.09% versus 71.30%. The corrected gradient semantics do not establish improved held-out DER. Those paired weights are separate from the decoupled 67.83% system.

In-memory positive control • TA, 120 updates on the same three known 32 s examples. True counts were 1, 2, 4. Final count (DER) in order: 1 (0.14%), 2 (0.77%), 4 (2.14%). These scores measure memorization using the corrected minibatch path.

In-memory positive control • EDA, 360 updates on the same three known 32 s examples. True counts were 1, 2, 4. Final count (DER) in order: 2 (117.49%), 2 (0.53%), 3 (20.90%). These scores measure memorization using the corrected minibatch path.

The paper used a shared pretrained backbone from 800,000 simulated 1–8-speaker mixtures and 150-epoch fine-tuning with Adam at 1e−5. The local initialization and meeting distribution differ. The same TA design emits other counts on synthetic speech and the hybrid checkpoint varies its counts. The repeated six is a property of the frozen local weights and inputs. The relative causal contributions of training distribution, initialization and BN to that bias remain unidentified.

Implementation choices include first-reference-count PIT candidates, tied first-stop ordering, convolution padding, and frontend details. Speaker balancing in Eq. 9 has no published rule for empty positive or negative sets. The decoupled objective can be evaluated on an always-active speaker independently of that reduction. No author checkpoint or exact training-label generator was independently verified.

Across the 12 fresh full meetings, existence probability of slot index 5 ranged from 0.821 to 0.860. Slot 6 ranged from 0.313 to 0.386. The 0.5 stop was stable across these inputs.

Historical controlled training evidence is in results/metrics/method_reliability/beyond/eval_serial and eval_physical. The original decoupled, local hybrid and EDA hashes appear in beyond.json. No test-threshold search or new training epoch was used in this audit.

## SpatialNet | From released PCM to WER

[Quan and Li • official SpatialNet implementation](https://github.com/Audio-WestlakeU/NBSS)

A strictly loaded 10,000-update local checkpoint was compared with the verbatim forward method from the pinned upstream trainer. Inputs included a known random seven-channel signal and native LibriCSS audio. Encoder, two frequency convolutions, full-band transform, narrow-band self-attention, temporal FFN, residual block outputs, decoder, waveform and input gradient agreed exactly across all eight blocks.

The independent two-permutation source-aggregated distortion loss agreed to 8.9e-16. The trainer uses the official LibriCSS mixer via the streaming transport. Historical fixed-seed 1/2/3-speaker mixer parity is recorded in spatialnet_full_source_recovery/input_validation.json. No mixer training batch or optimizer run was repeated here.

| LibriCSS test • 96,585 words | I | D | S | WER |
| --- | --- | --- | --- | --- |
| Reference microphone | 2734 | 6636 | 16180 | 26.45% |
| 10k waveform-energy choice | 2348 | 4784 | 14481 | 22.38% |
| 10k transcript choice | 2026 | 4056 | 13716 | 20.50% |

All 4,479 original test excerpts (nine parent sessions) were reopened, authenticated, separated and decoded with the frozen BLSTM/Kaldi recognizer. Both fresh PCM digests, waveform-energy decisions and ASR word sequences matched the archived batch records for every excerpt. Raw hypotheses were rescored from their archive. The reference was first read at scoring. The inference API consumes excerpts with release-provided boundaries, as opposed to deriving an endpoint from the meeting.

Parent sessions are development/test disjoint. Some LibriSpeech utterance identities recur across playback sessions and an earlier raw/1,000-update evaluation processed the test set and 216 excerpts had also been scored at 2,100 updates. The stricter cohort has 3,361 excerpts and 73,129 words. Its 10k energy WER is 22.60%. Raw development determined LM weight 15 and word insertion penalty 0.5. The 2,100-update energy WER on the original release split was 27.01% (inherited).

The paper-specific final weights and task YAML were unavailable. Local settings include 16 kHz, 512-point STFT, per-frequency normalization, paper-ordered frequency/time kernels [3,5], local RIR choices and one epoch. The released default kernel order differs. Only the local checkpoint under this declared task is qualified.

Execution evidence under results/metrics/independent_audit/  •  spatial_parity.json   •   spatial_test.json   •   spatialnet/*.json

## MCA-DCF-DS | Executed MC branch

[Niu et al. • Fig. 1 and Eqs. 1–16](https://www.isca-archive.org/interspeech_2026/niu26b_interspeech.pdf)

Reference-channel spectral clustering provides estimated enrollment. The trained NSD-MS2S branch supplies activity. Four broadcast activity masks, one normalized reference magnitude and six signed IPDs feed the transferred 18-layer Conformer. Speech and noise masks feed WTA, SCM and MVDR. Window outputs are stitched by speaker identity and recognized within estimated RTTM. The frozen checkpoint contains the NSD and MC states.

Independent Eq. 6 construction feeding the public SC precursor with the same local weights gave max absolute differences 3.37e-06 (speech masks) and 2.21e-06 (noise mask). In a fresh MTG_32000 replay, 56 windows contained 22,896,216 TF cells. Noise won 39.06%. No window collapsed to four identical SCMs, weights or STFTs. All four emitted WAV sample arrays and the NSD segment digest matched the archived recording.

In a fresh fixed-identity synthetic acceptance run, SI-SDR gains for 1, 2 and 4 talkers were +12.72 dB, +18.40 dB, +14.25 dB. These are controlled acceptance cases, not estimates across meetings.

| Prespecified held-out meeting | Words | Raw tcpWER | Separated tcpWER |
| --- | --- | --- | --- |
| MTG_32045 | 1327 | 65.79% | 55.61% |
| MTG_32319 | 1213 | 23.83% | 17.31% |
| MTG_32325 | 1323 | 32.88% | 23.43% |
| MTG_32339 | 1331 | 27.50% | 19.46% |

Four meetings, 5,194 words. Official meeteval with 5 s collar on frozen organizer Whisper Large-v3 words yields 1,963 → 1,517 errors (37.79% → 29.21%). Insertions 854 → 703, deletions 602 → 549, substitutions 507 → 265. All 669 estimated crops shared identical speaker IDs and integer boundaries across the two conditions. This is a fresh score of the four saved ASR runs. MTG_32000 was used for the separate waveform-identity test.

Independent RTM initialization and the publication’s teacher/student chain cannot be traced into the selected weight. Training provenance points to the SC-derived MC transfer, simulated training crops, joint BCE/mask MAE and an explicit supervised noise term. SI-SSD, cACGMM, synthetic adaptation, KD and cross-channel NSD fusion have separate code paths. Reporting these tcpWER numbers as a score of the complete adaptive author system would misidentify the model.

Execution evidence under results/metrics/independent_audit/  •  mca/mask_diagnosis.json   •   mca_sanity/identity_stitched/transfer/summary.json   •   spatial_equations.json   •   real_rescores.json

## PATSE | Does the requested direction select the speaker?

[PATSE • method, activity-aware loss and training data](https://arxiv.org/abs/2606.29497)

The local model uses official pretrained TIGER blocks. It adds four-channel MCFF, pairwise IPD and phase shifts relative to the target DOA, per-band temporal spatial encoding, feature-wise scale/shift and a complex target decoder at microphone zero. The public TIGER separator and the corresponding trained local submodule at the same weights gave identical outputs. Six directed-pair phase checks differed by at most 1.8e−15 rad, and the active/silent loss gradient agreed to 1.2e−16.

| Sources | Targets | Raw SI-SDR | Target SI-SDR | Gain (dB) | ID matches |
| --- | --- | --- | --- | --- | --- |
| 1 | 6 | 9.30 | 7.96 | -1.34 | 6 |
| 2 | 12 | -1.58 | 4.16 | +5.75 | 12 |
| 3 | 18 | -3.67 | 3.21 | +6.88 | 18 |

Each direction was changed on the identical mixture. The requested stream beat all competing clean references for 30/30 multi-talker targets in twelve held-out one-minute rooms. Reference images, silence masks and source coordinates came from the same rendering plan. Single-source controls reused six two-speaker rooms with only the first source rendered.

All six single-speaker correlation peaks were at zero samples within ±5 ms. The three rooms with high raw SI-SDR (13.4–16.5 dB) lost quality while the three lower-SI-SDR controls improved. In each losing room the residual energy on active samples increased relative to the projected target. Across all six, mean normalized silent residual fell from 0.0577 to 0.0012. This locates the trade-off in the emitted waveform. It does not identify which trained module caused the distortion.

Fresh LOCATA eval_recording1 at four requested directions gave mean eSTOI 0.143 → 0.171 (3/4 improved). Archived raw scores use the same aligned playback reference. The earlier full 13-recording, 39-target evaluation gave 0.183 → 0.245. This uses known target directions and a proxy playback alignment.

The paper describes 50 h training and 6 h validation and TIGER-Large pretraining. The local checkpoint selected at 2,323 updates is a supervised reconstruction. Per-band attention design, MCFF kernels, decoder gating, amplitude convention and long-recording seams include local choices. No author PATSE checkpoint or complete numerical reference was verified.

Execution evidence under results/metrics/independent_audit/  •  patse.json   •   spatial_equations.json

## PhaseCoder | Code parity versus physical localization

[Dementyev et al. • published encoder and localization evaluation](https://proceedings.mlr.press/v306/dementyev26a.html)

The loader checks every published OCDBT name, shape and dtype. The local extractor and the directly instrumented official forward agreed exactly at STFT magnitude/phase, geometry, projection, five transformer blocks and the heads before the export JIT. Official eager versus exported JIT maximum absolute error was 1.15e−5 on embeddings and below 1.1e−9 on any head probability. Finite-head output and physical direction accuracy have separate evidence.

The untouched author Orbax loader failed on the bare release tree with this installed Orbax version. A temporary schema-only overlay restored its pytree metadata from the published model type. All array data were read from the original release store. The native loader and the local reader then agreed on all 95 state arrays and four exported outputs exactly.

Identifier tracing revealed a release-level mismatch. A token at flat index t×C+c contains microphone c. The forward repeats each microphone position T times, so it attaches the position at floor((t×C+c)/T). With 33 frames and 6 microphones, 164/198 assignments differ from the corresponding audio channel. paper_frame_major repeats the microphone sequence once per frame. The default retains the release operation and original weights.

| Azimuth within 10° | Release order | Corrected index, same weights |
| --- | --- | --- |
| New direct-path render | 32/32 (100.00%) | 8/32 (25.00%) |
| LOCATA eval, alternating six mics | 195/208 (93.75%) | 52/208 (25.00%) |

The signed map −180°+10°k, with no-source bin 37, was fixed from earlier independent direct-path calibration. All channels share a gain of 0.9/peak. The new analytic test used two different speech sources, eight new azimuths, two elevations, two distances and a noncoplanar array. LOCATA task 1 used all available 13 evaluation recordings and alternating channel indices 0,2,4,6,8,10. These recording identities had been exposed in earlier analyses. Ground truth only entered scoring. Abstentions count as errors.

The earlier eight-channel colab mapping k×360/37 scored 0/270 single-active LOCATA frames. With the signed map the earlier raw and common-gain results were 31/270 and 235/270. A new six-channel result cannot be interpreted as a change on those same 270 frames. The source-index correction worsens predictions with released weights. Whether the authors trained with the same layout remains unknown.

Table 1 reports LOCATA Acc@10 of 86.96% for PhaseCoder-6M in its own protocol. The complete original supervised discretizer, scoring boundaries and protocol equivalence are unavailable. Elevation and distance bins are returned and recorded, with abstention classes 17 and 12. Elevation bin centres lack independent physical verification. Speaker-ID transfer is a separate task.

Original-task RSL transfer from saved release bins, 80 recordings and 12,220 active frames. The calibrated map scored 9,461 within 10°, versus 40 with the notebook map. On the fresh LOCATA channel profile, conditional distance MAE under the notebook display centres was 0.91 m on 206/208 frames. The labels in the saved distributions are not a confirmed author training discretizer.

Execution evidence under results/metrics/independent_audit/  •  phasecoder/results.json   •   phasecoder/physical_tasks.json   •   phasecoder/native_restore.json   •   phasecoder/protocol.sha256

## ArrayDPS | Separation, reconstruction and recognition

[Xu et al. • Table 1, Algorithm 2, Appendices C and E](https://proceedings.mlr.press/v267/xu25f.html)

Three new 4 s two-talker rooms used first/third/fifth microphones of a rotated six-microphone ring of radius 0.1 m. Dry speech, geometry, common gain, 8 kHz sample clock, sensor noise and source images were registered. Known mic-zero early+late images were scored at fixed alignment. Locally available LibriSpeech replaced WSJ material in this diagnostic. The simple rectangular image-source renderer and one fixed posterior draw per room differ from the SMS-WSJ generator and five-trial paper evaluation.

| Method • 3 scenes / 6 targets | PIT SI-SDR (dB) | PIT SDR¹ (dB) | Array fit SNR (dB) |
| --- | --- | --- | --- |
| Ref. microphone | -0.13 | 0.06 | — |
| IVA initialization | 4.04 | 6.58 | 6.98 |
| Prior graph v2 | 7.38 | 9.01 | 23.30 |
| Release graph v3 | 7.42 | 9.05 | 23.37 |

¹ SDR allows a 512-tap causal distortion filter. Each metric uses its own optimal output assignment. The release calc_sdr also appears in the evidence. It fits one gain without centering. A lower observation residual can result from a better mix fit even when individual speech sources remain distorted.

scene0 • IVA to corrected posterior. Mean SI-SDR change +2.17 dB. Array fit SNR 7.70 → 21.84 dB.

scene1 • IVA to corrected posterior. Mean SI-SDR change +7.29 dB. Array fit SNR 5.17 → 26.77 dB.

scene2 • IVA to corrected posterior. Mean SI-SDR change +0.68 dB. Array fit SNR 8.08 → 21.49 dB.

Released hop 128, minimum sigma 1e−4, churn 5 and reference weight 0.3 differ from paper settings 64, 1e−6, 30 and 1.3. The FCP fit, Gaussian IVA and second-order correction executed. A fixed trial prevents ground-truth SDR from deciding when to stop. Paper Table 1 row 2a reports 15.0 dB SI-SDR and 15.8 dB SDR. These three rooms use different signals, propagation and sample selection. Their means do not estimate the paper benchmark.

Execution evidence under results/metrics/independent_audit/  •  arraydps/scores_v3.json   •   arraydps/scene0/render.json   •   arraydps/scene0/release_pair.json

## ArrayDPS | Full release program and affected meeting scores

Loading the untouched upstream sampler through the old adapter reproduced all its local intermediates. Directly invoking the author separate.py with its own EMA loader exposed the error. Against the native program, the old graph matched 0/11 sampled guidance tensors and differed by up to 0.040967 in the final reference images. The input signal, latent sample and initial filter were identical.

An independent train/eval × parameter-graph test isolated the discrepancy. At step zero, keeping requires_grad enabled reproduced the release guidance in either model mode. Disabling it changed the score in either mode. Version 3 preserves the release graph and mode without updating weights. The corrected default matches all eleven hashes, both final reference-image arrays exactly, and both PCM16 virtual outputs within one quantization step. This measures one full deterministic scene on this hardware.

400 steps per synthetic scene with the known source count. Sampling and final filter fit took 101.6–114.7 s, RTF 25.5–28.7, peak allocated 1.83 GiB. Other audit work shared the host.

| Dataset (18 clips each) | Condition | Errors / words | cpWER | I / D / S |
| --- | --- | --- | --- | --- |
| libricss | Raw | 250/409 | 61.12% | 80/144/26 |
| libricss | Legacy K=2 | 351/409 | 85.82% | 93/84/174 |
| libricss | Release K=2 | 553/409 | 135.21% | 301/49/203 |
| libricss | Release estimated K | 553/409 | 135.21% | 301/49/203 |
| notsofar | Raw | 160/259 | 61.78% | 24/113/23 |
| notsofar | Legacy K=2 | 238/259 | 91.89% | 11/134/93 |
| notsofar | Release K=2 | 235/259 | 90.73% | 14/128/93 |
| notsofar | Release estimated K | 235/259 | 90.73% | 14/128/93 |

The same 36 previously registered intervals, three physical channels, EMA checkpoint, seed, one 400-step draw and local Whisper large-v3-turbo were used. Raw transcripts matched across replays. cpWER assignment used references only in scoring. The K=2 runs were conditioned on source count. The estimated-count pipeline used the locked MDL fallback and retained the overlap-enriched selection. Meeting audio lacks synchronized clean targets, so cpWER here cannot apportion the errors between source fidelity and ASR response.

libricss: 5 clips had fewer word edits after the graph fix, 1 tied and 12 had more. The largest absolute change was +143 edits in case 0 (overlap_ratio_20.0_sil0.1_1.0_session1_actual20.5). Insertions in that case changed from 35 to 173. The longest revised output contained 187 words and its most frequent consecutive word pair occurred 37 times.

notsofar: 8 clips had fewer word edits after the graph fix, 6 tied and 4 had more. The largest absolute change was +6 edits in case 22 (MTG_32103). Insertions in that case changed from 1 to 2. The longest revised output contained 5 words and its most frequent consecutive word pair occurred 1 times.

Execution evidence under results/metrics/independent_audit/  •  arraydps/meetings/paired.json   •   arraydps/scene0/release_pair.json   •   arraydps/scene0/release_probe_native.json   •   arraydps/scene0/release_probe_frozen.json

## Reproduction and paper-to-code index

From the own/baseline directory, use bash scripts/independent_audit.sh followed by spatial, mca, patse, beyond, phase, array, array-meetings, equations, rescore or tests. For a clean waveform replay set INDEPENDENT_AUDIT_DIR to a new writable directory. Keep the original assets on their registered paths. The report stage reads the archived delivery and validates all forty SpatialNet test batches.

Primary sources and their local PDF hashes are indexed in primary_sources.json. The mapping below lists definitions, starting lines, and which blocks actually ran. Training-only rows describe the saved recipe and evidence. The machine-readable CSV specifies the corresponding evidence folder and primary source per row.

### SpatialNet

[Primary paper](https://doi.org/10.1109/TASLP.2024.3357036)

Checkpoint  results/metrics/spatialnet_full_source_recovery/epoch_001.pt  •  SHA-256  c8171efb401ba7e7f436bb48d392921a28e8bd41c6c8a3ef5fd8178838a50c8c

| Paper operation | Implementation | Execution status |
| --- | --- | --- |
| III complex TF and ref normalization | baselines/spatialnet/system.py  L52  SpatialSystem.spectra | strict seven-channel input, interleaved real/imag |
| III cross-band and narrow-band residual order | vendor/nbss/models/arch/SpatialNet.py  L76  SpatialNetLayer.forward | all eight layers traced |
| III grouped local frequency and full band | vendor/nbss/models/arch/SpatialNet.py  L116  SpatialNetLayer._fconv | two local stages and shared full-band transform |
| III grouped local frequency and full band | vendor/nbss/models/arch/SpatialNet.py  L129  SpatialNetLayer._full | two local stages and shared full-band transform |
| III narrow-band self attention and temporal conv FFN | vendor/nbss/models/arch/SpatialNet.py  L93  SpatialNetLayer._tsa | all blocks traced |
| III narrow-band self attention and temporal conv FFN | vendor/nbss/models/arch/SpatialNet.py  L102  SpatialNetLayer._tconvffn | all blocks traced |
| III transform to waveform | vendor/nbss/SharedTrainer.py  L104  TrainModule.forward | verbatim official method versus wrapper, same weights |
| IV training target, PIT negative SA-SDR | baselines/spatialnet/system.py  L87  SpatialSystem.supervised_loss | training objective and strict loader |
| IV training target, PIT negative SA-SDR | baselines/spatialnet/system.py  L100  load_trained | training objective and strict loader |
| IV LibriCSS mixture simulation | vendor/nbss/data_loaders/libricss.py  L141  LibriCSSDataset.__getitem__ | official mixer used by local streaming training |
| IV train schedule and assets | baselines/spatialnet/train_streaming.py  L74  main | historical local training, 20k mixtures in epoch one |
| Evaluation chunk identity | baselines/spatialnet/continuous.py  L20  stitch | 4 s with 2 s hop, overlap-based stream alignment |
| Evaluation stream choice and ASR | experiments/spatialnet_paper_streams.py  L43  select_energy | only sum of waveform squares for deployed choice |
| Evaluation stream choice and ASR | experiments/spatialnet_paper_streams.py  L70  run_group | only sum of waveform squares for deployed choice |
| Evaluation original Kaldi decoder | evaluation/libricss_original_asr.py  L148  decode | release excerpt boundaries, locked LM/WIP |

### MCA-DCF-DS

[Primary paper](https://www.isca-archive.org/interspeech_2026/niu26b_interspeech.pdf)

Checkpoint  results/metrics/baseline_qualification/mca_spatial_repair/selected.pt  •  SHA-256  e17ed3e672e7b2430b0efe72dee44f871ff232061b1e4d20db9b85e9b9bf8360

| Paper operation | Implementation | Execution status |
| --- | --- | --- |
| Fig.1 reference channel estimated enrollment and NSD | baselines/mca_dcf_ds/infer_four_stream.py  L35  main | active SC prior, enrollment, same seven physical channels |
| Eq.1 public SC NSD model | vendor/nsd_ms2s/local/model_S2S_weight_input_DIM.py  L761  MULTI_MAM_SE_S2S_model.forward | author NSD code with locally joint-trained parameters |
| Eq.1 and window identity | baselines/mca_dcf_ds/session_nsd.py  L46  identity_overlap_mean | NSD estimates maintain global speaker indices |
| Eq.1 and window identity | baselines/mca_dcf_ds/session_nsd.py  L82  binary_segments | NSD estimates maintain global speaker indices |
| Eqs.2-4 and 6 IPD | baselines/mca_dcf_ds/components.py  L5  mc_features | activity broadcast, magnitude, six signed IPDs |
| Eqs.6-7 normalized features and mask order | baselines/mca_dcf_ds/repair_spatial_transfer.py  L28  TransferredMC.forward | active local transferred MC network |
| Eq.7 Conformer | vendor/dcf_ds/local_gb/css_conformer_noise_jointrain_800_sc/css_with_conformer/nnet/conformer.py  L287  ConformerCSS.forward | public predecessor with local dimensions, 18 blocks traced |
| Eq.8 WTA SCM and MVDR | baselines/mca_dcf_ds/author_mvdr.py  L15  original_functions | predecessor beamformer, all six output pairs checked |
| Eq.8 WTA SCM and MVDR | baselines/mca_dcf_ds/author_mvdr.py  L27  beamform | predecessor beamformer, all six output pairs checked |
| Eq.4 window mean and speaker indexing | baselines/mca_dcf_ds/continuous_mc.py  L25  select_roster | stable slot-to-enrollment mapping, overlap accumulation |
| Eq.4 window mean and speaker indexing | baselines/mca_dcf_ds/continuous_mc.py  L31  separate | stable slot-to-enrollment mapping, overlap accumulation |
| Eq.5 and local noise objective | baselines/mca_dcf_ds/repair_spatial_transfer.py  L48  initialize | training provenance, fitted speech and noise heads |
| Eq.5 and local noise objective | baselines/mca_dcf_ds/repair_spatial_transfer.py  L110  main | training provenance, fitted speech and noise heads |
| Fig.1 estimated RTTM to ASR | experiments/mca_rttm_words.py  L32  main | identical integer boundaries and frozen Whisper for both arms |
| Eqs.9-13 SI-SSD and spatial refinement | baselines/mca_dcf_ds/official_spatial.py  L50  spatial_window | separate spatial experiment, inactive in frozen MC branch |
| Eqs.10-13 posterior cleanup | baselines/mca_dcf_ds/components.py  L15  clean_spatial_prior | separate adaptation path, inactive in frozen branch |
| Eqs.14-16 data adaptation and distillation | baselines/mca_dcf_ds/components.py  L31  shifted_multichannel_sum | separate training code, absent from frozen weight lineage |
| Eqs.14-16 data adaptation and distillation | baselines/mca_dcf_ds/components.py  L40  distillation | separate training code, absent from frozen weight lineage |
| RTM teacher/student provenance | baselines/mca_dcf_ds/train_adaptation.py  L24  checkpoint_contract | separate student training, never supplies frozen weight |
| RTM teacher/student provenance | baselines/mca_dcf_ds/train_adaptation.py  L67  main | separate student training, never supplies frozen weight |
| Fig.1(d) channel probability mean | baselines/mca_dcf_ds/channel_fusion.py  L14  fuse | separate channel-fusion branch, frozen NSD uses reference channel |

### PATSE

[Primary paper](https://arxiv.org/abs/2606.29497)

Checkpoint  results/metrics/four_model_validation/patse/rooms_77.pt  •  SHA-256  485ea58d863d99ebd5751eb623d19d633fc8c902827ed4241b9c586e2e74b937

| Paper operation | Implementation | Execution status |
| --- | --- | --- |
| Fig.1 official TIGER and band feature encoder | baselines/patse/tiger_backbone.py  L11  load_backbone | strict public precursor, trained local weights |
| Fig.1 recurrent band separator | vendor/tiger/look2hear/models/tiger.py  L476  Recurrent.forward | shared separator compared with the precursor at identical weights |
| Sec.2 MCFF | baselines/patse/components.py  L49  ConvMCFF.forward | local transformation and fusion with channel averages |
| DOA-guided spatial encoder, IPD/PSF | baselines/patse/components.py  L6  pair_features | all six pairs, known plane wave |
| Eq.7 far-field phase | baselines/patse/model.py  L33  phases_from_geometry | metres, Hz, directed pairs |
| DOA-conditioned TF encoding and scale / shift | baselines/patse/model.py  L78  SpatialEncoder.forward | per-band pair processing, target decoder |
| DOA-conditioned TF encoding and scale / shift | baselines/patse/model.py  L124  PATSE.forward | per-band pair processing, target decoder |
| Fig.1 FiLM | baselines/patse/components.py  L60  SpatialConditioner.forward | feature scaling and offset before separator |
| Eqs.12-14 silent energy and active SNR | baselines/patse/components.py  L63  activity_aware_loss | loss and exact independent waveform gradient |
| Sec.3.1 simulation and target image | baselines/patse/simulated_dialogues.py  L117  render | common gain, reference mic image and target activity |
| Long-form target extraction | baselines/patse/session_inference.py  L25  extract_session | explicit local seam convention, fixed target direction |

### Beyond DER

[Primary paper](https://arxiv.org/abs/2609.27315)

Checkpoint  checkpoints/beyond_der_local_baseline/averaged.pt  •  SHA-256  0e9559b40d79f3f19875969468ec36ed38a0c02f0eb4af8de4f24d3a5aa2081d

| Paper operation | Implementation | Execution status |
| --- | --- | --- |
| Sec.IV-B input labels and clock | baselines/beyond_der/data.py  L33  features | 23-dimensional mono fbank, frame-centre labels |
| Sec.IV-B input labels and clock | baselines/beyond_der/data.py  L48  targets | 23-dimensional mono fbank, frame-centre labels |
| Eq.1 summary and temporal upsampling | baselines/beyond_der/model.py  L114  Encoder.forward | CSV bypasses convolution, six Conformers |
| Eq.1 summary and temporal upsampling | baselines/beyond_der/model.py  L89  SummaryConformerBlock.forward | CSV bypasses convolution, six Conformers |
| Eq.1 EEND-TA and sequential EDA | baselines/beyond_der/model.py  L138  TransformerAttractor.forward | distinct frozen checkpoints |
| Eq.1 EEND-TA and sequential EDA | baselines/beyond_der/model.py  L169  EncoderDecoderAttractor.forward | distinct frozen checkpoints |
| Eq.2 logits and ordered first stop | baselines/beyond_der/model.py  L188  EEND.forward | normalized attractors, no session-local sorting |
| Eq.2 logits and ordered first stop | baselines/beyond_der/model.py  L203  decode_segments | normalized attractors, no session-local sorting |
| Inference threshold and all-positive fallback | baselines/beyond_der/losses.py  L16  first_stop | 0.5 existence, equals stops, all above returns nine |
| Eqs.3-4 Hungarian BCE and ordered existence | baselines/beyond_der/losses.py  L20  hungarian_match | candidate domain given explicitly, independent exhaustive assignment |
| Eqs.3-4 Hungarian BCE and ordered existence | baselines/beyond_der/losses.py  L34  components | candidate domain given explicitly, independent exhaustive assignment |
| Eqs.5-9 gated BCE and speaker balancing | baselines/beyond_der/losses.py  L34  components | alpha2, beta1 and empty-slot term, value and both gradients |
| Eqs.5-9 gated BCE and speaker balancing | baselines/beyond_der/losses.py  L69  objective | alpha2, beta1 and empty-slot term, value and both gradients |
| Sec.IV-B physical batch and top-ten average | baselines/beyond_der/physical_batch.py  L12  forward_recordings | shared unpadded BN, training profile correction |
| Sec.IV-B physical batch and top-ten average | baselines/beyond_der/physical_batch.py  L7  normalize_batch | shared unpadded BN, training profile correction |
| Sec.IV training entry | baselines/beyond_der/train.py  L92  main | paper mode batch fix, original local checkpoint uses serial BN |
| Sec.IV training entry | baselines/beyond_der/train.py  L59  physical_batch_backward | paper mode batch fix, original local checkpoint uses serial BN |
| Sec.IV-B local averaging | baselines/beyond_der/run.py  L194  average | ten validation-ranked models, original pretraining absent |

### PhaseCoder

[Primary paper](https://proceedings.mlr.press/v306/dementyev26a.html)

Checkpoint  vendor/phasecoder/checkpoints/v1  •  SHA-256  6e73fdfced023634bdf84064fd15bbd251f3d5faaab2ab2214a29b820eb2478e

| Paper operation | Implementation | Execution status |
| --- | --- | --- |
| Sec.3 magnitude and phase | vendor/phasecoder/phasecoder_jax/utils.py  L23  get_mag_phase_features | 16 kHz STFT and synchronized PCM |
| Official checkpoint restore | vendor/phasecoder/phasecoder_jax/checkpoint_utils.py  L35  load_model | unmodified native restore on schema-only overlay; original OCDBT weights |
| Geometry positional encoding | vendor/phasecoder/phasecoder_jax/phasecoder_model.py  L330  arbitrary_mic_geometry_embeddings | ordered measured XYZ, centroid and geometry |
| Geometry positional encoding | vendor/phasecoder/phasecoder_jax/phasecoder_model.py  L387  convert_mics_to_spherical_coordinates | ordered measured XYZ, centroid and geometry |
| Sec.3 frame/mic patches, CLS, heads | vendor/phasecoder/phasecoder_jax/phasecoder_model.py  L217  PhasecoderModel.__call__ | released geometry repeat, all five transformer blocks traced |
| Sec.3 microphone i geometry assignment | baselines/phasecoder/frame_major.py  L6  microphone_tokens | explicit paper-index diagnostic, weights frozen |
| Sec.3 microphone i geometry assignment | baselines/phasecoder/frame_major.py  L12  eval_step | explicit paper-index diagnostic, weights frozen |
| Official pretrained leaves | baselines/phasecoder/checkpoint_compat.py  L12  load_published_ocdbt | strict OCDBT restore |
| Sec.3 inference and public embeddings | baselines/phasecoder/extractor.py  L29  PhaseCoderExtractor.extract | release layout default, frame-major opt-in |
| Physical frame and ground truth | evaluation/locata.py  L17  source_coordinates | measured geometry, original sample clock |
| Physical frame and ground truth | evaluation/locata.py  L30  load_recording | measured geometry, original sample clock |
| Azimuth-bin audit | experiments/independent_phase_audit.py  L18  record | prespecified signed mapping, no-source counts as an error |
| Azimuth-bin audit | experiments/independent_phase_audit.py  L28  parity | prespecified signed mapping, no-source counts as an error |

### ArrayDPS

[Primary paper](https://proceedings.mlr.press/v267/xu25f.html)

Checkpoint  checkpoints/arraydps/model_ckpt.pt  •  SHA-256  34e10fb3f9e3ac08a15e996a260c8def03063f9f822b8536fe3eebee5af54d24

| Paper operation | Implementation | Execution status |
| --- | --- | --- |
| Released EMA loading order | vendor/arraydps/src/utils/setup.py  L9  load_ema_weights | actual separate.py reference driver, unmodified restore |
| Sec.3 released EDM prior and inference parameters | baselines/arraydps/run.py  L34  main | strict EMA, common 8 kHz signal, power-of-two padding |
| Release prior parameter graph | baselines/arraydps/run.py  L27  configure_inference_prior | release graph by default, pre-audit graph explicitly replayable |
| Algorithm 2 and Appendix C conditional gradients | vendor/arraydps/src/sampler_spatial_v1_reverb_iva_8kHz.py  L109  Sampler.get_score_rec_guidance | local overlay vs unmodified upstream, 400 steps |
| Algorithm 2 and Appendix C conditional gradients | vendor/arraydps/src/sampler_spatial_v1_reverb_iva_8kHz.py  L195  Sampler.separate | local overlay vs unmodified upstream, 400 steps |
| Blind RIR estimate by FCP | vendor/arraydps/src/FCP.py  L188  FCP_V1.forward | blind filtering and unpadded final reference image |
| IVA initialization | vendor/arraydps/src/IVA.py  L77  IVA.forward | Gaussian/T-ISS with projection back to mic 0 |
| Evaluation, target early+tail, ref mic | vendor/arraydps/separate.py  L91  run_inference | released code uses source references for benchmarking and optional trial stopping |
| Scale-fit SDR in release | vendor/arraydps/sdr.py  L10  calc_sdr | uncentered one-tap projection, separate from 512-tap BSS Eval SDR |
| Scale-fit SDR in release | vendor/arraydps/sdr.py  L107  batch_SDR_torch | uncentered one-tap projection, separate from 512-tap BSS Eval SDR |
| Appendix E.1 geometry and Section 4.4 scoring | experiments/independent_array_audit.py  L22  render | local 2-talker 3-mic scenes, independent PIT SDR and SI-SDR |
| Appendix E.1 geometry and Section 4.4 scoring | experiments/independent_array_audit.py  L112  score | local 2-talker 3-mic scenes, independent PIT SDR and SI-SDR |
