# Evaluation of the six active baselines

Local corpora are LibriCSS, MCoRec, NOTSOFAR and WOLF. Each model is qualified for its own output and supervision. RAISE was retired by the investigator. Earlier reports and checkpoints retain their original scope.

## Beyond DER

Complete paper reconstruction of the TA/EDA architectures and the loss variants named in the method. Unpublished frontend choices are documented. Four local, development-averaged TA/EDA and hybrid configurations. The operating point for the unregularized TA is bound to its exact checkpoint and NOTSOFAR development split.

Real waveform to local speaker activity and count. Updated inference CLI exercised on MTG_32000. NOTSOFAR, 129 meetings and 29,777 turns. TA DER 95.35% with activity 0.50 and 67.83% at the development threshold. Archived hybrid alpha=1 and alpha=2 DER were 72.23% and 70.42% at their native thresholds.

Activity posteriors of the local TA seldom crossed 0.50. The frame clock discrepancy was at most 2.625 ms. Full-session optimal ID matching was applied. Bound the development operating point to dataset and checkpoint. First-stop existence threshold remains 0.50.

Four local 150-epoch stages, each 2,400 updates. Measured training loop time per stage 32.7–127.1 min. Local 128 train meetings, distinct development groups. Author-scale GPU time unknown. Original 80,000 h simulation pretraining or corresponding initialization and exact author frontend remain unavailable.

## MCA-DCF-DS

Partial full-system equivalence. NSD-MS2S, IPD, Conformer masks, MVDR, SI-SSD, guided cACGMM, synthesis and distillation have code. The independent RTM teacher is unresolved. SC predecessor initialized the local NSD and shared Conformer trunk. The 12.8 s four-speaker replacement was selected on validation scenes disjoint from training; controlled source identities and real-session output were checked separately. The local teacher and student have separate provenance.

Real microphone to SC, native NSD, four masks, original seven-channel MVDR and stored waveforms traced on one meeting. Test results below identify which weight qualifies. Passed the controlled single-, two- and four-target tests. After repair, mean fixed-target SI-SDR 3.68 dB versus -5.52 dB before repair and raw -5.51 dB on 6 validation scenes and 36 targets. On four full continuous outputs tcpWER is 144.93% with 1,833 insertions and cpWER is 143.12%. Matched raw tcpWER 47.17%. Historical failed separated tcpWER 230.05% is retained as a fault diagnosis. All comparisons cover one previously examined meeting. With the DCF-DS RTTM export and identical estimated segments (228 clips), tcpWER is 26.00% on separated audio and 38.64% on the matched microphone. In the frozen independent meeting MTG_32264 (207 estimated clips, 1591 words), raw tcpWER is 49.03% and separated tcpWER is 36.27%.

All 23,305,077 cells favored an unsupervised noise output. Winner-take-all replaced every speech mask with the same floor, propagating through covariance, MVDR, synthesis and WAV. Preserve enrollment order up to capacity and anchor the last full window at the recording end as in the DCF-DS reader. Fit the noise output to labeled native noise, then jointly optimize the full-width MC and NSD. Preserve trained SC input and output meanings and validate common-frequency projection parity. Real recognition requires a passing controlled test.

Corrected full model used 12 original train and 12 development windows, 20 epochs, 240 updates, 6.1 min on the shared RTX 5080. Paper used about 1,000+700 h simulation, 20 training and 5 adaptation epochs. Full GPU time unmeasured. The scored branch runs unadapted NSD on the reference channel. Published all-channel posterior fusion, session adaptation with an independent RTM teacher and paper-selected MC weights are outside this measurement. Local training has few scenes, and its source and enrollment distribution differs from meetings.

## SpatialNet

Official Small/Large narrow-band and cross-band blocks, separation frontend and supervised pipeline. Local supervised Small weights, resumed from 2,100 updates with original optimizer, sampler and room simulation. Large has an eight-update checkpoint. Use the registered epoch validation for the current Small condition.

Native seven-channel mixture to two separated waveforms and original BLSTM/Kaldi ASR. At the same raw-development LM setting, LibriCSS session0 WER on 544 utterances and 10,798 words was 24.96% raw, 23.49% at 2,100 updates and 19.43% at 10,000 updates. The development-selected 33-point grid yielded 19.37%. Stream selection uses the reference. All six recordings share one parent.

The 2,100-update test comparison gave no clear fixed-stream advantage across nine parent meetings. Resume exact training state to 10,000 updates. Stop immediately after development ASR and scheduler checkpoint.

20,000 simulated mixtures at batch two for epoch one. Native room simulation, 460-hour source inventory, REVERB noise and LibriCSS development WER. The original stopping epoch and author GPU time are unknown. A full validation-selected ten-epoch average, a well-trained Large model, and independent held-out performance for this epoch remain open.

## PATSE

Paper reconstruction of the TIGER backbone, MCFF, DOA encoder, conditioner, extraction and 4 s / 2 s target-preserving session inference. Weight parity with an author PATSE is unknown. Locally supervised PATSE after 2,152 real optimizer updates over 71 simulated rooms, starting with TIGER weights. No author PATSE checkpoint. All 2,593 exported tensors were checked against the native optimizer checkpoint.

Real four-channel measured LOCATA array plus oracle target direction to target waveform and dry-reference eSTOI. Static measured-direction LOCATA, 13 eval recordings and 39 targets. Raw eSTOI 0.183, 28-step 0.179, 2,152-step 0.252. Gain +0.069, 95% recording-bootstrap interval +0.058 to +0.081.

Earlier qualification loaded a 28-update checkpoint. A much longer trained room milestone had already been saved. Export the 71-room milestone and verify all 2,593 tensors against the native training checkpoint.

2,152 supervised updates, 3.18 h of measured room processing. Paper needs 50 h train and 6 h validation with source, target activity and geometry. Full training wall time unreported. Four local corpora lack confirmed speaker-specific target DOA. The author target-model checkpoint and full training equivalence remain unresolved.

## PhaseCoder

Official JAX spatial encoder, geometry embeddings, STFT representation and three localization heads. Official pretrained JAX parameters, all 95 leaves restored.

Real synchronized array waveform to localization distributions and 256-dimensional embedding. Local NOTSOFAR identity transfer 52.52% on 12,778 probes from 129 meetings. Local physical DOA error lacks position labels.

Physical direction labels and sufficient ordered array metadata are missing in the local localization task. Existing official checkpoint and inference preserved.

Pretrained inference requires zero additional GPU training hours. Local transfer uses nominal geometry. Local absolute azimuth, elevation and distance accuracy need calibrated geometry and source positions.

## ArrayDPS

Official learned prior, blind room-filter estimation, posterior sampler and reference-channel reconstruction. The released effective and paper parameter profiles are tracked independently. Official pretrained anechoic waveform EMA, 434 tensors restored.

Microphone mixtures to blind room-filter estimates, separated audio streams and matched-bandwidth ASR. NOTSOFAR one 4 s two-speaker example. Raw cpWER 10/20 and separated cpWER 19/20. Sampler RTF 10.37. LibriCSS diagnostics cover 10 development excerpts from one parent session.

A verified source count and crop were supplied. Aligned clean references for recording-level native SI-SDR are unavailable. Existing 434-tensor EMA and 400-step inference preserved.

Pretrained inference requires zero additional GPU training hours. The original prior would require LibriTTS and 840,000 updates if retrained. Source counts are input conditions. Sample sizes limit generalization. Author retry rule uses reference quality.

## Integrity of real-meeting outputs

At the corrected inference entry point all four real-meeting waveforms differ. The noise mask won 8,943,548 of 22,896,216 T–F cells (39.1%). All 56 windows were traced through covariance and synthesis. Diagnostic parity with stored float PCM was exact.

The three-stream historical damage examples use a separate checkpoint. The native replay covers 4 device recordings. Each waveform and collapsed local window is listed in mca_lineage/separated_audio.json.

## MCA separation fault and acceptance

The original 57-window replay exactly recovered the archived PCM samples. Four independent raw masks collapsed at WTA in all windows. 2,913 insertion errors contributed to 3,292 errors on 1,431 reference words. The failed-run score is retained for diagnosis.

| Weights | Speakers | Mean gain (dB) | Fixed IDs | Acceptance |
| --- | --- | --- | --- | --- |
| before | 1 | -0.04 | 1/1 | pass |
| before | 2 | -0.01 | 1/2 | fail |
| before | 4 | -0.01 | 1/4 | fail |
| noise | 1 | +0.00 | 1/1 | pass |
| noise | 2 | +0.03 | 1/2 | fail |
| noise | 4 | -0.02 | 1/4 | fail |
| transfer | 1 | +12.72 | 1/1 | pass |
| transfer | 2 | +18.40 | 2/2 | pass |
| transfer | 4 | +14.25 | 4/4 | pass |

Each condition has one 12.8 s simulated scene with a common overlap interval, separate enrollment recordings and known input identities. Positive target gain is measured against channel zero for the identical samples. The ideal-mask results in downstream_control.csv isolate the beamformer.

![mca_repair/fixed_identity](../figures/mca_repair/fixed_identity.png)

Fixed-identity separation on a four-speaker synthetic development mixture. Each cell shows SI-SDR for one estimated output against one known source during the same 4.8 s overlap. The diagonal pairs each enrollment with its target. The native continuous decoder, source waveforms, microphone geometry, noise and sampling interval are identical in both panels. Values below the color scale are printed in full. This is one functional test of the local weights.

## Recognition after estimated RTTM export

The original DCF-DS writer cuts each speaker stream at the estimated RTTM boundaries and peak-normalizes each clip. The identical operation was applied to the raw-microphone control. Native Whisper Large-v3 transcribes each clip and the scorer restores the absolute meeting clock. No reference segments enter the decoder.

| Meeting | Signal | Time-order WER (%) | tcpWER (%) | Ins | Del | Sub | Duplicate pairs | Ins with duplicate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32000 | raw | 39.97 | 38.64 | 136 | 207 | 210 | 130 | 42 |
| 32000 | separated | 32.84 | 26.00 | 105 | 190 | 77 | 21 | 15 |
| 30932 | raw | 47.31 | 92.86 | 497 | 757 | 177 | 185 | 184 |
| 30932 | separated | 41.60 | 82.28 | 393 | 777 | 98 | 11 | 12 |
| 32264 | raw | 44.88 | 49.03 | 366 | 163 | 251 | 392 | 185 |
| 32264 | separated | 35.26 | 36.27 | 236 | 201 | 140 | 106 | 75 |

MTG_32000 (previously inspected, exploratory) has 228 identical raw/enhanced crop boundaries and 1431 organizer reference words. The upstream roster has 4 estimated tracks for 4 reference speakers. Among 1431 normalized timed reference words, 6 midpoints were outside all exported intervals and 82 fell only on other tracks. In 4 of 173 annotated solo intervals the strongest other output matched or exceeded target power before peak normalization.

MTG_30932 (development replication) has 119 identical raw/enhanced crop boundaries and 1541 organizer reference words. The upstream roster has 2 estimated tracks for 7 reference speakers. Among 1541 normalized timed reference words, 6 midpoints were outside all exported intervals and 694 fell only on other tracks. In 0 of 87 annotated solo intervals the strongest other output matched or exceeded target power before peak normalization.

MTG_32264 (held-out final) has 207 identical raw/enhanced crop boundaries and 1591 organizer reference words. The upstream roster has 4 estimated tracks for 4 reference speakers. Among 1591 normalized timed reference words, 1 midpoints were outside all exported intervals and 134 fell only on other tracks. In 2 of 120 annotated solo intervals the strongest other output matched or exceeded target power before peak normalization.

Duplicate pairs contain equal normalized tokens in different streams with intersecting ASR word intervals. Some are genuine simultaneous words. The final column counts unique official insertions in such pairs. Chronological WER pools speakers by word onset. tcpWER uses optimal session speaker assignment and a five-second collar. Evidence and per-token edit ledgers accompany each score.
