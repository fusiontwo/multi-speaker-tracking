# MCA estimated NSD and adaptation-prior equation validation

This is an executed, **qualified component integration**, not completion of MCA-DCF-DS. No ground-truth count, activity, identities, or segments enter inference. The original SC checkpoint's NSD branch is not verified as the independently trained RTM model. A poor result here cannot establish failure of the published MCA model.

## Inputs and source correspondence

The two development recordings were already selected as indices `[0,5]` of `configs/espnet_libricss_sc_dev_audio_only.json` before this extension: LibriCSS parent0, conditions0L andOV40. The existing audio-only SC initializer estimated8 global identities in each. Original PCM16 channel0 produces native Kaldi40-dimensional FBANK at10ms and eight actual100-dimensional i-vectors. Seven unchanged channels supply the previously executed author WPE/guided-cACGMM posteriors. GT is read only by evaluation and candidate-quality auditing.

| Operation | Source / implementation | Exactness boundary |
|---|---|---|
| Native MFCC/FBANK/i-vector | `kaldi_features.py`, author extractor and recipe | Original extraction numerics; default native Kaldi dither state disclosed |
| NSD network | `vendor/nsd_ms2s/local/model_S2S_weight_input_DIM.py` | Original network, strict531 tensors; SC branch's standalone training history unknown |
| 800-frame/100-hop windows | `session_nsd.window_starts`; original standalone NSD window function | Independent executed-source parity test, including its repeated tail window |
| Select active identities, top4 if needed | DCF `process_spk_num` and decoder lines1070–1072; `session_nsd.select_speakers` | **Local combination:** DCF selection is applied to standalone NSD10ms windows; not a released RTM decoder |
| Pad fewer than4 slots | Author CHiME7 training i-vector archive,1296 vectors | Real vectors, sampled without replacement using seed2026; all identifiers/hash saved; no zero/random embeddings |
| Global-identity aggregation | DCF selected-identity denominator | Padding discarded; absent selected identity is structural zero, with coverage saved |
| MCA Eq.10 | `adaptation_prior.combine_windows`, float64 frequency mean | Average posterior before threshold. Frequency and overlap means commute linearly; not predecessor fraction-of-bins VAD |
| Eq.11 | Spatial posterior >0.2 | Threshold from target paper; strict inequality is explicit |
| Eq.12 | More than one NSD probability >0.5 | 0.5 is the fixed diagnostic threshold, not a threshold reported by target paper |
| Eq.13 | `adaptation_prior.gate_overlap` | Spatial activity AND NOT NSD overlap; spatial/NSD identities need not align |
| Candidate audit | `experiments.adaptation_prior_analysis` | Post-inference GT audit only; initial SC identity mapping frozen |

The DCF decoder's last-window selection refers to `cur_frame` although the audio window starts at `total-window_len`. This adapter explicitly uses the actual final window extent. That correction and the combination of two source decoders are disclosed reconstruction choices. Padding uses the training archive, never its CHiME evaluation counterpart. The adapter is limited to LibriCSS until cross-dataset identity leakage is separately checked.

## Time alignment

A45s shift equals2812.5 native16ms hops. Rounding to an integer hop changes actual time. Each saved STFT frame retains its1024-sample acoustic support; decision cells span its center±128samples and are clipped to each physical window. The common partition contains all cell boundaries, window boundaries and NSD160-sample decision boundaries. Overlapping posterior probabilities are averaged on that exact partition. No microphone waveform is resampled, independently shifted, reordered or normalized.

**The target paper does not publish this decision-cell convention.** It is a qualified temporal reconstruction, not an assertion of source parity. The predecessor MATLAB VAD has a different stitching algorithm and remains separately archived. NSD's short unobserved tail (24.375ms/22.125ms) is excluded from the clean prior instead of presumed silent/nonoverlapping. All masks, coverage and boundaries are saved in `adaptation_v2/priors.npz`.

## Measured outputs and interpretation

1195 original-network windows (597/598) processed60377/60435 FBANK frames. There are474 per-utterance component records (158 utterances ×3 stages) and3934 candidate intervals with post-inference purity annotations. Frozen thresholds are unchanged after scoring. Both recordings share one parent; no population CI is estimated.

| Condition | Eq.10–11 retained speaker-s | Eq.13 retained speaker-s | Correct solo fraction before → after | NSD overlap precision / recall |
|---|---:|---:|---:|---:|
| 0L |322.608|321.830|99.960% →99.962%|0% / undefined (no GT overlap)|
| OV40 |448.872|443.112|68.001% →68.440%|29.234% /2.206%|

OnOV40, the gate removes1.96925s of correct solo speaker-time,3.37475s of target-present overlapping speech,0.384s of wrong-identity speech and0.032s of silence. It retains125.654441s of target-present overlap and14.183312s of wrong-identity speech. Thus the resulting estimated adaptation input is **not verified clean**. Correct identity during overlap is classified as contaminated for this purpose. These categories are disjoint speaker-time, not wall-clock duration. NSD falsely marks113.29s as overlap in0L; most of that does not intersect the conservative spatial activity.

Conventional zero-collar/overlap-including DER, with optimal session-global mappings, is65.420%/30.488% for the qualified NSD component and27.210%/42.243% for spatial frequency-mean decisions (0L/OV40). Clean-prior DER is saved only as a diagnostic: Eq.13 deliberately removes overlap and must not be ranked as a complete diarizer. The prior-quality comparison uses the initial mapping, without rematching after processing. No ASR, separation quality, adapted-model performance, acoustic-artifact labels or FLOPs are inferred from these activity outputs.

Candidate intervals are often short (per-speaker median durations0.104–0.336s, minimum2ms). The paper does not specify enough segment smoothing/length selection details to claim that sampling10 of these intervals reproduces its training data. No four-hour adapted corpus or five-epoch/KD result is claimed. Those need faithful segmentation, the independent teacher/RTM and trained MC weights. The candidate inventory documents this gap rather than silently applying a heuristic morphology rule.

Model-only CUDA time8.447/8.441s; full NSD preparation/load/inference/stitch31.806/31.217s; native frontend1.971/2.213s; posterior assembly8.303/8.315s. Allocated PyTorch peaks587007488/587137024bytes are not device-wide peak. Costs exclude the already separately measured SC and spatial stages, scoring, ASR and adaptation training. They are not end-to-end MCA RTF.

## Reproduce and inspect

Exact command arrays and logs are under `results/metrics/mca_estimated_nsd_dev/{000,005}/`. Completed numerical outputs reject overwrite. `frontend_command.json` creates the feature cache; `nsd_command.json` executes session NSD; `adaptation_v2_command.json` executes equations10–13. Use new output directories for reruns and propagate those paths to dependent commands.

```bash
.venv/bin/python -m baselines.mca_dcf_ds.session_nsd --frontend results/metrics/mca_estimated_nsd_dev/000/frontend --output NEW_NSD_DIRECTORY
.venv/bin/python -m baselines.mca_dcf_ds.adaptation_prior --spatial results/metrics/mca_estimated_spatial_dev/000/spatial --nsd NEW_NSD_DIRECTORY --output NEW_PRIOR_DIRECTORY
.venv/bin/python -m experiments.adaptation_prior_analysis
.venv/bin/python -m pytest tests/test_session_nsd.py tests/test_adaptation_prior_timing.py tests/test_adaptation_quality.py -q
```

Analysis reads the completed fixed paths. Supporting figure: `results/figures/mca_adaptation_prior_quality.{pdf,svg,png}`,600dpiPNG, vectorPDF/SVG, source CSV and English caption. Unit tests check original window enumeration, padding exclusion/global identity aggregation, exact half-hop alignment, frequency-mean semantics, GT category conservation and undefined recall. Runtime fixes remain in logs: initial archive validation rejected the author's1×100 text matrix before inference; it now flattens that known singleton axis. Initial equation-scoring lacked a run ID and was rejected; `adaptation_v2` is the metadata-complete rerun. Original failure logs are retained. The full suite belongs to `.venv`; a `.venv-gpu` collection attempt lacked analysis-only `faster_whisper` and is not reported as a passing suite.
