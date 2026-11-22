# PhaseCoder — official pretrained inference audit

Sources: [PMLR paper](https://proceedings.mlr.press/v306/dementyev26a.html), [official code](https://github.com/google-deepmind/phasecoder). Commit `7db2e47c4653041d5a526236f6f61e44debf3efa`. The actual JAX/NNX model and published checkpoint are used, not a PyTorch substitute. The four requested local datasets lack verified source-localization targets for an original-task score. A separately acquired LOCATA release supplies measured coordinates and labels; its completed evaluations and unresolved input/label contract are documented in `docs/phasecoder_locata.md` and `docs/phasecoder_transfer.md`.

## Architecture and tensor specification

16 kHz waveform [B,L,M]; paper snippet L=4000 (250 ms). Official feature extractor uses a 256-point STFT and hop128, yielding 33 frames for that snippet. `utils.get_mag_phase_features` produces [B,33,129,2M]; per-microphone 258-dimensional magnitude/phase vectors project to D256. Sinusoidal frame and microphone-geometry encodings inform five Transformer blocks, four heads, FF width256, one CLS token. Heads output azimuth [B,38], distance [B,13], elevation [B,18] probabilities and an embedding [B,256]. Angular/distance classes include special no-source bins; never decode a no-source bin as an angle.

## Method–code correspondence

| Paper mechanism | Official source | Validation |
|---|---|---|
| Magnitude/phase feature extraction | `phasecoder_jax/utils.py:get_mag_phase_features` | 250 ms shape [1,33,129,8] with 4 mics |
| Spatial/microphone encoding | `phasecoder_model.py:arbitrary_mic_geometry_embeddings`, `mpe_modulation` | Exact upstream README tetrahedral fixture |
| Frame encoding, CLS and Transformer | `phasecoder_model.py:PhasecoderModel`; `model_transformer.py` | Official unmodified forward |
| Localization heads and embedding | `PhasecoderModel.__call__`, `checkpoint_utils.eval_step` | Finite [1,38]/[1,13]/[1,18]/[1,256] arrays saved |
| Published weights | `checkpoints/v1` | 95 leaves restored, exact names/shapes; tree SHA recorded |
| Three weighted classification losses | `baselines/phasecoder/train.py:objective` | 1/1/.5 on official azimuth/elevation/distance logits. Backward, optimizer restoration and stage transition executed on a disposable fixture |
| Downstream multimodal LLM integration | not implemented | Outside current spatial-encoder inference validation |

Training in the paper uses a large simulated RIR/audio corpus with variable geometry (3–8 microphones), followed by distractor/noise augmentation. The supervised trainer implements the two-stage schedule and AdamW. The original 670k+30k updates at batch 512 on eight TPU v5p devices were not rerun. No smoke result is evidence of localization accuracy or the downstream LLM task.

## Checkpoint compatibility and deviations

The public loader failed with the installed modern Orbax metadata/state interface; the failed traceback is retained. `checkpoint_compat.py` opens the original OCDBT tensors with TensorStore, checks every array name and shape, then updates the exact official NNX model. All 95 expected leaves are required; there is no random fallback or partial loading. The deterministic positional array has published float32 storage versus a NumPy float64 initialization; the published dtype is retained. This is a checkpoint-format compatibility change, not a model change. Source/mic-token flattening conventions are retained even where they merit a separate upstream review.

`results/logs/phasecoder_smoke.json` and `.npz` contain the executed seed2026 synthetic-noise test, output probabilities and embeddings. The coordinates are explicitly the official README STARSS23 example and are not assigned to any local recording. First-call and warm model timings are CPU microbenchmarks, not end-to-end real-recording RTF.

## Real input contract

**Update:** original measured-coordinate LOCATA task1/2 evaluation has now run on all31public NAO recordings, with771complete250msframes. Four separate channel/MPE ablations and a development-only post-hoc input/label-contract diagnosis also ran. See [full LOCATA equation/code map, acquisition audit and unresolved decoding details](../phasecoder_locata.md). This does not resolve the exact training amplitude/angle contract or reproduce the paper table; the following NOTSOFAR sections still correctly lack local DOA labels.

`run.py --input AUDIO.wav --geometry GEO.json --output RESULT.json` requires 16 kHz audio and JSON `{positions_m: [[x,y,z],...], source: "authoritative provenance"}` in exact audio channel order. It rejects missing geometry and sample-rate mismatch. All three requested localization metrics remain unavailable without ground-truth angles/distances. The actual microphone count must fit the intended model regime; larger/unseen arrays must be labeled out of distribution. Absolute loudspeaker locations cannot be inferred from the fact a recording is seven-channel.

## Executed real-audio embedding diagnostic with published nominal geometry

A subsequent web/source search found Microsoft's [ordered NOTSOFAR geometry function](https://github.com/microsoft/NOTSOFAR1-Challenge/blob/main/utils/mic_array_model.py). It states that coordinate order matches WAV order, but retains `TODO: finalize these numbers` for orientation. The exact function (center plus six perimeter microphones,4.25cm radius) is used with centimeter-to-meter conversion in a **separate nominal-geometry profile**. It is not represented as independently surveyed/calibrated geometry. The original dataset manifest's unknown source DOA remains null.

`experiments/phasecoder_probe.py` executes the unchanged95-leaf checkpoint on3,886 real250ms/7channel snippets, from first-half solo enrollment and second-half probes in six NOTSOFAR dev meetings. Mean-pooled256-dimensional embeddings are classified by cosine nearest speaker prototype. Magnitude/IPD/ILD/SCM comparators use identical complete-snippet samples (up to2s/utterance); trailing partial snippets are discarded for every comparator. This is a new controlled cross-task diagnostic, distinct from the earlier feature-only probe and from original localization.

Actual539 probe utterances: PhaseCoder284correct (52.69%), IPD307 (56.96%). Paired session-bootstrap difference −4.27percentage points,95%interval[−6.55,−1.94] with only six clusters. PhaseCoder uniquely succeeds versus IPD on21utterances; IPD uniquely succeeds on44. The two-feature oracle union is328/539 (60.85%); this is an analysis upper bound, not an implemented policy. No broad superiority/inferiority claim about the original localization model follows from this identity classifier and provisional geometry.

All per-snippet head probabilities/embeddings, sample intervals, original channel paths, geometry source/commit/hash, classification records and costs are retained in `results/metrics/phasecoder_probe`. Figure: `phasecoder_nominal_geometry_probe`. DOA/elevation/distance errors remain unavailable because no source-location ground truth is supplied. `run.py` remains the independent original-model inference entry point.

## Frozen full development/test meeting cohorts

The original diagnostic settings were frozen before test inference in `configs/phasecoder_probe_all_dev.json` and `configs/phasecoder_probe_all_test.json`. Every eligible annotated meeting with a complete seven-channel device was run, choosing the first such device in manifest order: development36meetings/4,638probes and test129meetings/12,778probes. They are disjoint meeting sets, with no model/threshold/classifier tuning on test predictions. Within each test meeting, GT first-half solo speech still supplies enrollment; this is not blind discovery or the original localization benchmark. All three localization heads and every snippet embedding remain saved.

Full test accuracy: magnitude39.22%, IPD53.21%, ILD49.62%, SCM38.50%, PhaseCoder52.52%. Paired PhaseCoder−IPD is−0.689percentage points,95%meeting-cluster bootstrap interval[−1.518,+0.180] using2,000replicates/129clusters. The interval includes zero; the larger test cohort does not establish a directional aggregate difference. The original6-meeting development difference must not be generalized as a test conclusion. Test PhaseCoder-only correct793, IPD-only881, both5918; GT-aware union7592/12778=59.41%. This is descriptor complementarity in an oracle-enrolled identity diagnostic, not recovered speech or a working selector.

Only3,038/4,638dev and9,555/12,778test probes have an enrolled target prototype. The closed-set classifier cannot identify the remaining targets. Primary scores retain all probes. A separately labeled post-hoc descriptive stratification keeps only already-enrolled targets: test PhaseCoder70.24%, IPD71.16%; it does not change any prediction or select a better threshold. This availability confound is shown explicitly alongside overlap. Source audio support is identical across features; overlap covariate is measured before truncating the final partial250ms snippet, as originally frozen.

`results/metrics/phasecoder_full_probe/summary.json`, three `phasecoder_full_*` figures, per-meeting and enrolled-only CSVs preserve all numbers and confidence intervals. Dev/test inference ran concurrently on CPU; saved runtimes are execution evidence, not controlled comparative efficiency. Earlier539-probe results remain separate. An older completion-status string says `development_probe` even in the test artifact; the explicit `split:test`,129-session cohort and frozen protocol govern its identity. No inference outcome was altered to repair that metadata wording; the generator now uses a split-neutral status string.

### RSL2019 geometry and original directory evaluation

| Source element | Executed code | Check |
|---|---|---|
| Manufacturer's XY component locations and the corpus angular convention | `experiments/respeaker_geometry.py::geometry` | Original EAGLE board, same-side USB and headphone jack positions, physical corpus labels MIC1–MIC4 |
| Microphone order and spherical path-length delay | `experiments/respeaker_geometry.py::expected`, `measure` | All 24 permutations in 16 calibration and 20 independent check recordings; 0.376-sample median held-out residual |
| Actual four raw PCM channels, magnitude, phase, coordinate embedding and three heads | `experiments/rsl_test_localization.py::evaluate` | ReSpeaker six-channel factory firmware documents raw columns 1–4. All 95 released parameter leaves; per-frame embeddings and class probabilities retained |
| Physical azimuth, distance, elevation interpretation | `experiments/rsl_test_localization.py::summarize` | Signed and unsigned angle mapping, abstentions, distance and explicitly candidate elevation decoding; full test-directory inference and strict subset identity tracked independently |

The original release contains both four-channel ordinary speech WAVs and six-channel explicitly named test recordings. The former supplied independent channel-order checks. The two early test files provided 323 VAD-positive frames. See [source checks and results](../measured_recovery_followup.md).

Encoder training uses the official waveform features, variable-geometry embeddings and head projections. The native official forward returns probabilities plus its pre-head embedding. The trainer applies the same three published dense layers to that embedding for numerically stable log-softmax cross entropy. Only NNX parameters enter AdamW; deterministic position-encoding buffers are excluded. Clean training caps the 1.5M-step cosine schedule at 670k updates. Stage two uses a new 30k-step cosine schedule and resets optimizer moments as a documented local choice. The software fixture executed one clean update, resumed for one more, verified a changed azimuth kernel and transferred the model into stage two. Stage-two input can include an aligned distractor, with the published SNR range and independent dropout. [Protocol and local choices](../../baselines/phasecoder/README.md) · [Verification log](../../results/logs/phasecoder_supervised_encoder_contract.log)
