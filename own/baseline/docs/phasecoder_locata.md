# PhaseCoder: measured-coordinate original-task evaluation

This extension uses the **unchanged released JAX model and all 95 checkpoint leaves**. It adds a read-only LOCATA adapter and an explicit evaluation protocol. It is separate from the NOTSOFAR oracle-enrolled identity diagnostic. It does **not** assert that unspecified details of the paper's Table 1 have been reproduced.

## Primary sources and acquisition

- [PhaseCoder paper](https://proceedings.mlr.press/v306/dementyev26a.html), §4.1 and Appendix B.
- [Released model and demo](https://github.com/google-deepmind/phasecoder), commit `7db2e47c4653041d5a526236f6f61e44debf3efa`.
- [LOCATA final release](https://zenodo.org/records/3630471), DOI `10.5281/zenodo.3630471`.
- [Official LOCATA documentation](https://www.locata.lms.tf.fau.de/files/2020/01/Documentation_LOCATA_final_release_V1.pdf), §§4–7, saved beside its text in `docs/sources/phasecoder_localization/`.
- [Official LOCATA reader](https://github.com/cevers/sap_locata_io), pinned checkout in `vendor/locata_io`; `get_truth.m` and `mycart2sph.m` clarify the native array-relative convention.
- [GI-DOAEnet predecessor](https://github.com/BaekMS/GI-DOAEnet) provides model inference but no verified PhaseCoder benchmark preprocessing or label bounds. It is not substituted for PhaseCoder.

`scripts/fetch_locata.py` reads the original ZIP64 central directories over checked HTTP byte ranges. Only `task1`/`task2` `benchmark2` members are extracted. Each member is checked against its original ZIP CRC32 and hashed with SHA256. Published **complete-archive MD5 checksums are not verified** by a partial download. File content is not modified. Archive listings and `data_external/locata/acquisition.json` preserve paths, compressed sizes, checksums and final-run byte requests. Interrupted slower transfer logs are preserved separately; the final audit verifies previously cached members again.

The original directories contain **5 dev + 26 eval recordings: task1 16, task2 15**. The paper states 16 + 14. No missing inclusion rule has been guessed, and no recording is removed to match the reported count. The archive also includes task2 scenes with more than two source files; activity is taken from the actual annotations.

## Input and coordinate contract

Audio is 48 kHz, 12 channels, floating-point WAV. The independent baseline uses zero-based channels 0–7, preserving their order. `resample_poly` applies the same 48→16 kHz filter to all channels, without per-channel alignment, gain normalization or mixing. Every complete 250 ms frame from sample zero is inferred, including silence; the final partial frame is not padded and its duration is recorded.

Audio timestamps must match sample count and be uniform to 1 microsecond. Static-task microphone coordinates must be constant to 1 nanometer in the provided files; unexpected movement stops evaluation rather than inventing an alignment. The actual first-eight global Cartesian microphone positions feed the original MPE function, which subtracts their centroid internally. Ground truth follows Appendix B Eq.6–10 in **the same global coordinates**, with +x-zero azimuth, horizontal-zero signed elevation, and Euclidean distance. No estimate-dependent rotation is fitted. These angles differ from LOCATA's native array-local +y-zero azimuth and zenith-angle elevation; native labels are not compared directly to global model predictions.

Source position is interpolated at each frame midpoint using supplied timestamps, without extrapolation. The static source labels remain constant in these tasks. Array-specific `VAD_benchmark2_<source>.txt` includes propagation/processing delay according to official §5; dry-source VAD is not substituted. VAD is used **only to select scoring frames**, never model inputs. Primary active-source definition is at least half the frame; any positive activity is a predefined sensitivity profile. These are explicit local choices because the paper's speech detector is not released.

## Equation / code correspondence

| Original element | Executed implementation | Verification / qualification |
|---|---|---|
| Multichannel magnitude/phase STFT, tokenization, Transformer, three heads | Unmodified `phasecoder_jax/utils.py`, `phasecoder_model.py`, `checkpoint_utils.eval_step` | All 95 released weight leaves; saved full probabilities and 256-D embeddings |
| MPE geometry from centered Cartesian positions | Original `arbitrary_mic_geometry_embeddings` | Physical microphone ordering from original WAV/metadata; no nominal geometry assumption |
| Eq.6 centroid; Eq.7 azimuth; Eq.8–9 elevation; Eq.10 distance | `evaluation/locata.py::source_coordinates` | Unit tests for translation invariance, known directions, wraparound |
| Eq.11 discretization | 37 spatial azimuth values including both 0° and 360° | README supports 37 + no-source, but released Colab uses endpoint=False; both outputs reported |
| No-source class | Last index of each released head | Abstentions count as incorrect; conditional MAE always paired with coverage |
| MAE / Acc@10, 250 ms nonoverlap, first8 channels | `experiments/phasecoder_locata.py`, `experiments/locata_analysis.py` | Includes all public recordings; original VAD/matching/subset details unresolved |

## Unresolved physical label mappings

The Colab azimuth code uses `linspace(0,360,37,endpoint=False)` (~9.73° spacing), whereas Eq.11 plus README's 37 spatial 10° bins implies `endpoint=True`. Both profiles are frozen before scoring. Neither is chosen because of observed accuracy. They differ by almost 10° at the highest spatial index.

For distance, README says 12 physical labels spanning 0.1–6.0 m plus no-source. Eq.11 reconstructs 12 endpoint-inclusive values. Colab instead constructs 13 values including the nominal no-source index, without guarding that class. Both spatial-index interpretations are retained as **qualified decoding alternatives**, with the last no-source class excluded from physical error. Conditional distance error is scored only on a single active source; it is not assigned to whichever source happens to fit the prediction.

Elevation has 17 spatial labels plus no-source. Released code/README do not specify their physical minimum/maximum, and Appendix B's signed elevation differs from the zenith convention shown elsewhere. Raw elevation probabilities, predicted bins, and both GT signed/zenith angles are saved. A degree error is **not fabricated from guessed label bounds**. This remains an unreproduced item.

## Metrics and simultaneous sources

Every inference frame has a retained record, including original sample indices, source activity fractions and physical coordinates. Each angular head returns **one** prediction. For multiple active sources, the nearest-source match is a **GT-aware association diagnostic**. At most one true positive can be assigned; active-source recall divides that match by the total number of active sources. A direction close to two speakers cannot count twice. This distinguishes detecting one dominant direction from recovering all simultaneous speakers.

No-source predictions count as wrong for Acc@10. Finite-angle MAE is conditional on a spatial prediction and must be read with the reported abstention rate. An explicitly labeled auxiliary metric assigns abstention the maximal circular error of 180°. Silence false detections are reported separately. Confidence intervals resample whole recordings (2,000 replicates, seed 2026), never independent frames; one-recording cells have no cluster interval. Original environments/speakers can be shared across recordings, so these intervals do not establish out-of-room generalization.

## Separate channel / encoding ablations

`configs/phasecoder_locata_ablation.json` specifies first2, first4, full12 and zero-MPE8 profiles. All use unchanged weights; none is a retrained no-spatial baseline. Two and twelve microphones lie outside the trained 3–8 range. Zero-MPE8 removes microphone positional encoding while retaining raw multichannel phase and magnitude, so it is not “no spatial feature.” One microphone makes the original centroid radius zero and its angle computation undefined; no substitute embedding is invented. Ground truth is recomputed about each subset centroid, and every profile uses identical original frame support.

## Commands and outputs

```bash
.venv/bin/python scripts/fetch_locata.py --download
OMP_NUM_THREADS=4 .venv-phasecoder/bin/python -m experiments.phasecoder_locata --split dev
OMP_NUM_THREADS=4 .venv-phasecoder/bin/python -m experiments.phasecoder_locata --split eval
.venv/bin/python -m experiments.locata_analysis
OMP_NUM_THREADS=4 .venv-phasecoder/bin/python -m experiments.locata_ablation
```

The runner refuses to overwrite results. Protocol locks are written before model loading/inference. Output: `results/metrics/phasecoder_locata/{dev,eval,analysis}` and `results/metrics/phasecoder_locata_ablation`. Logs retain failures as well as completed runs. Figure code writes measured data CSV, English captions, PDF/SVG and 600 DPI PNG. CPU runtimes include stated I/O/JIT boundaries; FLOPs and GPU memory are null when not measured.

RSL2019's public 18.45 GB archive was located at [Zenodo 4925958](https://zenodo.org/records/4925958), but the paper's 80-test recording preprocessing/split mapping is not established by that archive description. No RSL metric is claimed here.

## Executed results and post-hoc contract diagnosis

All31recordings /771complete frames ran;540frames have majority-VAD speech (81dev/459eval). All4predeclared ablations also ran on the same771frames each. The frozen unsigned-grid profiles give **zero Acc@10**. The original8-channel model emits no-source on74/81dev and389/459eval speech frames. This is retained as a failed reproduction attempt, **not evidence that the published method cannot localize speech**: the input/label contract is not settled.

`experiments/locata_contract_diagnostic.py` is explicitly **post-hoc and dev-only**, motivated by these failures. It applies one common scalar `0.9 / peak` to the retained complete-frame recording (preserving interchannel level ratios, phase and timing), and separately tests a signed `[-180,180]` grid motivated by the range of Appendix B `atan2`. Neither is established as the original training protocol. Original-gain signed decoding gives6/81correct with74abstentions; common-gain unsigned decoding remains0/81; the combination gives66/81correct (81.48%),3abstentions,conditional nearest-source MAE7.54° on78nonabstaining frames. This supports an input/label-contract hypothesis; the original diagnostic itself did not rerun eval. A subsequent separately frozen exploratory transfer is now executed and documented in [phasecoder_transfer.md](phasecoder_transfer.md); previous unsigned eval outputs had already been inspected. It is not an unbiased test improvement or a new model.

A source audit also finds that the released model flattens audio as frame-major/microphone-minor but uses `repeat(each microphone embedding, num_frames)` for MPE. At8mics×33frames, only12.5% of positions pair with their own microphone index. This differs from the paper's description of microphone-specific patch encoding. **The original code remains unchanged**, because the actual checkpoint's training implementation is unknown; no corrected-MPE performance is claimed. Full upstream history was fetched and inspected; no released training-label/preprocessing implementation was found.

The424downloaded members (2,036,503,423bytes) pass ZIP CRC andSHA256 checks. Independent SciPy/SoundFile WAV reads are sample-identical, and joint multichannel resampling exactly equals applying the same filter individually. Tests cover coordinate translation, wraparound, no-source penalties and one-match-only source coverage. Logs and `locata_validation.json` preserve these checks.

An isolated batch1warmCPU microbenchmark on a real250ms/8channel frame measures features+model median8.304ms over20synchronized calls. XLA HLO estimates4,617,602,560model floating-point operations and4,531,111feature operations; these are compiler estimates, not measured hardware FLOPs or full-pipeline cost. GPU memory is unmeasured because this execution used CPU. Raw cost analysis, timings and scope are in `cost_microbenchmark.json`. Earlier whole-recording ablation timings overlap initial plotting work and are not used to rank speed.

Figures `phasecoder_locata_localization` and `phasecoder_locata_source_coverage` retain the unsuccessful frozen outputs. `phasecoder_locata_contract_diagnostic` shows the original abstention/ablation result and separately labels the post-hoc diagnostic. These are reproduction diagnostics, not new failure-mechanism Observations. No failed experiment was removed to satisfy a completion label.

## Complete RSL2019 native test and repeated-position evaluations

The publisher MD5 and 18,450,132,997-byte compressed size match the recovered original archive. Its 26,375 file members include 80 named test waveforms. The native JAX encoder processed six-channel recordings using physical microphone columns 1–4. The four original conditions each have 20 nominal target positions. All three model heads, embeddings, per-recording prediction hashes, activity decisions and frame-level results are retained. [Original distribution](https://zenodo.org/records/4925958) · [Verified archive](../results/metrics/rsl_release_inventory/complete.json) · [Native experiment](../results/metrics/phasecoder_rsl_test/whole_test_directory.json)

On the 12,220 frames that pass the fixed activity rule, raw PCM yields 74.53% Acc@10 using the registered signed-angle mapping. Scaling the four channels together gives 77.42%. The paired change is +2.90 percentage points (recording bootstrap 95% interval +2.29 to +3.49). The number of abstentions falls from 1,367 to 371. Applying the released Colab display coordinates literally to the same head instead gives 0.18% and 0.33% respectively. A degree label in the corpus, an array orientation and a display angle require a defined common coordinate system to compare a reported paper score. Physical elevation labels for these recordings and the exact PhaseCoder paper evaluator remain unresolved. [Changed frame decisions](../results/metrics/phasecoder_rsl_test/gain_whole/summary.json) · [Colab decoding](../results/metrics/phasecoder_rsl_test/colab_whole/summary.json)

On raw audio, laptop obstruction 0.5 m from the array coincided with a 34.70-point drop in Acc@10 relative to undisturbed speech at the same position (20 matched pairs, 95% position-bootstrap interval −47.94 to −22.53). The cardboard contrast was −0.33 points (−6.44 to +4.68). The phone-babble contrast was +4.21 points (+1.97 to +6.45). The source README says the laptop angle varied with the speaker position. Its exact pose, the interference SNR and obstruction timing are unavailable. This single-target corpus does not measure recovery of overlapping speakers. [Author condition definitions](../data_external/rsl2019/RSL2019/test_data/Readme.txt) · [Matched-position scores](../results/metrics/phasecoder_rsl_test/original_conditions/summary.json)

A separate cohort repeats the same recorded utterance at 144 physical positions (72 directions, two distances). On 974 active frames, signed Acc@10 is 90.55% on raw audio and 99.49% under common peak gain. These position measurements share their lexical content. They must not be counted as 144 independent speakers or utterances. [Repeated-position results](../results/metrics/phasecoder_rsl/all_positions.json)

## Actual channel subsets on the verified test archive

The registered set comprised all 15 nonempty subsets of the four physical microphones. The vendor encoder computes angles after subtracting the retained array centroid. Each of the four singletons has radius zero, and the released elevation calculation divides by this radius. We ran all four singletons on the same 16 real active frames. Every azimuth, distance, elevation and embedding output was nonfinite. These four conditions are marked unavailable. The complete cohort includes 11 scored subsets, 80 recordings and 12,220 shared active frames. [Original single-microphone outputs audit](../results/metrics/phasecoder_rsl_test/channel_subsets/unavailable_singletons.json) · [All scored channel choices](../results/metrics/phasecoder_rsl_test/channel_subsets/scores/summary.json)

In original PCM, the full array supplied 9,107 correct directions. The four triplets achieved 0.39–0.81% accuracy and abstained on 10,310–11,185 frames; the full array achieved 74.53% and abstained on 1,367. Choosing the best subset independently for each recording did not increase the number of correct frames. Choosing with reference labels at every frame gave 9,111 correct. These results use the original model and the registered signed-angle convention in a single-target transfer experiment. The paper’s Table 6 used 512 synthetic geometries. [Measured frame decisions](../results/metrics/phasecoder_rsl_test/channel_subsets/scores/decisions.csv.gz) · [Physical microphone subsets figure](../results/figures/rsl2019_native_channel_subsets.pdf)

For the same 80 recordings, each three-channel subset received the peak gain measured on the corresponding complete four-channel recording. This preserved the incoming relative channel levels and gave every subset the same amplitude scale. Triplet Acc@10 rose to 2.64–3.40% and abstentions fell to 4,506–5,534. The full board achieved 77.42% and abstained on 371 of the 12,220 active frames. This controls the input gain for the comparison. The remaining difference can include the observed signals, the changed geometry encoding and the microphone count. [Paired native outputs and bootstrap intervals](../results/metrics/phasecoder_rsl_test/channel_subsets/gain_interaction/summary.json) · [Gain and channel interaction](../results/figures/rsl2019_channel_gain_interaction.pdf)
