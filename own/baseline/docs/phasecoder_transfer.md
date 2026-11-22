# PhaseCoder: exploratory LOCATA transfer and channel ablation

This is an executed extension, **not verified reproduction of the paper's training input/label contract or Table1**. The original unsuccessful unsigned-grid evaluation remains intact. The existing development diagnosis motivated a new explicit protocol; original evaluation outputs had already been inspected, so this is not a pristine holdout.

## Frozen protocol and equation/code correspondence

`configs/phasecoder_locata_transfer.json` was saved before inference. Each split's `protocol_lock.json` records config/runner/adapter hashes, the source development diagnosis and all31original recording paths. The unchanged official JAX checkpoint has95loaded leaves and treeSHA256`6e73fdfced023634bdf84064fd15bbd251f3d5faaab2ab2214a29b820eb2478e`. All original source files remain at commit`7db2e47c4653041d5a526236f6f61e44debf3efa`.

| Item | Code | Relation to paper |
|---|---|---|
| Original features, transformer, MPE, heads | `vendor/phasecoder/phasecoder_jax/*` | Unchanged author inference |
| Measured coordinates and joint48→16kHz resampling | `evaluation/locata.py:load_recording` | Explicit local adapter; positions are measured, not synthesized |
| Common gain `g=0.9/max(abs(x_8ch))` | `evaluation/phasecoder_transfer.py:common_gain` | Dev-motivated preprocessing ablation; not a verified original setting |
| Signed azimuth `-180+10*k`, `k<37`; class37abstains | `evaluation/phasecoder_transfer.py:score` | Motivated by AppendixB`atan2`; original label convention unverified |
| First8/4/2ordered channels and zeroMPE8 | `experiments/phasecoder_locata_transfer.py` | Inference ablations only; two microphones are outside3–8training range |
| One closest active-source match | `evaluation/phasecoder_transfer.py:score` | Oracle association diagnostic; not complete multi-source detection |
| All-frame records, paired bootstrap, complementarity | `experiments/locata_transfer_analysis.py` | New research analysis, not original model methodology |

Gain is computed from all **complete**250ms frames of the same first-eight-channel input and reused unchanged across subsets. Subset arrays are checked sample-for-sample against slices of full8audio. No per-channel normalization, alignment, padding-channel invention or label-based gain is used. Whole-recording gain is offline and cannot be called streaming. Original MPE's frame/microphone expansion is retained. One microphone would yield zero-radius division in that encoding; it is not replaced by invented positional features.

## Actual measurements

All31recordings ×4profiles finished:3,084new frame predictions, including silence; every head and256-dimensional embedding is retained. Primary evaluation scores use459speech frames across26recordings and official array VAD occupancy≥50%. Original-gain signed decoding gets58/459correct and389abstentions. Common-gain8gets362/459=78.87% (95%recording-clusterCI71.31–85.68%),5abstentions, and6.675°conditional nearest-sourceMAE. This MAE excludes abstentions; accuracy does not.

Common-gain4gets347/459. Its paired difference from8is−3.27percentage points (95%CI−10.51to+3.95), which includes zero. It gains58frames that8misses but loses73that8gets right. All four profiles' GT-aware union gets427/459, a65-frame upper-bound gap over the observed best fixed profile. This is **direction complementarity, not recovered audio, words or identities**. Raw success matrices preserve all frames in fixed recording/time order. The four profiles include an out-of-distribution2-channel input and a zeroMPE ablation, not four separately trained methods.

On189frames with multiple active sources,8channels match one direction in127frames (67.20%), but recover only127/484active source-frame instances (26.24%). The single original head cannot output multiple directions; no inference about the unreleased multi-speaker LLM integration follows. The2/4/8subsets use targets relative to their own measured centroids.

The8channel profile emits directions on32/205frames below the majority speech criterion. These frames can contain brief speech, so this is not an acoustic hallucination label. Both majority and any-positive VAD scores are retained. Angular-separation strata do not show a simple monotonic decline; small bins (2–9recordings), different source counts and room/geometry confounding preclude a causal conclusion.

## Validation and reproducibility

Distance outputs were also scored without selecting a decoder by test error. Among 270 single-active-source evaluation frames, six have distance-head abstentions. Conditional MAE on the remaining 264 frames is 1.049 m for the README/Eq.11 grid (12 physical bins, 0.1–6 m), and 1.017 m for the Colab grid (13 grid points, class12 still excluded as no-source). Both interpretations remain qualified. Elevation probabilities and measured targets are preserved, but physical error is not reported without verified label bounds.

`scripts.validate_locata_transfer` checks all124recording/profile runs, raw head shapes/softmax sums, checkpoint hashes, independently recomputed wraparound errors, common gain equality and all-frame coverage. All five common-gain8development recordings reproduce the earlier diagnostic within recorded numerical tolerance; maximum differences are saved. Six focused tests cover original coordinates, shared gain, signed wraparound, abstentions, VAD boundaries and the one-match source limit.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_multi_thread_eigen=false .venv-phasecoder/bin/python -m experiments.phasecoder_locata_transfer --split dev
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_multi_thread_eigen=false .venv-phasecoder/bin/python -m experiments.phasecoder_locata_transfer --split eval
.venv/bin/python -m experiments.locata_transfer_analysis
.venv/bin/python -m scripts.validate_locata_transfer
```

Inference refuses to overwrite previous outputs; use a new `--output` for reruns and point analysis to that cohort explicitly. CPU cost records separate checkpoint loading, shared8channel input preparation, profile features/model and serialization. Every standalone subset is charged the shared full8gain preparation; these costs are not a streaming/channel-sensor saving estimate. GPU memory and FLOPs remain null in these transfer records. Figures have PDF/SVG/600DPI PNG, sourceCSV and English captions. Original inference logs, commands and status evidence remain preserved.
