# PhaseCoder

Author encoder and heads. Array coordinates and an explicit gain and bearing convention are required. [Paper](https://proceedings.mlr.press/v306/dementyev26a.html)

[phasecoder at 7db2e47c4](https://github.com/google-deepmind/phasecoder/tree/7db2e47c4653041d5a526236f6f61e44debf3efa)

Registered checkpoint `vendor/phasecoder/checkpoints/v1`, SHA-256 `6e73fdfced023634bdf84064fd15bbd251f3d5faaab2ab2214a29b820eb2478e`. PhaseCoder uses a deterministic tree hash. The audit records source, dependencies, training status and observed scores. [Checkpoint provenance](../../results/metrics/final_implementation_audit/checkpoints.json) · [Measured results and limitations](../../docs/final_audit/report.md)

Run `bash baselines/phasecoder/test.sh` from the baseline root.

## Executed entry point

```bash
.venv-phasecoder/bin/python -m baselines.phasecoder.run --smoke
```

Real inference requires `--input` and `--geometry` with ordered coordinates and provenance. `experiments.phasecoder_probe` ran the original weights on real NOTSOFAR audio using its official nominal geometry function, retaining the unresolved source TODO. This is a cross-task identity diagnostic, not localization accuracy. Synthetic smoke separately uses the official tetrahedral geometry.

## Evidence and environment

- `results/logs/phasecoder_smoke.json`

- `results/metrics/phasecoder_full_probe/summary.json`

- `results/metrics/phasecoder_locata/analysis/summary.json`

- `results/metrics/phasecoder_locata_ablation/summary.json`

- `results/logs/locata_validation.json`


CPU analysis: `.venv`; PyTorch/CuPy CUDA: `.venv-gpu`; JAX: `.venv-phasecoder`; native Kaldi: `.kaldi`. Dependency snapshots and source/checkpoint hashes are in `results/logs`; the Kaldi Conda environment also has an explicit platform lock. Python inventories are not clean-machine installation locks. Original full training and original-task held-out benchmarks remain incomplete; the PhaseCoder cross-task diagnostic separately covers all eligible dev/test meetings.


Executed exploratory common-gain/signed-decoder transfer and channel/MPE ablation: [results and protocol limits](../../docs/phasecoder_transfer.md). Original failed baseline outputs remain unchanged.

Original RSL2019 test waveforms use the six-channel factory stream with physical microphone columns 1–4. The release reader verifies archive members and restores their original RIFF bytes from lossless storage when required. Measured order checks use separate calibration and check recordings. Each JAX inference retains softmax outputs for the azimuth, distance and elevation heads. Exact physical bin meanings and the PhaseCoder paper's file selection are unresolved. [Source inventory protocol](../../results/metrics/rsl_release_inventory/protocol.json) · [Actual localization receipts](../../results/metrics/phasecoder_rsl_test) · [Azimuth protocol](../../results/metrics/phasecoder_rsl_test/protocol.json)

The released notebook displays 37 unsigned azimuth bins on an endpoint-exclusive grid. Its distance display assigns a value even to the last class. The published README treats that class as no source. The RSL comparison retains each original class index and scores the notebook display and the physical-class conditional errors on the same native outputs. The signed-grid diagnostic has its own column. Run `.venv/bin/python -m experiments.rsl_colab_decoder first60` for the frozen 60-file prefix or `.venv/bin/python -m experiments.rsl_colab_decoder whole` after verification of the release. [Original notebook](../../vendor/phasecoder/colabs/localization_demo_colab.ipynb) · [Verified 60-recording results](../../results/metrics/phasecoder_rsl_test/colab_first60/summary.json)

## Supervised spatial encoder

The official evaluation checkpoint and local proxy scores use the released weights. The separate paper-based trainer accepts labelled 250 ms examples at 16 kHz. One manifest per stage declares `stage` (`clean` or `distractors`), `label_provenance`, and lists `train` and `dev`. Each entry has `file`, `sha256`, and `leakage_groups` (use globally namespaced room, speaker and source IDs). Each NPZ contains float `wave[B,4000,M]`, ordered `positions_m[B,M,3]`, scalar `sample_rate`, and integer `labels[B,3]` in azimuth, elevation, distance order. Use documented class indices for the supervision source. For online stage-two augmentation also supply synchronized `distractor_wave` and the three verified `no_source_labels`. A pre-rendered noisy batch can instead provide its final waveform/labels. One manifest entry is one preassembled batch of equal size and channel count. Distinct entries can have different channel counts.

```sh
.venv-phasecoder/bin/python -m baselines.phasecoder.train --stage clean --manifest /path/clean.json --weight-decay 0.01 --output /path/clean.npz
.venv-phasecoder/bin/python -m baselines.phasecoder.train --stage distractors --manifest /path/noisy.json --weight-decay 0.01 --parent /path/clean.npz --output /path/noisy.npz
JAX_PLATFORMS=cpu .venv-phasecoder/bin/python -m baselines.phasecoder.validate_training
```

The weight-decay value above is an example local choice. The default total optimizer batch is 512. The trainer samples preassembled batches uniformly with replacement. It keeps shared microphone gain ratios when mixing at −5 to +15 dB, with independent 5% speech and distractor dropout. It validates a fixed development augmentation draw and writes the model, optimizer and step in one resumable checkpoint. A partial `--max-steps` is a declared partial training run. The published RIR bank, optimizer reset convention, exact SNR definition, class-index conversion and multi-host sharding were unavailable. The CLI accepts verified supervision and does not derive missing physical labels from any evaluation corpus. [Paper §3.2](https://proceedings.mlr.press/v306/dementyev26a.html) · [Executed CLI and gradient checks](../../results/metrics/final_implementation_audit/phasecoder/cli_and_gradient.json)

A checkpoint produced by the local trainer can be used on its own with the same official encoder. Inference retains the three categorical predictions and embedding per complete, non-overlapping 250 ms snippet. The output records the input, geometry and checkpoint digests and any trailing sample count.

```sh
.venv-phasecoder/bin/python -m baselines.phasecoder.infer_supervised --weights /path/noisy.npz --audio /path/recording.wav --geometry /path/ordered_geometry.json --output /path/predictions.npz
JAX_PLATFORMS=cpu .venv-phasecoder/bin/python -m baselines.phasecoder.validate_inference_roundtrip
```

[Saved-state waveform inference parity](../../results/logs/phasecoder_supervised_roundtrip.log)

### Reuse the trained encoder

From the project root, use the dedicated JAX environment. Supply floating-point 16 kHz PCM and ordered Cartesian microphone positions in metres from the same physical array. The eight channels and positions in the LOCATA validation are in their original order. The extractor preserves relative phase and gain. It returns the three softmax distributions, 256 embedding coordinates per complete window, the original start samples and the length of the omitted final tail. The published spherical microphone encoding requires a nonzero radius relative to the array centroid for each selected microphone.

```python
from baselines.phasecoder.extractor import PhaseCoderExtractor

encoder = PhaseCoderExtractor()
features = encoder.extract(waveform, 16000, microphone_xyz, batch_size=8)
embeddings = features["embeddings"]
```

```bash
JAX_PLATFORMS=cpu .venv-phasecoder/bin/python -m baselines.phasecoder.extractor \
    --audio recording_16khz.wav --geometry measured_positions.json --output embeddings.npz
bash scripts/four_model_validation.sh phasecoder
```

The geometry JSON contains `positions_m` and `source`. The default `--framing paper_250ms` uses 4,000 samples per window. Use `--framing colab` for the 4,352 input samples constructed by the official localization notebook. The saved arrays retain the elevation bin and no-source class. The physical degree boundaries for the released elevation classifier remain undocumented. Full-recording peak gain and signed angle decoding in the earlier transfer study are distinct preprocessing and scoring choices. [Measured forward parity and native localization](../../results/metrics/four_model_validation/phasecoder/summary.json) · [Transfer protocol](../../docs/phasecoder_transfer.md)

## Rebuild verification

**Partially Reproduced.** Released encoder inference plus local azimuth readout on 17 actual LOCATA recordings. The angle matching, array-pose convention and 4/8-channel selection define this downstream experiment. The verified checkpoint-tree digest is SHA-256 `6e73fdfced023634bdf84064fd15bbd251f3d5faaab2ab2214a29b820eb2478e`. [Measured runs and weight verification](../../docs/rebuild/preserved_models.json) · [Scope and cost](../../docs/rebuild/report.md)
