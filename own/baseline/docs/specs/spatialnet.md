# SpatialNet — official architecture audit

Sources: [TASLP paper](https://doi.org/10.1109/TASLP.2024.3357036), [preprint](https://arxiv.org/abs/2307.16516), [official NBSS repository](https://github.com/Audio-WestlakeU/NBSS), commit `cc42fc8ad2e6642c09b8f4169a85b4766dc22b7e`. Actual source, default config, data modules, training/inference code and checkpoint-related public issues/releases were inspected. No usable trained SpatialNet checkpoint was found in the checked release/local locations. No other NBSS architecture is substituted.

## Architecture and tensor interfaces

Complex multi-channel STFT [B,C,F,T] is normalized using the reference microphone. Interleaved real/imaginary features become [B,F,T,2C]. A temporal input projection precedes alternating cross-band and narrow-band operations. A final linear projection produces 2S real/imaginary output values per TF bin. Inverse normalization and iSTFT produce [B,S,L].

The official default config targets 8 kHz, six input channels and two output speakers, eight layers, hidden96, FF192, squeeze8 and 129 frequency bins. This instantiated model has 1,191,092 parameters. It is not automatically the paper's task-specific 16 kHz seven-channel LibriCSS model. Channel count, frequency size, reference channel, output count and loss must match a trained checkpoint; silent weight reshaping is prohibited.

## Method–code correspondence

| Paper mechanism | Actual source | Status |
|---|---|---|
| Input STFT and reference normalization | `models/io/stft.py`, `models/io/norm.py`; wrapper `forward` | Unmodified official utilities |
| Cross-band frequency convolutions | `SpatialNetLayer._fconv`, `fconv1/2` | Executed |
| Full-band linear module | `SpatialNetLayer._full`: squeeze/full/unsqueeze | Executed; preserves official sharing |
| Narrow-band temporal self-attention | `SpatialNetLayer._tsa` | Executed independently per frequency |
| Temporal convolution FFN / group normalization | `SpatialNetLayer._tconvffn` | Executed |
| Residual block ordering | `SpatialNetLayer.forward` | fconv1 -> full -> fconv2 -> temporal attention -> tconvFFN |
| Output complex spectral mapping | `SpatialNet.forward`, wrapper `forward` | Interleaved RI restored, iSTFT exact original length |
| LibriCSS PIT source-aggregated SDR | `system.SpatialSystem.supervised_loss`, original `Loss/neg_sa_sdr` | Actual supervised software updates, including an empty output stream |
| Supervised simulator and optimizer | `training.datasets`, `train_batch`, `main` | Original simulator/sampler; Adam, norm5, LR0.001×0.99/epoch. Original speech pool verified, partial training measured |
| Checkpoint selection/averaging | `training.validation_wer`, `validate_asr`, `checkpoint_average` | Actual original session0 BLSTM/Kaldi callback integrated; trailing ten consecutive epochs; full corpus optimization not run |
| Continuous overlap alignment | `continuous.stitch` | Estimate-only Hungarian waveform SSE; explicit midpoint seam, verified whole-input coverage |

## Paper/code configuration distinctions

The paper describes temporal/frequency kernel sizes 5/3, whereas the default YAML contains `[5,3]` that the inspected constructor names/parses as frequency/time. We preserve the supplied YAML for the smoke and flag the discrepancy instead of silently changing it. Default normalization settings, including online behavior, must be compared to the specific task's saved training config. LibriCSS continuous separation uses a task-specific seven-channel/16 kHz simulation recipe and SA-SDR-type handling of inactive streams; default SMS-WSJ/SI-SDR settings are not interchangeable. Speech separation, denoising and dereverberation share a structure but need task-matched training targets/data.

## Execution and remaining work

CPU and RTX5080 CUDA shape/finite-output tests succeeded for random synthetic input. The JSON status is explicitly `untrained_shape_smoke_only`; no waveform from random weights is scored as a baseline. `run.py` requires a trained checkpoint for any non-smoke inference and strictly loads all architecture keys. Smoke runtime/memory reflect only that untrained configuration, not a dataset performance result. Later supervised checkpoints have measured SI-SDR, WER and representation readouts as documented below.

Completion requires a verified trained checkpoint plus its saved config, or the original task-specific clean-speech/RIR/noise training inputs and complete training. The local real recordings alone do not provide aligned anechoic multichannel targets. LibriCSS clean playback stem identities are resolved by the published mapping; raw/playback latency and the evaluation target convention remain unverified. These stems are not the original training corpus. See `docs/datasets.md` for capability checks.

## Full supervised implementation follow-up

The new `system.py` instantiates complete original 16kHz/7-channel Small (8 layers,96 hidden,192 FFN, squeeze8;1,772,660 parameters) and Large (12 layers,192 hidden,384 FFN,squeeze16;8,411,428 parameters). STFT512/hop256, reference0, two streams. Frequency/time kernels `[3,5]` follow the paper; released default `[5,3]` remains in the separate old smoke. Frequency normalization follows released YAML but is not a confirmed author LibriCSS configuration. These measured counts are not rounded to a paper-table number.

Original simulator defaults imply 33/47/20% one/two/three-source mixtures; the paper says approximately33/53/14%. The wrapper sets conditional second-speaker probability0.8, yielding1/3,8/15,2/15, explicitly recording this adjustment. Source-speaker and RIR splits are checked and all asset files hashed. Original20,000/3,000 train/validation mixtures per epoch remain unchanged. No original training assets are downloaded or fabricated by this driver.

Actual Small and Large software contracts use two aligned four-second excerpts of NOTSOFAR's original ten-second sample. They run three supervised updates plus a separate next-update resume comparison. All active gradients, original-vs-recomputed gradient agreement, bitwise optimizer resumption, strict checkpoint reload and all160,000 output samples are verified. Peak allocations were2,560,354,816 and5,694,482,944 bytes respectively. Those measurements include contract verification overhead and are not held-out model efficiency results. Targets contain direct-plus-early images, not the paper direct-path targets. Contract models cannot enter normal inference. Results reside in `spatialnet_supervised_contract_small_v3` and `spatialnet_supervised_contract_large`.

The complete original speech inventory is now verified; final task-trained performance still requires completed optimization. The original LibriCSS session0 ASR worker has now been integrated and executed through a two-utterance diagnostic checkpoint, with separate full-dev raw-channel ASR. It loads the actual original BLSTM and Kaldi AM/LM; no replacement recognizer is used. Exact-ID and independent dev-min reporting corrections are documented in [the follow-up](../original_asr_followup.md). Contract/subset outputs cannot select epochs. No learned-feature ablation or recovery claim is made from the software fixtures.

| Paper operation | Executed entry point | Held-out evidence |
|---|---|---|
| Original simulator, negative SA-SDR and permutation assignment | `train_streaming.main` workflow and `experiments.spatialnet_first_update` | First native gradient and all update-1 parameters retained. The eighth update is frozen independently. |
| Last narrow-band/cross-band layer representation | `experiments.spatialnet_native_simulation` | Representation-enabled reconstruction matches the standard forward exactly. A linear active-count readout evaluated 1,027 held-out frames. |
| Two output streams and oracle-boundary recognition | `experiments.spatialnet_partial_libricss` | Both outputs from each of 54 real utterances passed through the original BLSTM/Kaldi recognizer. The best stream per reference used 397 errors for 1,128 words. |

The partial-training figures use an explicitly frozen checkpoint and the original development LM setting. Source-target assignment uses references, and the separate MCA comparison supplies true source activity. Full-size training, mature feature removal and original denoising/dereverberation tables are outstanding.


## Verification using the authors' trained outputs

The authors' demonstration page supplies 50 LibriCSS WAVs and 60 real REVERB WAVs. The acquisition inventory records the URL, SHA256, sample count, rate and channels of every file. The trained Small and Large weights that produced those files are still unverified. [Author audio](https://audio.westlake.edu.cn/Research/SpatialNet.htm) · [Local inventory](../../data_external/spatialnet_author_audio/inventory.json)

| Paper operation | Implementation or supplied output | Verified scope |
|---|---|---|
| Two-stream LibriCSS output | `experiments/spatialnet_author_demos.py` links all ten original 7-channel mixtures by sample- and channel-aligned waveform agreement | Nine test anchors, one development anchor and one fully contained additional utterance have verified clocks. Shuffled channels and partial-quarter mismatches fail the identity check. |
| Original recognizer applied to separated streams | `experiments/spatialnet_author_demo_scores.py` scores both streams under the frozen decoder and compares reference-based and confidence-based selection | Nine selected test anchors, 295 words. The raw/Small/Large word errors were 112/20/23 with reference-based stream selection. Confidence selected 118/123 errors for Small/Large. |
| Competing-speaker attribution | `experiments/spatialnet_author_attribution.py` intersects each decoded four-word phrase with complete target and overlapping different-speaker transcripts | Three of four changed selections per model contain a competing-speaker-only phrase. Partial overlap lacks exact phrase times. |
| Reference-free dereverberation | `experiments/spatialnet_author_reverb.py` uses the SRMR authors’ open MATLAB implementation in GNU Octave, validated against the toolbox example and ten challenge fixtures | Five near and five far real recordings, six signal variants. Challenge-fixture absolute differences averaged 0.00892 and peaked at 0.07574. |

The release has ten selected examples for each task. The source identity checks establish no representativeness across overlap bins. Estimating inference time from released WAVs or treating these selected scores as the paper's complete test table is unsupported. [LibriCSS scores](../../results/metrics/spatialnet_author_demos/summary.json) · [REVERB scores](../../results/metrics/spatialnet_author_reverb/summary.json)

## Intermediate checkpoint reproducibility on real development speech

The uninterrupted CPU development worker used three PyTorch intra-op threads to separate its first 32 utterances. The Kaldi frontend's Python decoder then set four threads in the process, which carried over to subsequent separation groups. A restart after an existing group could previously give the next group three threads. The worker now explicitly restores the original thread count at every group boundary and records it with the running source hash for newly computed groups. Previous groups retain their frozen worker and checkpoint hashes.

Replaying one short 0% overlap utterance and one multichunk 40% overlap utterance reproduced both output-stream hashes, the stream permutations, and the native ASR transcript for each. Changing only the thread count from three to four changed the maximum absolute float32 waveform sample by 6.98e-10 and 1.28e-9 in these two examples. Across the complete development set the saved selected transcripts give 2,536 word edits in 10,798 reference words. The two-stream selection uses the reference transcript. [Replay evidence](../../results/logs/spatialnet_2100_independent_replay.json) · [Replay program](../../scripts/verify_spatialnet_dev_replay.py)
