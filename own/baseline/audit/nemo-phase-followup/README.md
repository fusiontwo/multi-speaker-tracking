# Nemotron and PhaseCoder 6M independent audit

The saved Nemotron outputs support two separate findings. The literal AMI run exhausted GPU memory in feature extraction. The low-latency A/B score differences survive independent scoring of the same recordings. For PhaseCoder, the authors released the 6M encoder and described the benchmark, but the exact scoring population and treatment of no-source predictions remain unresolved. All new calculations used a CPU.

The §6 follow-up independently rescored the completed TS3003c CPU pair and the seven conditions where both installations meet the DER tolerance and at least one misses SCA. It includes recording-level counts, prediction-cache replay and commands for paired full-batch GPU traces. [§6 results and commands](section6/README.md)

## Nemotron memory

The literal cu13 AMI SDM log records a 6.80 GiB allocation request inside `torch.stft`, with 7.88 GiB allocated by PyTorch, 6.10 GiB free and 15.44 GiB device capacity. The card uses an outer batch size of 32. The default feature-extraction budget is 36,000 padded audio-seconds. NeMo splits an outer batch when adding another recording would exceed that budget. All four streaming latency settings use this same frontend. [Original OOM log](../../.artifacts/logs/nemo-official-cu13-sdm-30.4-literal.log) · [Pinned NeMo split loop](https://github.com/NVIDIA-NeMo/Speech/blob/9b3fd8024303b2605990f4d07b86a43c204e32bb/nemo/collections/asr/models/sortformer_diar_models.py#L814-L839)

| First outer batch | First feature sub-batch | Predicted feature-probe peak, GiB | Recorded cu12 managed probe, GiB | Estimated literal peak with targets, GiB |
|---|---:|---:|---:|---:|
| AMI SDM / MHM, 16 recordings | 12 | 21.435 | 21.444 | 21.506 |
| AliMeeting Far, 20 | 17 | 21.052 | 21.061 | 21.114 |
| AliMeeting Near, 20 | 17 | 21.043 | 21.053 | 21.106 |
| NOTSOFAR-1 SC, 32 | 32 | 9.020 | 9.029 | 9.061 measured in the direct cu13 run |

For AMI, the longest row has 47,556,096 samples. A centered 512-point STFT with hop 160 gives 297,226 frames. The windowed float32 input needs 6.803 GiB and its simultaneous complex64 output needs 6.830 GiB. The outer audio, mask, pre-emphasis copy, centered input, model and targets account for the rest. The probe excludes GPU targets and counts allocations including managed memory. Its agreement with the model to 0.010 GiB supports the estimated peak. Reclaiming the 231 MiB reserved but unallocated at failure could not make the literal operation fit. [Raw AMI feature trace](../../evidence/inputs/nemotron-full-batch-features-nemo-official-cu13-sdm-30.4-cu12.json) · [CPU memory calculation](nemotron.json)

The lean frontend keeps the outer waveform on the host, changes intermediate tensor lifetimes and computes power by row. The 32 saved AMI/AliMeeting card-composition runs peaked at 13.843–13.889 GiB allocated. Their comparisons with the smaller 3,000-second route show identical predictions and RTTMs in 31 pre-existing pairs and one newly generated cu12 AliMeeting Near pair. The earlier runs recorded patch digest `8e6ab0c1…`; the later instrumented comparisons used `9483387f…`. [Saved compatibility runs](../../.artifacts/outputs/nemotron-paperfaithful-20261202) · [Patch and coverage record](../../evidence/inputs/nemotron-patch-diff-table-20261202.md)

For the 12 direct comparison pairs, I checked the observed feature digests including padding, inspected the stored per-recording posterior hashes, and compared the RTTM and score files. All matched. Both stacks cover NOTSOFAR-1 SC in full at 30.4 and 1.04 s, the last four AMI SDM meetings at 30.4 and 0.32 s, the last three AliMeeting Far recordings at 30.4 s, and full AMI SDM at the reduced budget. For the first 12 AMI or 17 AliMeeting recordings at the default budget, cu12 has a whole-condition unmodified feature reference through managed memory. Cu13 lacks that reference. Neither stack has a direct literal end-to-end comparison for those first sub-batches. [Paired observers and comparisons](../../.artifacts/outputs/nemotron-equivalence-20261202) · [Audit results](nemotron.json)

## Nemotron low-latency A/B

A is PyTorch 2.12.0+cu132 and B is 2.11.0+cu129 on the same RTX 5080, using BF16. I read the targets from the pinned card and rescored each RTTM on the manifest interval with zero collar, overlapping speech included and optimal per-meeting speaker assignment. Speaker-count accuracy (SCA) counts recordings with the exact reference count. Speaker-count MAE averages the absolute count error. The three metrics agree with all 48 saved scores to within 1e-8. Latencies below are input-buffer durations. [NVIDIA model card](https://huggingface.co/nvidia/Nemotron-3-Diarization/blob/52a432672732425e4c19765b9fec9b5810e6f4ba/README.md) · [CPU scorer and checks](nemotron.py)

| Dataset | Buffer, s | Card DER % | A DER % | B DER % | Outside registered tolerance |
|---|---:|---:|---:|---:|---|
| AMI SDM | 1.04 | 12.80 | 12.8155 | 12.6974 | B DER |
| AMI SDM | 0.64 | 13.06 | 13.1760 | 13.0801 | A DER |
| AMI SDM | 0.32 | 12.95 | 13.3918 | 13.0887 | A and B DER |
| AliMeeting Far | 1.04 | 10.80 | 10.8210 | 10.8377 | Both within |
| AliMeeting Far | 0.64 | 11.03 | 11.0197 | 11.0386 | B SCA and count MAE |
| AliMeeting Far | 0.32 | 11.60 | 11.6392 | 11.6281 | Both within |

Across the six channels and four latencies, both stacks meet the card tolerance on DER in 19/24 conditions, SCA in 15/24, and DER, SCA and count MAE together in 12/24. The limits are 0.10 percentage points for DER and SCA and 0.01 speakers for MAE. The eight previously approved AMI SDM and AliMeeting Far conditions yield four joint numerical passes. Two additional full-corpus DER misses occur on NOTSOFAR-1 SC, at 1.04 s (A) and 0.32 s (both). These counts concern whole-corpus metrics. [All targets and paired scores](nemotron.json)

- **AMI SDM.** At 0.32 s the two stacks give identical counts for all 16 meetings and 87.5% SCA. Their DER gap is +0.3031 points (A minus B). TS3003c alone contributes +0.2781 points and ES2004a offsets −0.1652. At 0.64 s the two largest contributions also cancel substantially (+0.8788 and −0.4891). These are differences in error seconds divided by total corpus reference speaker-seconds.
- **Frame decisions.** Across the three low latencies, 0.47–0.95% of AMI speaker-slot decisions differ. At 0.32 s, 94.96% of flips have *both* posteriors beyond the BF16 values adjacent to 0.5. Fitting one optimal slot permutation per recording still leaves 0.373% of decisions different, and 1.347% of time frames disagree on the number of active speakers. Those observations rule out a fixed relabeling or final one-step rounding as a complete explanation. The earlier first-chunk trace on EN2002b at 30.4 s found equal features and the first observed difference at a BF16 GELU. It gives an example of stack sensitivity. Identifying the first differing operation in the low-latency meetings would require their own traces. [Paired posterior results](nemotron.json) · [Prior module trace](../../evidence/inputs/nemotron-first-divergence-ops-nemo-official-cu13-sdm-30.4-EN2002b.json)
- **AliMeeting Far.** At 0.64 s one recording, R8008_M8014, accounts for the entire SCA gap. The fourth slot peaks at 0.52734 in A and 0.42578 in B against the 0.5 threshold. With three reference speakers B counts this meeting correctly. Across 20 recordings, A matches the card at 85% / 0.15 speakers and B scores 90% / 0.10. A higher SCA can still miss the reproduction target. [Count reconstruction](nemotron.json)
- **Prior dither control.** Rescoring the three saved AMI SDM 0.32 s A runs with one-LSB dither gives 13.068, 13.330 and 15.101% DER, sample SD 1.106 points. All three retain SCA 87.5% and MAE 0.125. The card's 12.95% is below the observed range. The registered attribution test remains inconclusive. [Prior control design](../../evidence/inputs/nemotron-mismatch-analysis-20261202.json)

## PhaseCoder 6M release and evaluation

The ICML paper specifies circular azimuth MAE and accuracy within 10° on non-overlapping 250 ms speech-active windows. RSL2019 uses a four-mic array and a single source at 1 or 1.5 m. LOCATA uses the first eight NAO microphones, Tasks 1 and 2, with results averaged across the development and evaluation splits. The moving-source Task 3 result is reported separately. [Paper §4.1 and Table 1](https://arxiv.org/html/2601.21124v2#S4.SS1) · [ICML publication](https://proceedings.mlr.press/v306/dementyev26a.html)

I checked the authors' GitHub main revision `7db2e47c4653041d5a526236f6f61e44debf3efa` and its complete 27-file tree. It contains one v1 checkpoint, the JAX model, loader and feature functions, and a localization demo. There is no benchmark runner, scored recording manifest or frame mask in this revision. GitHub returned one branch and zero tags, releases or issues/PRs. The OpenReview forum presented browser verification, so supplementary material there remains unverified. The model has 6,138,437 trainable parameters. For prior local restores, the release checkpoint lacked Orbax `_METADATA`; the runs used a copy with regenerated structural metadata and the released weight arrays. [Pinned release](https://github.com/google-deepmind/phasecoder/tree/7db2e47c4653041d5a526236f6f61e44debf3efa) · [Loader evidence](../../evidence/inputs/phasecoder-official-loader-equivalence.json) · [Parameter count](../../.artifacts/outputs/phasecoder-paperfaithful-20261202/params.json) · [OpenReview](https://openreview.net/forum?id=tU3raVqvYe)

| Step | Evidence and consequence |
|---|---|
| Input and geometry | The release expects 16 kHz multichannel audio with sample and mic axes, and mic coordinates in metres in matching channel order. It computes centroid-relative geometry embeddings and concatenates STFT magnitude and phase. The default medium model has five transformer blocks, four heads and width 256. The local audit verified the source files against the pinned Git blobs. [Model](https://github.com/google-deepmind/phasecoder/blob/7db2e47c4653041d5a526236f6f61e44debf3efa/phasecoder_jax/phasecoder_model.py) · [Configuration](https://github.com/google-deepmind/phasecoder/blob/7db2e47c4653041d5a526236f6f61e44debf3efa/phasecoder_jax/model_hparams.py) |
| Window | At 16 kHz, 250 ms is 4,000 samples. On CPU the release's padded STFT (FFT 256, hop 128) returns 33 frames. The demo's formula gives 4,352 samples (272 ms), which actually returns 35 frames. The local reconstruction uses 4,000 samples with no overlap and drops a partial final window. [Release frontend](https://github.com/google-deepmind/phasecoder/blob/7db2e47c4653041d5a526236f6f61e44debf3efa/phasecoder_jax/utils.py) · [Demo](https://github.com/google-deepmind/phasecoder/blob/7db2e47c4653041d5a526236f6f61e44debf3efa/colabs/localization_demo_colab.ipynb) |
| Direction and silence | The release outputs 38 azimuth probabilities and the demo treats argmax 37 as no source. Appendix B defines centroid-relative atan2 and an endpoint-inclusive label grid. The local signed interpretation is −180° + 10° × index. The demo displays 360° × index / 37. An explicit Table 1 decoder, its alignment to each corpus's axes, and the denominator for class 37 are missing. [Appendix B](https://arxiv.org/html/2601.21124v2#A2) · [Release inference API](https://github.com/google-deepmind/phasecoder/blob/7db2e47c4653041d5a526236f6f61e44debf3efa/phasecoder_jax/checkpoint_utils.py) |
| Speech selection and scoring | The local reconstruction uses LOCATA benchmark VAD, or WebRTC mode 0 on RSL mic 1, with at least two-thirds activity. It takes the nearest active reference for multiple speakers, averages defined per-recording metrics, and weights the two LOCATA splits equally. The PhaseCoder paper leaves the VAD, overlap assignment, level scaling, no-source handling and within-split weights unspecified. The separate causal-gain run is a local sensitivity control. [Local recipe](../../recipes/phasecoder_paperfaithful_20261202.py) · [LOCATA release](https://zenodo.org/records/3630471) |

**Roster correction.** The PhaseCoder paper reports 26,199 RSL train/dev recordings and 80 test recordings, describing 10° positions. The corpus authors describe 5° positions. The local archive inventory has 25,920 candidate dev speech recordings. Only **25,919** have predictions, including 12,960 at 5° offsets from the 10° grid. The excluded file is `RSL_100_210_F001_30.wav` (stereo, 44.1 kHz). All 80 test recordings have predictions. LOCATA has 16 Task 1 and 15 Task 2 recordings locally against 16 and 14 reported. The exact author subsets remain unidentified. [RSL2019 corpus authors](https://bidishasharma.github.io/RSL2019/) · [Local run inventory](../../.artifacts/outputs/phasecoder-paperfaithful-20261202/A/rsl/run.json) · [LOCATA release notes](https://www.locata.lms.tf.fau.de/files/2020/01/Documentation_LOCATA_final_release_V1.pdf)

| 6M condition | Paper MAE / Acc@10 | Local RAW conditional MAE / Acc@10 | Direction recall on speech | Acc@10 over all speech |
|---|---:|---:|---:|---:|
| RSL dev | 4.33° / 95.54% | 4.61° / 97.99% | 96.17% | 94.25% |
| RSL test | 11.63° / 82.31% | 10.26° / 83.38% | 84.36% | 70.63% |
| LOCATA Tasks 1+2 | 7.44° / 86.96% | 3.82° / 92.59% | 12.20% | 11.19% |
| LOCATA Task 3 | 9.85° / unreported | 5.67° / 73.06% | 10.93% | 8.62% |

I independently rescored the stored azimuth arrays and compared both installations byte-for-byte across 245,299 unique frames in each of RAW and GAIN. On RAW LOCATA Tasks 1+2, just 6 of 76 eligible dev frames and 68 of 446 eval frames produced a direction. Only 2/5 dev and 19/26 eval recordings contributed to the conditional MAE. The reported 12.20% recall uses the registered recording and split weights. Under those same choices, omitting each possible single Task 2 recording gives a conditional MAE range of 3.45°–3.88°. Roster deletion alone cannot reach 7.44°. Adding the local causal gain yields 5.87° / 87.04% with 88.35% recall. The public material supports encoder inference and a paper-informed reconstruction. Exact Table 1 reproduction still requires the authors' masks, roster and scoring conventions. [CPU results and denominator counts](phasecoder.json)

## Recheck from the baseline directory

Both checks read existing artifacts and print compact JSON to stdout.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .artifacts/env/nemotron-official-cu13/bin/python -IB audit/nemo-phase-followup/nemotron.py
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .artifacts/env/phasecoder/bin/python -IB audit/nemo-phase-followup/phasecoder.py
```
