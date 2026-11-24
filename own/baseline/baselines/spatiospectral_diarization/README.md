# Spatio-spectral diarization

The released Interspeech 2025 system segments synchronized microphone signals using time differences of arrival. Its full pipeline extracts speaker embeddings from spatially filtered segments and clusters them across the recording. The release also exposes a spatial-only branch. Inputs are ordered 16 kHz microphone signals, either one interleaved WAV or one mono WAV per channel. Output is overlapping, recording-local speaker activity in seconds. It estimates speaker count offline. Its default TDOA stage retains up to three position candidates per active analysis frame across the synchronized channels. It uses no transcript, target direction, speaker roster or reference activity. [Paper](https://arxiv.org/abs/2506.16228) · [Author source at 8a026ee4](https://github.com/fgnt/spatiospectral_diarization/tree/8a026ee4a1adf8455e91297f4dbeff4b89e2472d)

## Dependencies and checkpoint

Use Python 3.11, CPU torch 2.5.1, NumPy 1.26.4, paderbox 0.0.8, padertorch 0.0.1, nara-wpe 0.0.11, einops and scikit-learn with HDBSCAN. Runtime source checkouts under vendor are listed below. The released interval operations require scalar conversion accepted by NumPy 1.26.4; our initial NumPy 2.4 run stopped during voice activity detection. We used the upstream Python fallback for the optional pb_bss eigensolver extension. The CPU model uses the author's ResNet34 500,000-step checkpoint, 49,375,622 bytes, SHA-256 `3e1a7d7aad80171a1e30cfa7b6f2ede1cf66880da511c8d14581e709cd69edb9`. [Publisher checkpoint at bc73ddd7](https://huggingface.co/boeddeker/d_vector_yellow_inherent_elephant/tree/bc73ddd72d80c239b088f48c4945e628ede9c226)

| Checkout under vendor | Release |
|---|---|
| spatiospectral_diarization | [fgnt/spatiospectral_diarization](https://github.com/fgnt/spatiospectral_diarization/tree/8a026ee4a1adf8455e91297f4dbeff4b89e2472d) |
| speaker_reassignment | [fgnt/speaker_reassignment](https://github.com/fgnt/speaker_reassignment/tree/0d858fb587af07ac9834801db2a066690e89c755) |
| libriwasn | [fgnt/libriwasn](https://github.com/fgnt/libriwasn/tree/0b13414044bb7b8b036654500bf3842f5f510567) |
| paderwasn | [fgnt/paderwasn](https://github.com/fgnt/paderwasn/tree/cd7054fcf72da637e4a5e11f035e8979691faf70) |
| pb_bss | [fgnt/pb_bss](https://github.com/fgnt/pb_bss/tree/10acc347fc9ea21e3d312806a0bd751d0d0af183) |

Put the verified weights in `checkpoints/spatiospectral_diarization/ckpt_500000.pth` and link them from `vendor/speaker_reassignment/speaker_reassignment/yellow_inherent_elephant_ckpt_500000.pth`, the author's default import-time location. The runner checks the weight before constructing the model.

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m baselines.spatiospectral_diarization.run recording.json recording_7ch.wav
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m baselines.spatiospectral_diarization.run spatial.json recording_7ch.wav --spatial-only
```

## Reproduction and limitations

**Local Dataset Evaluation Completed.** The unmodified full pipeline processed the first 180 s of the 7-channel LibriCSS dev OV20 recording in 315.99 s, peak process RSS 3,735,556 KiB. Independent processes returned the same 28 merged activity intervals and their IDs. Seven estimated speakers yielded 19.08% DER, scoring overlap with zero collar. The packaged entry point runs TDOA segmentation, beamforming, segment rejection and d-vector clustering. Comparing its branches changes these downstream stages together. Table 1 reports full-recording LibriCSS DER 7.17% with four non-central channels and 6.53% cpWER with seven-channel GSS and downstream ASR. The original LibriCSS driver uses zero-based microphone indices [1, 3, 4, 6]. The paper also studies semi-static position changes. Local excerpt DER does not reproduce that benchmark. Continuous moving-source identity remains an open condition. [Input, full output and score](../../results/rebuild/spatiospectral_diarization/libricss_demo.json)


On the first 180 s of six LibriCSS session-0 conditions, the spatial-only and complete branches achieved 26.45% and 16.26% DER. On sixteen held-out NOTSOFAR meetings the same branches yielded 76.83% and 42.49%, versus 18.08% for Nemotron on the same first microphone and time span. The complete branch reduced missed speech but increased false alarms and speaker confusion relative to the spatial-only branch. One spatial-only prediction was empty and is scored as such. LibriCSS conditions share speakers. The full-recording cpWER study remains a separate benchmark. [Paired scores, timing and meeting-level provenance](../../docs/rebuild/spatial_identity.json)

The release search enumerates combinations of candidate delays. On actual seven-channel test excerpts the largest single frame contained 255,091,680,000 such combinations. A local evaluation replay discards partial assignments only after an assigned triangle already violates a final author check. It retains final checks and ordering. The score uses 39 direct release outputs and five outputs from the local search replay. The seven overlapping direct/replay outputs matched the PCM digest, every interval and speaker ID, and estimated speaker count. Runtime is recorded per implementation. MTG_32321 took 3,463.0 s through the released spatial-only search and 44.81 s through this replay, with identical output. The independent model entry point above uses the original search. [Search sizes](../../docs/rebuild/spatial_search.json) · [Implementation and replays](../../docs/rebuild/replay.md) · [Stopped native jobs](../../results/rebuild/spatial_identity_original_limits.json)

## Original LibriCSS diarization recipe

`interspeech_25_final.py` in the pinned author checkout exposes the paper's compact-array evaluator separately from the general-purpose model entry point. The LibriCSS named configuration selects non-central channels [1, 3, 4, 6], writes spatial, embedding-only downstream refinement (without cACGMM) and cACGMM-refined RTTMs, and emits reference RTTM. The following command uses one entire recording. Repeat for each LibriCSS session and score the complete cohort.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m baselines.spatiospectral_diarization.paper_libricss MANIFEST SESSION OUT/SESSION
python -m evaluation.rebuild.libricss_paper_score MANIFEST OUT spatial_paper_libricss.json --complete
```

The adapter supplies local database paths and disables both site-specific HPC path remapping flags. If the private `padercontrib` package is absent, it registers an import substitute that raises immediately if either remapper is called. The released signal processing and model code run directly. Reference starts and lengths are obtained from the distributed `meeting_info.txt` following the authors’ integer-sample convention. Each prediction uses the original array recording. The reference count is available to the original driver to pad the spatial diagnostic with empty tracks, and its named reference activities are also written for evaluation. They do not assign active predicted identities. [Published configuration and microphone indices](https://github.com/fgnt/spatiospectral_diarization/blob/8a026ee4a1adf8455e91297f4dbeff4b89e2472d/spatiospectral_diarization/interspeech_25_final.py) · [Interspeech Table 1](https://arxiv.org/pdf/2506.16228)

**Partially Reproduced on the four-channel LibriCSS benchmark.** On all 60 full recordings (10.10 h), the spatial, embedding and cACGMM-refined outputs scored 16.08%, 10.24% and 7.535% DER (Table 2 reports 15.80%, 9.89%, 7.17%). The ten-parent bootstrap 95% interval for refined DER was [6.85, 8.29]%, with an independent dscore of 7.5349%. Refined DER on overlapped speech was 9.934% [8.38, 11.50], versus 9.97% published. Direct NIST md-eval on overlap alone scored 9.93% on 7,063.15 reference speaker-seconds. Refined DER on the local 54-recording test subset was 7.650%. Independent reruns of the full 0L and OV40 session-0 recordings matched all six stage RTTMs byte for byte. CPU workers consumed 35,761.93 cumulative wall seconds, RTF 0.984, with 6,676,388 KiB maximum process RSS. Runtime exceeded the recording length on 29/60 recordings. The separate seven-channel GSS ASR score remains unverified. [Complete results, resources and repeats](../../docs/rebuild/spatial_paper_libricss.json) · [Spectral attenuation and missed activity](../../docs/rebuild/libricss_bandwidth.json)
