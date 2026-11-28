# Requests to the authors (not sent)

These are the only remaining routes to an official evaluation of SPATEX and PhaseCoder. Every free official source has been
checked (`evidence/inputs/spatex-phasecoder-free-asset-final-20261128.json`, PROTOCOL.md "SPATEX and PhaseCoder: free official
material exhausted"). Each request names the exact item and why it is needed. Nothing here has been sent; the user decides.

## PhaseCoder — https://github.com/google-deepmind/phasecoder/issues

Paper: Dementyev, Zulfikar, Hersek, Getreuer, A. Kumar and V. Kumar, "PhaseCoder: Microphone Geometry-Agnostic Spatial Audio
Understanding for Multimodal LLMs", ICML 2026, arXiv:2601.21124. Contact routes:
- the repository's issue tracker above (public; the natural place for the evaluation script and lists);
- the corresponding-author e-mail printed on the first page of the arXiv PDF (not copied here).

What can be reproduced from public assets, by component:
- **Spatial encoder (released):** checkpoint `checkpoints/v1` with the JAX loader and `eval_step`. It outputs azimuth as a
  38-way softmax (10° bins plus no-source), distance, elevation and a 256-d embedding. Loader equivalence is shown
  (`evidence/inputs/phasecoder-official-loader-equivalence.json`). The 6M rows of Table 1 (RSL2019, LOCATA) need only this
  component and are blocked by items 1-4 and 7 below; the 1.5M rows also need the 1.5M checkpoint (item 8). (Corrected
  2026-11-28 after the independent audit, audit/notready/FINDINGS.md P1.)
- **Full system (encoder plus Gemma 3n, the multimodal LLM of the paper):** not released. There are no adapter or fine-tuned
  LLM weights, no training or evaluation data and no evaluation code in the repository, so none of its results can be
  reproduced from public assets. None of them is among the 149 conditions.

Context: the released 6M checkpoint runs, and its loader is equivalence-checked against the release
(`evidence/inputs/phasecoder-official-loader-equivalence.json`). Table 1 cannot be reproduced because the paper and repository
do not define the following.
1. **RSL2019 development set:** the list of recordings scored as "RSL dev". The corpus has 25,920 speech files at 5° steps plus
   144 NOISE and 144 TSP files, and the paper names 26,199 train and 80 test recordings.
2. **Speech-frame rule:** "Both metrics are evaluated on 250 ms non-overlapping audio frames where speech is detected". Which
   detector was used (and whether LOCATA's own VAD annotations were), its threshold, and the signal and channel it reads.
3. **LOCATA lists:** which 14 of the 15 task-2 recordings, and which task-3 recordings, were scored on the 8 NAO microphones.
   How frames with several active sources were scored, and how dev and eval were averaged.
4. **Coordinates:** the azimuth reference and direction, whether elevation is ignored, how wrap-around enters the MAE, and
   whether Acc@10 means error ≤ 10° or < 10°.
5. **RSL_100_210_F001_30.wav:** the 4-channel version of this file (the released one is stereo).
6. **Evaluation script:** ideally the script that produced Table 1. It would answer 1-4 and 7 at once.
7. **Azimuth decoding:** how an azimuth in degrees was obtained from the 38-way softmax: the centre of the argmax bin or a
   circular expectation. Also whether the no-source class took part in selecting the scored frames.
8. **1.5M checkpoint:** the small model whose rows appear in Table 1 (3 of the 7 conditions); only the 6M checkpoint is released.
9. **Loader:** the README's `checkpoint_utils.load_model()` cannot read `checkpoints/v1` as released (missing `_METADATA`); which
   orbax version or layout the checkpoint expects.

## SPATEX — https://github.com/Wenanzhi/SPATEX/issues

Context: the earlier seed rule (42 + scene index) was recovered from the published demo audio, and the released builder then
regenerates the authors' scenes. The microphone counts match on 500/500 scenes per subset. On the published six-second demo,
the regenerated mixture differs from the authors' WAV by at most one PCM16 step in 531 of 192,000 samples. The cause is
machine-dependent rounding in the room simulation; 16 and 1 threads both differ.
The released checkpoint and evaluation code on the regenerated scenes reproduce the authors' published per-scene results
(`results/per_scene/pact_full`, commit 9f9f2b5). The mean SI-SNRi difference is −0.002 dB (2-8 matched) and +0.003 dB
(4ch fixed), and the paper's Table 1 values are within 0.003. The scenes are still not byte-identical, so they cannot stand in
for the saved test sets. The request:
1. **Saved test sets:** `data/Testset/seg_2s/{1_4ch_fixed,3_var_match,4_var_unmatch}` (mixture, target, enrollment, meta), the
   files Table 1 was computed on according to the documentation. If the files cannot be shared, their SHA-256 and the
   generation machine (numpy, scipy and pyroomacoustics versions, CPU, thread count) would let the regeneration be checked.
2. **9- and 10-microphone sets:** these sets and their builder settings (two out-of-scope conditions).
3. **Fixed-array checkpoint:** `97.pt`, the checkpoint the fixed-array training rows of Table 2 use (four out-of-scope conditions).
4. (Answered here, no question needed.) dITD on 2-8 matched, 6.26 against 6.00: 486 of 500 scenes give exactly the authors'
   value. The other 14 have a GCC-PHAT near-tie in the model output (median top-two margin 0.15 %), where the official argmax
   moves by whole 125-µs lags (`evidence/inputs/spatex-ditd-near-tie-analysis.json`). The 1-LSB differences of the demo scenes
   are pure PCM16 rounding: every differing sample lies within 0.01 LSB of the rounding boundary
   (`evidence/inputs/spatex-demo-lsb-rounding.json`).

## Ready-to-send drafts (not sent; the user decides)

Each draft is self-contained for the repository's issue tracker. They ask only for the items listed above, phrased for the
authors, with no internal file names.

### PhaseCoder — new issue at https://github.com/google-deepmind/phasecoder/issues

**Title:** Evaluation details needed to reproduce Table 1 (RSL2019 dev list, speech frames, LOCATA recordings, azimuth decoding)

**Body:**
> Hello, and thank you for releasing PhaseCoder. We are reproducing Table 1 of the paper (arXiv:2601.21124) with the released
> checkpoint (`checkpoints/v1`) and the JAX loader in this repository. The model runs, but scoring it exactly as in the paper
> needs a few details that we could not find in the paper or the repository:
> 1. **RSL2019 "dev":** the list of recordings that were scored (file names), and which microphones were used.
> 2. **Speech frames:** the metrics are computed on 250 ms non-overlapping frames "where speech is detected". Which detector
>    was used (or LOCATA's own VAD annotations), with which threshold, and on which signal and channel?
> 3. **LOCATA:** which 14 of the 15 task-2 recordings, and which task-3 recordings, were scored on the NAO array; how frames
>    with several active sources were scored; and how dev and eval were combined.
> 4. **Coordinates:** the azimuth reference and direction, whether elevation is ignored, how wrap-around enters the MAE, and
>    whether Acc@10 counts errors of at most 10° or below 10°.
> 5. **Azimuth decoding:** how an azimuth in degrees is obtained from the 38-way azimuth output (centre of the argmax bin, or
>    a circular expectation), and whether the no-source class takes part in selecting the scored frames.
> 6. **RSL_100_210_F001_30.wav:** the released file is stereo; could you share the 4-channel version?
> 7. **1.5M checkpoint:** could you release the small model used for the 1.5M rows of Table 1?
> 8. **Loader:** `checkpoint_utils.load_model()` from the README cannot read `checkpoints/v1` as released (it looks for
>    `_METADATA`). Which orbax version or checkpoint layout should be used?
>
> If it is possible to share the evaluation script used for Table 1, it would answer all of the above at once. Thank you!

### SPATEX — new issue at https://github.com/Wenanzhi/SPATEX/issues

**Title:** Saved two-second test sets used for Table 1 (`data/Testset/seg_2s`)

**Body:**
> Hello, and thank you for releasing SPATEX. We are reproducing Table 1 with the released checkpoint and evaluation code.
> Rebuilding the test sets with `build_testsets.py` and the per-scene seed 42 + scene index reproduces your published demo
> audio up to PCM16 rounding. On those rebuilt scenes, the released evaluation agrees with `results/per_scene/pact_full`
> (commit 9f9f2b5) scene by scene, with the mean SI-SNRi within 0.003 dB on `1_4ch_fixed` and `3_var_match`. The rebuilt scenes
> are still not byte-identical to yours, and for `4_var_unmatch` the released array generator gives different microphone counts
> from your per-scene results. (With the per-scene seed rule above the microphone counts match on all 500 scenes, but the random
> microphone coordinates do not: on your published unmatched demo they differ by up to 0.14 m, and the demo matches only with
> your coordinates.) Could you share:
> 1. `data/Testset/seg_2s/{1_4ch_fixed,3_var_match,4_var_unmatch}` (mixture, target, enrollment, meta). If the files cannot be
>    shared, their SHA-256 and the generation environment (numpy, scipy and pyroomacoustics versions, CPU, thread count,
>    `n_workers`) would also help;
> 2. the array generator, or the microphone coordinates, used for `4_var_unmatch`;
> 3. the 9- and 10-microphone test sets and their builder settings;
> 4. the fixed-array checkpoint `97.pt` used for the fixed-array rows of Table 2.
>
> Thank you!

## Requests added after the independent audit (2026-11-28; not sent)

These questions decide conditions that are now PROVISIONAL or INVALID, or that rest on a disclosed judgment
(`research_baseline/post_hoc_decisions.json`). None of the answers may be inferred from scores.

### pyannote Community-1 — https://github.com/pyannote/pyannote-audio/issues (or the model card's discussion page)
> For the RAMC row of the Community-1 benchmark: which reference was scored? The publisher's RTTM contains a placeholder speaker
> `G00000000` in all 43 test conversations. Was it kept, dropped, or was another reference used, for example the
> `RAMC.SpeakerDiarization.Benchmark` protocol of pyannote's private database? Which UEM was applied?

### DiariZen — https://github.com/BUTSpeechFIT/DiariZen/issues
> 1. RAMC: the papers state two speakers per test conversation. Was the publisher RTTM scored with or without its placeholder
>    speaker `G00000000`?
> 2. NOTSOFAR-1: which test reference was scored: the raw annotations, or the CHiME/NOTSOFAR challenge normalization? Our
>    reconstruction from the official annotations with the CHiME-8 normalization of chime-utils matches your released training RTTMs on 526/526 sessions.
> 3. AISHELL-4: the mono conversion `sox in.wav -c 1 out.wav` applies clock-seeded dither, and one meeting (L_R004S02C01)
>    changes its speaker count with the draw. Which conversion produced the Table VIII values?
> 4. Inference batch size: were the released results computed with the checkpoint's `batch_size = 32`?

### LS-EEND — https://github.com/Audio-WestlakeU/FS-EEND/issues (the LS-EEND code lives in the same organization)
> Table VII (AMI): were the DER values computed with `metrics.py` (10 ms labels), as the README's evaluation step describes, or
> with the `preliminary_DER` of the Lightning test step (100 ms model frames)? With the released AMI checkpoint, `metrics.py`
> gives 21.21 / 21.57 / 17.60 (eval / dev / test with oracle SAD), and the test step gives 20.74 / 21.05 / 16.65. Which 8 kHz
> resampling was used?
>
> Added 2026-11-29 after a first-divergence check (audit/lseend-divergence/REPORT.md); no stage contradicts an official
> specification, so these are the open points:
> 1. the exact 16->8 kHz command and version (dither, int16 or float), or your ami/mhs/data/{dev,test} wav.scp, segments, utt2spk
>    and reco2dur with WAV SHA-256;
> 2. which AMI reference (e.g. BUT AMI-diarization-setup only_words, which commit);
> 3. whether metrics.py ran with 10 ms labels, collar 0 and median 1 (its __main__ defaults are 50 / 11);
> 4. max_speakers 4 (ami_infer.yaml) or 5 (paper Sec. III-E);
> 5. for the oracle-SAD rows, whether sad_post_process.py:61 was active and its output scored by metrics.py with datatype "sad_post".

### Nemotron 3 Diarization — https://huggingface.co/nvidia/ (model card discussion)
> For AliMeeting: which microphone feeds the far-field condition, and how is the near-field headset mix built (sum, mean, or
> per-channel)?
