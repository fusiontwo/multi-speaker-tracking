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
  (`evidence/inputs/phasecoder-official-loader-equivalence.json`). Table 1 localization (RSL2019, LOCATA) needs only this
  component, and is blocked solely by items 1-4 and 7 below.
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
