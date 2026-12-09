# Author requests and replies

On December 8 we checked the existing correspondence against the requests below.

On December 9, both authors' Git repositories advertised one main branch and zero tags. The seven reachable SPATEX commits contained one weight file, `checkpoints/spatex_variable.pt` (epoch 85). The six PhaseCoder commits contained the single `checkpoints/v1` tree. We checked all tree paths, including deleted historical filenames. [SPATEX history](https://github.com/Wenanzhi/SPATEX/commits/9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05/) · [PhaseCoder history](https://github.com/google-deepmind/phasecoder/commits/7db2e47c4653041d5a526236f6f61e44debf3efa/)

The December 9 incoming-mail check found no new replies for these models since December 8. For RSL QA, the RSL2019 authors identify RSR2015 as their playback source. We recovered its 30 Part I prompts from the source authors' Appendix A, and checked the local recording-to-phrase assignments on the original waveforms. The remaining PhaseCoder request is for the authors' actual retained recording pairs, transcriptions and QA bindings. [RSL2019 corpus](https://bidishasharma.github.io/RSL2019/) · [RSR2015 Appendix A](https://hal.science/hal-01926338/document) · [Local reference evidence](../audit/sprint-20261208/rsl-published-references.json)

- On November 28 the PhaseCoder request covered the Small checkpoint, LOCATA and RSL recording IDs, speech masks, overlap handling, temporal alignment, aggregation, Gemma LoRA weights, spatial projector and inference/evaluation code. The searched correspondence contains the outgoing request. An additional item for the same thread is the official SFT manifest with scene, prompt and answer bindings.
- The November 28 SPATEX request for evaluation data received a December 1 reply identifying all seven evaluation sets. All seven are already verified. The remaining fixed-array request is for `mctatt_logit_mean_fixed4_3090/97.pt`, its SHA-256 and matching configuration for Table 3 and the Figure 2 direction offsets (0°, 5°, 10°, 15°). [Verified evaluation archive inventory](../audit/completion-20261203/spatex/author-release.json)
- The following historical drafts document earlier searches and requests. Their dates matter when interpreting availability.

## Re-check of public official material (checked 2026-11-29 12:30 KST)

Time-boxed, read-only. Each source was compared with the pinned state (SPATEX 9d0cd2d5, PhaseCoder 7db2e47, FS-EEND/LS-EEND
adcdde13; last check 2026-11-29 02:50). Result: **no new official material for any of the three models**; no condition changes
status, and every request below is still needed.
- **All three GitHub repositories** (`gh api` repos, branches, tags, releases, commits, activity, events, issues/PRs in all states,
  issue comments, forks, `git ls-remote`):
  - HEAD is still the pinned commit, `main` is the only ref, with 0 tags, 0 releases, no force-push and no deleted branch.
  - Events since the last check are stars and forks only.
  - SPATEX: 0 issues; Pages last built 2026-09-28 from 9d0cd2d5.
  - PhaseCoder: 0 issues; discussions disabled.
  - FS-EEND: issues #1-#31 unchanged; newest activity is #28 on 2026-09-22 and #31 (open, 0 comments) on 2026-09-17.
- **arXiv** (export API): no new versions.
  - PhaseCoder: 2601.21124v2 (2026-08-05).
  - SPATEX: 2611.03119v1 (2026-11-02, "Submitted to ICASSP 2027").
  - LS-EEND: 2410.06670v2 (2025-09-08).
- **Hugging Face** (`/api/arxiv/<id>/repos`, model/dataset/space search):
  - Nothing for PhaseCoder or SPATEX.
  - LS-EEND: three third-party CoreML/ONNX conversions only (FluidInference/ls-eend-coreml, GradientDescent2718/LS-EEND-ONNX,
    aoiandroid/ls-eend-coreml; last modified 2026-04/05). These are not author material.
- **Zenodo and DataCite**: Zenodo has 0 records for any model or repository name. DataCite lists only the arXiv DOIs.
- **PhaseCoder papers and venue pages**:
  - The PMLR record (mlresearch/v306, last commit 2026-09-29) still has `extras: []`.
  - The ICML virtual page still links only the poster and OpenReview.
  - OpenReview is still behind a challenge page (403 `ChallengeRequiredError`, also for a server-side fetch), so it stays unread.
  - Kaggle Models: no PhaseCoder entry (`kaggle.com/models/google/phasecoder` returns 404).
  - google-deepmind has no new audio repository; the authors' public repositories and gists are unchanged.
- **SPATEX author account**: the author's other repositories have the same heads as on 2026-11-28, and there are 0 gists.
  GitHub code search for `1_4ch_fixed` and `3_var_match 4_var_unmatch` finds only the official repository.
- **LS-EEND**:
  - The README's Drive file `ls_eend_ami_allspk_model.ckpt` is 49,977,074 bytes, last modified 2025-08-26 07:53:49 GMT.
    This is the same size as the evaluated `ami.ckpt`. Read from a 1-byte range request; nothing was downloaded.
  - Audio-WestlakeU has no new repository; the first author's account still has only the EEND_PyTorch fork.
  - IEEE Xplore 11122273 (DOI 10.1109/TASLPRO.2025.3597446) lists no multimedia or supplementary item. Its PDF is still not
    readable from this environment.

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

Checked 2026-11-29 12:30 KST: no new official material.
- HEAD is still 7db2e47, with no tags or releases.
- `checkpoints/v1` (6M) is still the only checkpoint; the 1.5M checkpoint is still unreleased.
- No RSL2019 or LOCATA list, speech-frame rule or azimuth convention has been published.
- The Gemma-based full system is still unreleased.
- Items 1-9 below are unchanged.

Context: the released 6M checkpoint runs, and its loader is equivalence-checked against the release
(`evidence/inputs/phasecoder-official-loader-equivalence.json`). Table 1 cannot be reproduced because the paper and repository
do not define the following.
1. **RSL2019 development set:** the list of recordings scored as "RSL dev". The corpus has 25,920 speech files at 5° steps plus
   144 NOISE and 144 TSP files, and the paper names 26,199 train and 80 test recordings.
2. **Speech-frame rule:** "Both metrics are evaluated on 250 ms non-overlapping audio frames where speech is detected". Which
   detector was used (and whether LOCATA's own VAD annotations were), its threshold, and the signal and channel it reads.
3. **LOCATA Table 1:** please provide the 16 task-1 and 14 task-2 recording IDs by official split, including which of the 15 available task-2 recordings was omitted. The published method specifies the first eight NAO microphones. How were simultaneously active sources matched, and how were frames, recordings and dev/test combined? Table 1 identifies tasks 1 and 2. Appendix Figure 4 illustrates task 3 separately. [Published paper](https://proceedings.mlr.press/v306/dementyev26a.html)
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

**2026-12-03 update.** The authors supplied the seven two-second evaluation sets through Hugging Face. All seven archives, 3,500 scenes and 10,500 WAVs are already in the A/B evaluation. The earlier requests for evaluation audio and geometry below are closed. Please share the fixed-array-trained `tac_deftan2_mimo_tse/mctatt_logit_mean_fixed4_3090/97.pt` named in the archived experiment index, its checkpoint SHA-256 and the matching evaluation config for Table 3. For the 9–10 microphone unmatched dITD discrepancy, author per-scene scores or the enhanced audio used for the published 6.89 µs would allow direct comparison. The earlier correspondence below is retained as history. [Author release](https://huggingface.co/datasets/Heiheihaha17/SPATEX-testsets/tree/e644e8496c99e74b259bc01e1f098553ae0d0ef9) · [A/B evidence](../evidence/inputs/spatex-official-20261202.json)


Checked 2026-11-29 12:30 KST: no new official material.
- HEAD is still 9d0cd2d5, with 0 issues, tags or releases.
- No copy of `data/Testset/seg_2s/*`, no scene manifest, no fixed-array `97.pt` and no 9-10 microphone assets on GitHub,
  Hugging Face or Zenodo.
- Items 1-3 below are unchanged.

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

## Drafts (sent by the user; reported in their message of 2026-11-30 about 11:05; no answer recorded yet)

Each draft is self-contained for the repository's issue tracker. They ask only for the items listed above, phrased for the
authors, with no internal file names.

### PhaseCoder — new issue at https://github.com/google-deepmind/phasecoder/issues

**Title:** Evaluation details needed to reproduce Table 1 (RSL2019 dev list, speech frames, LOCATA recordings, azimuth decoding)

**Body:**
> Hello, and thank you for releasing PhaseCoder. We are reproducing Table 1 of the paper (arXiv:2601.21124) with the released
> checkpoint (`checkpoints/v1`) and the JAX loader in this repository. We are asking only about the spatial-encoder
> localization rows of Table 1. We understand that the Gemma-based multimodal system is not released, and we do not ask about
> it. The model runs, but scoring it exactly as in the paper needs a few details that we could not find in the paper or the
> repository:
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

### SPATEX — historical draft, superseded by the author release at https://github.com/Wenanzhi/SPATEX/issues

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

### LS-EEND — new issue at https://github.com/Audio-WestlakeU/FS-EEND/issues

**December 8 draft for the Oracle SAD rows.** Using the released AMI checkpoint, our Oracle SAD DER is 17.306410% on eval and 17.836695% on dev. Could you share the per-meeting Oracle SAD RTTMs or per-meeting reference duration, miss, false alarm and confusion from the published run? If only two examples are available, IS1009b (eval) and IB4002 (dev) have the largest confusion counts in our outputs. The corresponding wav.scp entries, reference/UEM revision and checkpoint hash would identify the upstream inputs. Aggregate error counts and commands are sufficient to start the comparison.

Additional questions from the December 3 full-split rescore (draft, unsent):

> Using SoX 8 kHz inputs and five output speakers we measured raw DER of 21.4512% on dev and 20.9926% on eval. Both scorers agreed on the raw error counts for all 34 meetings. Is the public checkpoint with SHA-256 `5b1df8f050faabda0432a650567c0e4db9826e54ba7d709677bfe3e62db5a73e` the checkpoint used for Table VII? On IB4002 our raw score is 70.3135%. Could you provide the 8 kHz waveform hash and the score or RTTM from the evaluated system for that meeting? A short posterior or embedding trace with its timestamps would help us locate the first stage of disagreement. What values of max_speakers, subsampling and scorer arguments produced your table?

Drafted 2026-11-29 12:30 KST; NOT SENT. This consolidates the LS-EEND questions in the audit section below. The body does not
claim that any one stage causes the difference.

**Title:** LS-EEND on AMI (Table VII): 8 kHz preprocessing, resampling and scoring details

**Body:**
> Hello, and thank you for releasing LS-EEND and the AMI checkpoint. We are reproducing Table VII (AMI headset mix) of the
> paper (arXiv:2410.06670, IEEE TASLP) with the released code (commit adcdde13) and `ls_eend_ami_allspk_model.ckpt` from the
> README. We follow the README: the test step, then `metrics.py` with 10 ms labels, no collar and no median filter, and
> `ami_infer.yaml` as released. We obtain DER Dev 21.57 / Eval 21.21, and with oracle SAD Dev 17.92 / Eval 17.60. The paper
> reports 20.97 / 20.76 and 16.74 / 16.66. We have not identified the cause of the difference. Several steps before scoring
> are not specified in the paper or the repository, so we cannot check them against your setup. Could you share the
> following?
> 1. **Preprocessing commands:** the exact commands that produced the AMI Dev and Eval data directories used for Table VII,
>    from the AMI release to `wav.scp`, `segments`, `utt2spk`, `reco2dur` and the reference RTTM. In particular:
>    - which audio stream was used (Mix-Headset);
>    - which annotation the reference RTTM was built from (for example word-level only, or words plus vocal sounds), and from
>      which setup or commit;
>    - how the RTTM was converted to `segments`.
>
>    If possible, the data directories themselves would help.
> 2. **Resampling to 8 kHz:** the implementation of the down-sampling:
>    - the tool and its version (for example sox, ffmpeg/soxr, librosa, torchaudio or Kaldi);
>    - the filter and its parameters (for example the sox `rate` quality, phase and bandwidth options, the soxr precision, or
>      the librosa `res_type`);
>    - whether dither was applied, the output sample format (16-bit integer or float), and any gain or normalization;
>    - whether the files were converted offline or resampled while loading.
>
>    The SHA-256 of a few of the 8 kHz WAV files (for example IS1008a and IS1009a) would also let us check our conversion
>    directly.
> 3. **Evaluation protocol:**
>    - **Scorer:** `metrics.py` as in the README step (10 ms labels), the `preliminary_DER` printed by the test step (100 ms
>      frames), or an external scorer (md-eval or dscore, and with which options).
>    - **Collar and median filter:** the paper uses no collar for AMI, while the `metrics.py` `__main__` default is 50 frames.
>      The README uses no median filter for AMI, while the code default is 11. Which values produced Table VII?
>    - **Overlap handling and scored region:** was overlapped speech scored in full, for all speakers? How were frames with
>      more active speakers than the model's maximum treated? Was the whole file scored, the reference extent, or a UEM?
>    - **File lists:** the meeting IDs of the Dev (18) and Eval (16) sets. Is the DER pooled over all meetings or averaged per
>      meeting?
>    - **Maximum number of speakers:** `max_speakers` 4, as in `ami_infer.yaml`, or 5, as Section III-E of the paper suggests?
>    - **Oracle-SAD rows:** was the SAD post-processing run (`sad_post_process.py`, whose line 61 is commented out in the
>      release), and was its output scored by `metrics.py` with `datatype="sad_post"`?
> 4. **Checkpoint:** is the released `ls_eend_ami_allspk_model.ckpt` the model behind Table VII?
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
> gives 21.21 / 21.57 / 17.60 (Eval / Dev / Eval with oracle SAD), and the test step gives 20.74 / 21.05 / 16.65. Which 8 kHz
> resampling was used?
> (Label corrected 2026-11-29: the third value is Eval with oracle SAD. It was previously written as "test", the same split
> as the paper's Eval.)
>
> Added 2026-11-29 after a first-divergence check (audit/lseend-divergence/REPORT.md); no stage contradicts an official
> specification, so these are the open points:
> 1. the exact 16->8 kHz command and version (dither, int16 or float), or your ami/mhs/data/{dev,test} wav.scp, segments, utt2spk
>    and reco2dur with WAV SHA-256;
> 2. which AMI reference (e.g. BUT AMI-diarization-setup only_words, which commit);
> 3. whether metrics.py ran with 10 ms labels, collar 0 and median 1 (its __main__ defaults are 50 / 11);
> 4. max_speakers 4 (ami_infer.yaml) or 5 (paper Sec. III-E);
> 5. for the oracle-SAD rows, whether sad_post_process.py:61 was active and its output scored by metrics.py with datatype "sad_post".

Checked 2026-11-29 12:30 KST: no new official material.
- The FS-EEND HEAD is still adcdde13, with no tags or releases.
- Issues #1-#31 are unchanged since the snapshot of 2026-11-29 01:31.
- The Drive `ami.ckpt` is unchanged (size and 2025-08-26 modification time).
- No arXiv v3, and nothing in the IEEE supplementary items, specifies the 16 -> 8 kHz conversion, the preprocessing commands or
  the scoring protocol.
- The 8 kHz conversion remains only the **first stage that cannot be verified**. It is not a demonstrated cause of the
  difference: no tested variant closes the gap.
- The ready-to-send draft below consolidates the questions above into the three items that decide the comparison:
  preprocessing commands, resampling implementation and evaluation protocol.

### Nemotron 3 Diarization — https://huggingface.co/nvidia/ (model card discussion)
> For the 20 AliMeeting Near and 160 NOTSOFAR-1 MHM inputs, could you share the manifest and the command used to produce each mono input? We need the included headset channels, alignment, per-channel gains, combining operation, amplitude conversion and resampling. A channel list per meeting plus one preparation script or checksums of the resulting PCM would let us compare our existing predictions at all four latencies.

## December 7 requests prepared for the authors

**DiCoW v3.3 authors.** We are reproducing the NOTSOFAR-1 Small-SDM oracle and estimated-speaker results with the released checkpoint. For a Plaza speaker the collated target decoded alone produces the same output as the unpadded singleton. Decoding the same tensor alongside the other speaker changes a native segment timestamp by 20 ms. Could you share the paper run's ordered cut/speaker roster, sampler settings, per-device batch size, number of ranks, last-batch policy, and the exact generation configuration or command? A roster of identifiers and configuration is sufficient.

**Dixtral authors.** Could you share the input PCM SHA-256 or preprocessing command, ordered batch IDs and raw Beth output for `MTG_32069/sc_plaza_0/ch0.wav` from the 24.3% NOTSOFAR-1 cpWER run? The published WAV at SHA-256 `9b2db48de5e36a34ab6b851a73278ceea6dd38307b8093f2d3c66f0c1756dc6a` yields a 4,000-token continuation with the released model. A single −7.273046 dB gain on all speakers in that recording yields EOS at token 444 and reduces its cpWER errors from 4,019 to 308 with the same decoder. The published-run output would let us compare the two generation paths. For the separate QA and summary conditions, the evaluation manifests, microphone selection, reference-answer revision, judge prompt/model revision and ROUGE-L aggregation script remain outstanding.

**Community-1 authors.** Could you identify the pipeline commit, model revision and dependency lock used to produce the MSDWild value of 22.8, and share the corresponding RAMC recording list, RTTM/UEM filenames and protocol revision? Two public MSDWild pipeline versions score differently on the full 490-item roster.

These additional drafts have not been sent.
