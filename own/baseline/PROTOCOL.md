# Acceptance policy

The unit is a model, a released checkpoint revision, a dataset and partition, and a published evaluation condition. The source of the target number must distinguish the paper, a release card and a later leaderboard. Compare absolute differences in the units reported. Fix tolerances before processing benchmark audio: 0.10 percentage points for DER, WER, CER and classification accuracy, 0.10 dB for separation, 0.10 degrees for angular errors, 0.01 for unit-interval metrics. Compare unrounded observations. Every reported primary metric in a unit must pass.

FULLY_REPRODUCED requires all expected recordings, official input channel, references, preprocessing, checkpoint, decoding, postprocessing and scorer. Repeat a passing unit once from raw audio in a separately provisioned environment. Preserve source revisions, configuration, environment, per-recording inputs and outputs, hashes and complete execution logs. Paper-level success requires all paper claims in scope. An example, data preparation, rescoring or an unverified protocol cannot establish a benchmark score.

Record the first divergence in order of dataset, preprocessing, checkpoint, inference, postprocessing and scoring. Save failing artifacts. Test code fixes on a minimal input before a new full run. Freeze all parameters selected by the authors. Distinguish an unavailable asset (BLOCKED), an observed mismatch, a smoke test and incomplete work.

For ArrayDPS, the PESQ acceptance tolerance is 0.01 PESQ units. Apply the same absolute tolerance to each within-mixture standard deviation as to its corresponding mean. Determine each oracle maximum separately for each metric and use only the mixture reconstruction SNR to select the likelihood trial. The two-speaker and three-speaker MERL controls are dataset or runtime diagnostics. No benchmark separation-quality score had been computed when these additional conditions were registered.

PhaseCoder v2 Appendix B gives the signed `atan2(y, x)` label and an endpoint-inclusive grid. With 37 directional classes, these equations imply a candidate grid of −180° to +180° in 10° steps. The release notebook uses 0° to 360° with the endpoint excluded. Figure 2 shows fractional waveform amplitudes and Figure 4 shows a discrete azimuth trajectory on LOCATA Task 3. Before any new RSL or LOCATA Table 1 evaluation, compare these two documented interpretations on a fixed independent control. Use the first lexicographic 16 kHz WSJ0 development utterance, the four published STARSS23 microphone positions, a horizontal source at 1.5 m in each of eight directions beginning at 0° and spaced by 45°, and the four highest-energy 250 ms windows of the dry speech. Retain the two decodings and all posterior probabilities. Check the published Task 3 trajectory independently of model outputs. Do not choose any additional rotation, per-recording gain or angle mapping using benchmark scores.

## LS-EEND AMI speaker limit check

Section III-E uses the maximum speaker count in the training set at inference. Table II and the 136 public AMI training RTTMs put this maximum at five. The released AMI inference YAML sets it to four. Compare these two documented settings on the shortest development meeting, using the verified new 8 kHz input and checkpoint. Compare the first four activity tracks and the extra track at the published threshold. Keep the release setting for the reported benchmark. Do not choose an upper bound using the evaluation DER.

## PhaseCoder Figure 4 time grid

The paper uses 250 ms non-overlapping frames for Table 1 and describes a 160 ms hop for its spatial-token sequence. Of 55 independently digitized Figure 4 marker centers, 51 are within one horizontal pixel of integer multiples of 160 ms from time zero. For this qualitative plot, compare the signed 10-degree output on the identified Task 3 recording at the printed 160 ms spacing. Use the 51 unambiguous centers for the comparison. At each grid instant report all three conventional placements of a 250 ms window (beginning, midpoint, end). Do not fit a time lag or angular offset. Keep Table 1's non-overlapping protocol.

## RAMC speaker identities

DiariZen Table I specifies exactly two speakers in each of the 43 RAMC test conversations. The dataset publisher's RTTM converter also emits G00000000, which occurs in all 43 recordings in addition to both participants. Before looking at the first model's complete RAMC score, preserve the publisher's RTTM and separately score the two identified participants as a diagnostic with the original hypotheses and scorer. Exclude only G00000000 in that diagnostic. Keep the scored time region unchanged. Check the source transcripts to establish what the placeholder represents. Neither numerical closeness nor an inferred treatment of unknown intervals establishes the paper's reference protocol.

## Community-1 AISHELL-4 input

The authors identify microphone 1 with AISHELL.SpeakerDiarization.Benchmark.test and archive a separate MixBenchmark. The 3.1 card attributes its 12.2% DER to Benchmark.test. The Community-1 comparison row carries forward the same 12.2% and reports 11.7% for the new model. Use the zero-based channel index 0 in the database passed to the official benchmark. This identification follows the named legacy comparison. The Community-1 card does not separately publish a channel manifest. Keep the eight-channel averaged inference as a diagnostic. [Author protocol](https://github.com/FrenchKrab/IS2023-powerset-diarization/blob/6e87578f24891d5b61e0dcd0e5ab4a085a65e251/README.md) · [3.1 card](https://github.com/pyannote/hf-speaker-diarization-3.1/blob/0c6d72ac70c2dca2b11b236f5ca3d54d0c133109/README.md) · [Community-1 card](https://huggingface.co/pyannote/speaker-diarization-community-1)

## PhaseCoder moving-source evaluation

Section 4.1 additionally reports 9.85° MAE for LOCATA Task 3. Use the three development and five evaluation recordings, NAO microphones 1–8 in released order, and the same non-overlapping 250 ms windows as the static analysis. At each center, use the array sample clock, nearest valid tracking timestamp and source activity at that microphone-array time. Report MAE among detected directions and MAE conditional on official speech activity, using the signed 10° grid for both. Preserve the pooled frames and unweighted mean of the two splits. The paper does not identify its VAD, silence handling or exact Task 3 averaging rule, so these are diagnostic scores. The existing raw recording identified from Figure 4 has the same window grid and will be counted once.

## PhaseCoder RSL development population

The RSL2019 authors describe recordings of RSR2015 speech at azimuth intervals of 5°. PhaseCoder Section 4.1 describes TIMIT speech at azimuth intervals of 10°. Original development filenames include angles halfway between the reported 10° positions. Before the full development score is available, register the two subsets by source filename angle modulo 10, retain each count and score, and also report the complete archive population. Use original source azimuths for the angular errors. No subset or WebRTC setting establishes the authors' exact selection. [Dataset authors](https://bidishasharma.github.io/RSL2019/) · [PhaseCoder Section 4.1](https://arxiv.org/abs/2601.21124v2)

## Dixtral native QA batching

Use the released `+decode_qa=qa_ft` evaluator with the merged Dixtral_QA checkpoint, four questions per batch in release order, beam 1 and 1,000 new tokens. Paper §3.2.2 scores one generated summary per speaker and device against the best of five references. The released loader presents each reference as a separate example with the same prompt. Preserve all five native answers and their original four-row batch companions. If all five answers agree, score that text once. If the native answers differ, report the first occurrence in source order as a diagnostic and retain all alternatives. The authors' choice among differing answers would then be needed to establish the exact protocol. [Paper](https://arxiv.org/abs/2606.18134v1) · [QA decoding configuration](https://github.com/BUTSpeechFIT/Dixtral/blob/5f5a57f1b99cea3d5cb3bedd80f0efd470b0e453/configs/decode_qa/qa_ft.yaml)

## DiCoW evaluation batch order

Use the order returned by the released LhotseLongFormDataset on each complete source manifest. For estimated turns, preserve the predicted RTTM speaker labels in the direct cutset named by the EMMA submission script. The separate reference-aligned export is for enrollment diagnostics. [Released input selection](https://github.com/BUTSpeechFIT/TS-ASR-Whisper/blob/4f100c039dd14e4a329afb9e5159eba70bd634aa/scripts/create_emma_submission_dicow.sh#L75-L85) The official single-device sampler uses two speaker examples per batch. Split subprocesses only after a complete batch or the last example. The run verifier compares the ordered list of (cut, speaker) batches with the batches actually decoded. A completed batch from this clean rebuild can be retained when its inputs, neighbours, masks, source revision, checkpoint, installation and report digest all agree. Store an explicit reuse receipt. Earlier scores with changed batches remain available as protocol-unverified measurements.

## ArrayDPS fixed-observation spectrum reuse

Use the already registered first Table 2 observation and primary trial-0 seed for the 400-step candidate check. Keep the existing prior, guidance, temporal padding, IVA, solver, dtype, seed and diffusion schedule. Check bitwise equality of the filter, spatial images and both guidance gradients for 2- and 3-speaker controls on CPU and CUDA. For the full trial, require byte-identical channel-one estimates and the same reconstruction SNR as the saved verified raw baseline for this seed. Report any difference and the measured time, including unfavourable results. These implementation checks do not change the paper-score criteria.

## DiariZen AISHELL-4 repeatable SoX dither

Registered 2026-11-28 02:00 KST, before any audio was converted or scored under this rule. The authors' mono conversion `sox in.wav -c 1 out.wav` seeds its dither from the clock, so two conversions of the same recording differ by up to two PCM16 units. In `L_R004S02C01` that noise alone moves both checkpoints between five and six speakers, and the first conversion (A) is inside the tolerance for both checkpoints while the second (B) is outside for both. Run one further pair with the authors' command and SoX's documented repeatable flag (`sox -R in.wav -c 1 out.wav`, SoX 14.4.2 from the same binary) in both installations. Require byte-identical mono PCM between the two installations before inference. Use the same release TOML, batch override, dscore command and reference as the existing runs, for both checkpoints. This is the only additional conversion: do not try `-D`, other seeds, other SoX builds or any per-recording choice, and report the result whatever it is. The two earlier clock-seeded conversions stay in the evidence as measured, and a pass under this rule is reported together with the earlier out-of-tolerance repeat.

## MOSS Podcast stop position control

Registered 2026-11-28 02:28 KST, before the control was decoded. Podcast `val_000000` (2,958 s) ends with EOS after 16,347 generated tokens at 2,063.77 s, and 18 of 25 episodes end at 16,330–16,479 generated tokens. Upstream issue OpenMOSS/MOSS-Transcribe-Diarize#26 reports the same stop near 16.3k tokens on three decoders. Decode the same episode once more with its first 600 s removed losslessly (2,358 s remain) and nothing else changed: release processor, timestamp prompt, greedy decoding, 65,536-token limit, revision `10304d9`. If the stop is tied to the number of generated tokens, EOS comes again at about 16.3k–16.5k tokens and the transcript runs past 1,463.77 s of the trimmed file, the point where the full-episode run stopped. If the stop is tied to the audio content, EOS comes at about 1,464 s after roughly 11.5k tokens. Report the token count, the last timestamp and whether the final segment is complete, whatever the result. This is a diagnosis of the released weights. It is not a way to score the Podcast condition: the official procedure decodes each episode in one pass and stays the scored protocol.

## Community-1 AliMeeting single-meeting sensitivity control

Registered 2026-11-28 02:40 KST, before any perturbed input was decoded. The published pyannote 3.1 AliMeeting output names reference speakers `8031`–`8034`, so the integer/string label collision seen with a `1`–`4` reference cannot have occurred in the authors' scoring. Their reference speech time (44,840.78 s) equals ours, and the difference between 21.1467% and the card's 20.3% (379 ± 22 s of error) equals the effect of one meeting, `R8004_M8006_MS805`, having four speaker clusters instead of five (386.7 s). Test whether that cluster count is numerically unstable: decode this one meeting on CPU with the release pipeline, once unchanged and eight times after adding triangular dither of at most one PCM16 unit (NumPy `default_rng(seed)`, seeds 0–7, `integers(0,2)+integers(0,2)-1`), and score each output against the same reference and evaluated region. Report the speaker count and meeting DER of all nine runs. This is a diagnosis: the scored condition keeps the unperturbed official inputs, and no perturbed output replaces a benchmark result.

## Nemotron AMI SDM sensitivity control

Registered 2026-11-28 03:10 KST, before any perturbed input was decoded. The AMI SDM input (Array1-01, 16 meetings), references, checkpoint, script and streaming settings match every documented item of the model card, the two installations agree exactly, and the 30.4 s setting still differs from the card (DER 11.426 vs 11.14, 13 vs 14 of 16 speaker counts). NeMo pull request #16276 names AMI SDM at 30.4 s as the one configuration that moved more than 0.5 points under a precision change. Test whether the speaker count and DER of this condition are numerically unstable: decode the 16 meetings eight times with triangular dither of at most one PCM16 unit added to the input (NumPy `default_rng(seed)`, seeds 0–7, `integers(0,2)+integers(0,2)-1`), with the command of the scored run otherwise unchanged (bf16, batch 32, 30.4 s latency settings, collar 0, overlap scored). Report DER, speaker counting accuracy and the per-meeting counts of all eight runs next to the unperturbed run. This is a diagnosis of sensitivity: no perturbed output replaces a benchmark result, and no seed is selected.

## Dixtral AMI SDM runtime control

Registered 2026-11-28 11:25 KST, before the control was decoded beyond the four cuts an earlier session had left. On the pinned PyTorch 2.10.0 runtime the official decode of the 110 AMI SDM cuts gives cpWER 19.6851% (17,692 errors in 89,875 words) against the published 19.4; the three LibriSpeechMix conditions pass on the same runtime. The 300 s cuts come from the authors' `utils/chunk_longform_cutset.py`, the configuration, weights, requirements and scorer are the released ones, and `use_flash_attention` is never read by the code. On the first four cuts the earlier installation (PyTorch 2.8.0, same transformers 4.55.0, lhotse 1.28.0, meeteval 0.4.2, same GPU) made 1,274 errors where the pinned runtime makes 1,287, with scattered one-to-nine-word differences in the transcripts. Decode the remaining 106 cuts once in that earlier installation with nothing else changed (`python -u tools/run_dixtral_asr.py ami-sdm`, first environment only) to measure how far the runtime alone moves the full-split score. Whatever the result, it is a diagnostic: the authors' requirements pin PyTorch 2.10.0, so this run cannot count as a reproduction and the AMI SDM condition keeps the pinned-runtime result. If the two runtimes differ by less than 0.10 points the runtime is ruled out as the cause; if they differ by more, the per-cut differences are reported and the cause stays open until the operation that differs is identified.

## Dixtral NOTSOFAR-1 repetition control

Registered 2026-11-28 11:30 KST, before any control was decoded. On the pinned PyTorch 2.10.0 runtime the official decode of the 160 NOTSOFAR-1 eval-small single-channel sessions gives cpWER 25.6773% (60,528 errors in 235,726 words; 11,328 insertions) against the published 24.3, so the independent run was not started. One session, `sdm_MTG_32069_sc_plaza_0` (roster index 61), has 4,019 errors on 1,349 reference words: the transcript of speaker Beth is 3,994 words against 395 in the reference, the phrase "i mean it is just it is a bit worrying that" repeated up to the 4,000-token generation limit of the released configuration. The same meeting on the other device (`meetup_0`) has 321 errors. The whole-split excess over the published rate is 3,247 errors. Test whether this repetition is numerically unstable: decode this one session, with the released code, configuration, weights and its native speaker batches, (a) once in the earlier installation (PyTorch 2.8.0, other packages equal) from the unchanged audio, and (b) four times in the pinned runtime from audio with one PCM16 step of triangular dither added (`default_rng(seed)`, `integers(0,2)+integers(0,2)-1`, seeds 0–3, the generator of the earlier sensitivity controls). Report for each run the words produced per speaker and the cp errors of the session. If the repetition is absent in any control, it is a numerically unstable event and the published score is consistent with a run in which it did not occur; if it is present in all five, it is a stable property of the released weights on this input. In both cases the condition stays a mismatch at the value measured on the unmodified input in the pinned runtime, and no transcript from a control replaces the scored one.

## Dixtral AMI SDM early-stop control

Registered 2026-11-28 11:33 KST, before any control was decoded. In the scored pinned-runtime AMI SDM run, 10 of the 276 target-speaker inputs with at least 100 reference words received a transcript shorter than half the reference, 1,590 words missing in total; the whole-split excess over the published rate is 256 errors. The two largest cases are `sdm_IS1009b-9-2`, speaker FIO089 (17 words, the first 17 of the 390-word reference, then end of sequence) and `sdm_ES2004c-6-0`, speaker FEE016 (11 words against 254). Test whether such an early stop is numerically unstable: decode each of these two 300 s cuts, with the released code, configuration, weights and native speaker batches, (a) once in the earlier installation (PyTorch 2.8.0) from the unchanged audio and (b) four times in the pinned runtime from the meeting audio with one PCM16 step of triangular dither (`default_rng(seed)`, `integers(0,2)+integers(0,2)-1`, seeds 0–3). Report the words produced per speaker and the cp errors of the cut for every run. If the named speaker's transcript recovers to more than half of the reference in any control, the early stop is a numerically unstable event whose size exceeds the whole-split excess, and the published score is consistent with a run in which it did not occur; if it stays short in all five, it is a stable property of the released weights on this input and the excess remains unexplained by it. In both cases the condition stays a mismatch at the value measured on the unmodified input in the pinned runtime, and no transcript from a control replaces a scored one.

## RAMC reference definition

Registered 2026-11-28 after the section "RAMC speaker identities". That section required proof other than numerical closeness; two author-published artifacts now give it (`tools/ramc_reference_definition.py`, `evidence/inputs/ramc-official-reference-definition.json`). (1) Plaquet and Bredin published the per-frame reference targets of pyannote's private protocol `RAMC.SpeakerDiarization.Benchmark` (test, 43 files, 2024-02-02). They have two labels in every file and, on 16,175,012 frames at least 60 ms from a transcript boundary, never differ from the two participants with every G00000000 row dropped; they differ from the publisher RTTM on 411,783 frames and from the FrenchKrab converter, which marks "[+]" rows as overlap, on 96,507. (2) Five RAMC result tables of BUTSpeechFIT/DiaPer give a dscore reference time per file that equals the same two-participant reference within 0.1 s on all 43 files; the other two definitions differ by more than four minutes on some file. The scored reference is therefore the publisher RTTM without G00000000 rows (`.artifacts/data/ramc-speaker-reference`), with each release's own scorer unchanged: the benchmark UEM and `DiarizationErrorRate(collar=0, skip_overlap=False)` for Community-1, `score.py --collar 0` without a UEM for DiariZen. Stored outputs are re-scored; nothing is re-inferred (`tools/ramc_two_participant_rescore.py`). Limits, to be reported with the result: the scores under each candidate were already known when this was registered; the pyannote artifact predates the Community-1 benchmark by 18 months; the BUT tables come from the DiariZen authors' laboratory, not from the DiariZen release, whose papers only state two speakers per RAMC recording. The publisher-reference scores stay in the notes.

## LS-EEND AMI oracle-SAD scoring

Registered 2026-11-28 after an audit of the released code (`evidence/inputs/lseend-oracle-sad-official-scorer.json`). The only oracle-SAD code of the release is `sad_func` in `LS-EEND/sad_post_process.py`; with the 10 ms labels the pinned script loads it stops with a shape error, so it runs only on labels at the 100 ms model frames. Its decisions are counted with the release's own `pit_loss_multispk` and `report_diarization_error` on those frames, the counter behind the accepted raw AMI entries. NIST md-eval-22 and pyannote.metrics give the same miss, false-alarm, confusion and total counts on both splits. The paper's raw-minus-SAD difference (4.10 eval, 4.23 dev) agrees with this count (4.08, 4.21) and not with the released 10 ms `metrics.py` (3.62, 3.65). A split passes when this count is inside 0.10 in both installations. No unmodified official program prints an oracle-SAD DER and the authors' 8 kHz files are unpublished, so a pass here is judgment-dependent in the same way as the two raw AMI entries and is reported as such. The `metrics.py` construction applied at 100 ms (which overwrites coincident segments and would put dev inside the tolerance) is not used: choosing it would select the scorer by its result.

## Community-1 AliMeeting input channel

Registered 2026-11-28 13:15 KST, while the two full runs were in progress and before any corpus score existed (one pilot meeting was known). The card names the row "AliMeeting (channel 1)"; the earlier runs fed the first microphone (index 0), following the reading "microphone 1" that is correct for AISHELL-4. The authors' own benchmark posteriors (Plaquet and Bredin's published inference files of `AliMeeting.SpeakerDiarization.Benchmark`, test, 20 meetings) are reproduced by the published checkpoint only from channel index 1 of the original eight-channel recordings (mean difference at most 1.1e-6 in 20 of 20 meetings; index 0 gives 0.003–0.045), and pyannote defines the protocol key as a zero-indexed channel (`evidence/inputs/community-benchmark-protocol-first-divergence.json`). The scored input is therefore the original eight-channel WAV of the OpenSLR archive (sha256 as in the manifest) with `channel: 1` in `database.yml`, the mechanism already used for AISHELL-4; reference, UEM, benchmark program and scorer are unchanged (`recipes/community_benchmark.py --alimeeting-channel 1`). The pair of full runs started at 13:05 is the scored pair whatever it gives; the channel-0 runs (21.147%) stay as a diagnostic.

## Nemotron official dependency stack

Registered 2026-11-28 13:25 KST, after one result was known (AMI SDM, 30.4 s, first official stack). The release pins its runtime in `pyproject.toml` and `uv.lock`: extra `cu13` = `torch==2.12.0+cu132` ("supported stack: Python 3.13, PyTorch 2.12, CUDA 13.2", README) and extra `cu12` = `torch==2.11.0+cu129`. Every earlier Nemotron run here used torch 2.8.0+cu128 on Python 3.12 in both installations. With the same official script, arguments, checkpoint and input files, the first official stack gives AMI SDM at 30.4 s DER 11.1104%, SCA 87.5, MAE 0.125 (card 11.14 / 87.5 / 0.125) where torch 2.8.0 gave 11.4260 / 81.25 / 0.1875. From now on the scored pair of every Nemotron condition is the run in `env/nemotron-official-cu13` (first installation) and the run in `env/nemotron-official-cu12` (second installation), both built from the pinned lock (`freeze.txt` inside each environment; the installed `nemo` package is byte-identical to the pinned source). Conditions are re-run in this order: the nine that failed and have a verified input (AMI SDM, NOTSOFAR1 SC, AliMeeting Near 30.4 s), then the eleven that passed under torch 2.8.0 (regression), then NOTSOFAR1 MHM, whose input definition stays unverified. Whatever each official-stack pair gives is the result of record; the torch 2.8.0 runs stay as diagnostics, and a condition not yet re-run keeps its torch 2.8.0 entry with a note saying so.

## Community-1 AVA-AVD benchmark excerpts

Registered 2026-11-28 14:22 KST, before any Community-1 run on these excerpts. The earlier input cut each 5-minute window from a full decode by sample index; it reproduces the authors' published benchmark posteriors (Plaquet and Bredin, `AVA-AVD.SpeakerDiarization.Benchmark`, test) in 15 of 54 files only. Cutting each window from the original AVA video by container timestamps, `ffmpeg -i <video> -ss <900|1200|1500> -t 300 -vn -ac 1 -ar 16000`, reproduces them in 54 of 54 files (mean absolute posterior difference 1.2e-6, chunk counts equal; `evidence/inputs/ava-avd-benchmark-excerpts.json`). The scored input is therefore those 54 WAVs (`.artifacts/data/ava-avd/benchmark-excerpts`), with the reference RTTMs and the [0, 300] s UEM unchanged and the official benchmark program and scorer as before (`recipes/community_benchmark.py ava --ava-excerpts`). The pair of runs started next is the scored pair whatever it gives; the sample-index runs (45.263%) stay as a diagnostic.

## Zero-cost official scope

Registered 2026-11-28 14:45 KST on the user's instruction that no paid dataset, licence, service or cloud GPU may be used. All 149 conditions and their criteria stay unchanged; `tools/free_scope.py` writes the fixed list `evidence/free-scope-20261128.csv`. A condition is in the zero-cost scope when every asset it needs is free: public and present, regenerated exactly by a public rule (AVA-AVD excerpts), or free after an approval the user must request (Ego4D). Out of scope are conditions that need a paid licence or service (30: LDC2001S97, LDC2022S06/S07/S14, LDC2025S07, the Switchboard/SRE sources, ELRA-E0044, the Gemini judge of the NSF-QA accuracy tasks), an asset the authors never released (9: SPATEX fixed-array checkpoint and 9–10-microphone sets, PhaseCoder 1.5M checkpoint), and the two models the user removed from the mandatory set (23: MOSS, ArrayDPS; their results and code are kept). The scope has 87 conditions: 81 eligible for Strict PASS and 6 SPATEX conditions on the released checkpoint whose authors' scenes are unpublished, which can only be reported as an independent reproduction unless scene identity is proven. Reproduction failures, environment differences and compute cost never move a condition out of the scope. Tolerances and the two-installation rule are unchanged.

## Nemotron literal card command and repeatability

Registered 2026-11-28 15:05 KST, before either control ran. Every Nemotron run so far adds three arguments that the card's command (README.md:192-205) does not pass: `max_batch_dur=3000` (script default 36000; added to bound GPU memory), `chunk_left_context=0` and `ignore_overlap=false` (both stated to equal the defaults). Two controls on the first official stack (cu13), AMI SDM at 30.4 s and 1.04 s: (1) the card's argument set with `max_batch_dur` and `ignore_overlap` removed (`chunk_left_context=0` must stay: with the prediction-tensor export the official script raises on its default None, `sortformer_utils.py:319`; first attempt 15:05), (2) an unchanged repeat of the stored command. They compare the official prediction tensors session by session (`tools/nemo_official_controls.py`). If the literal command is bitwise identical to the stored run, the stored runs stand. If it is not, the literal command becomes the scored command wherever it fits in GPU memory and every Nemotron condition is re-run with it in both stacks, whatever the scores. If the repeat is not bitwise identical, the stack is not run-to-run deterministic: the first run stays the scored run (no selection among repeats) and the result is reported with that caveat.

## DiariZen AISHELL-4 dither repetition

Registered 2026-11-28 15:10 KST, before any draw. The README's mono conversion `sox in.wav -c 1 out.wav` dithers with a clock seed, so each execution gives a different input; the release environment (torch 2.1.1, CPU) and ours (torch 2.8.0, CPU) give byte-identical output on the same input, and the speaker count of meeting L_R004S02C01 follows the input (6 from the first conversion, 5 from the second). Control: eight further executions of that command for this meeting, each diarized with the scored configuration of both checkpoints, one input diarized twice; corpus DER per draw with the other 19 meetings of the first scored run (`tools/diarizen_dither_repetition.py`). Every draw is reported; none is selected, and the status of both AISHELL-4 conditions stays as determined by the registered runs.

## DiariZen batch, device and allocator controls

Run 2026-11-28 15:39-16:00 KST; nothing here changes a scored run. The scored runs use `--diarizen-batch 4`, which sets the
segmentation and the embedding batch together (`config.toml` `batch_size`, read twice at `inference.py:55-56`), because the hub
value 32 ran out of GPU memory. That error (15:13) left 5.05 GiB reserved but unallocated, so the controls run the README call
(`DiariZenPipeline.from_pretrained`, hub configuration untouched) with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
This setting changes only how the caching allocator maps memory. With it, batch 32 runs alone on the 16 GB GPU (13.25 GB).
Criteria: byte identity where the platform is repeatable (CPU). On GPU the pipeline is not bitwise repeatable: identical input
and configuration gave two RTTMs that differ in one turn, 0.009% DER between them, speaker count unchanged
(`evidence/inputs/diarizen-gpu-run-to-run-variation.json`). So on GPU an output counts as unchanged when it equals one of the
outputs the same input already gave.
Results (`evidence/inputs/diarizen-official-call-check.json`):
- hub batch 32 on GPU against the stored batch-4 runs: L_R004S02C01 inputs A and B, AMI SDM EN2002b, IS1009b, ES2004a, all
  byte-identical (s80);
- hub batch 32 on CPU against the release environment's batch 4 on CPU: inputs A and B byte-identical;
- the README call at segmentation batch 4, 8 and 16 (embedding 32) on GPU gives, for input A, the release environment's CPU
  RTTM byte for byte, and for input B the stored RTTM;
- the release environment (torch 2.1.1) cannot run on this GPU; on CPU it equals ours byte for byte
  (`evidence/inputs/diarizen-official-environment-check.json`).
Two rows of the GPU batch-32 run and three AMI rows were printed by the tool, which then stopped before writing its file: on a
pair without a stored mono input, and on the uncached v2 hub snapshot. They were added afterwards from the job logs, each
checked against the RTTM the tool had kept. The tool now writes after every row. The v2 hub snapshot (revision 027b3e22,
byte-identical to `models/diarizen-v2`) was fetched for the v2 rows.

## Nemotron: first differing operation between the two pinned stacks

Run 2026-11-28 16:00-16:07 KST: `tools/nemo_first_divergence_ops.py nemo-official-cu13-sdm-30.4 EN2002b`. The card's command
runs unchanged on the first 30.4 s of EN2002b, which is one chunk with an empty speaker cache, in both stacks. A global module
forward hook records every module call (958 in each stack, same order and classes;
`evidence/inputs/nemotron-first-divergence-ops-nemo-official-cu13-sdm-30.4-EN2002b.json`).
- FACT: the mel front end and all calls up to the first Transformer block's feed-forward projection (calls 0-13) are bitwise
  identical. Call 14, the bf16 GELU of that feed-forward, gets bitwise-equal input and returns different values in 1.26 % of
  the elements, by at most 1.5e-5 (one bf16 step). This is the elementwise kernel of torch 2.12.0+cu132 against
  2.11.0+cu129.
- FACT: one further operation differs on equal input, a bf16 `Linear` on a 40-frame input (call 479, cuBLAS).
- Within this first chunk the difference grows through the 62 Transformer blocks: 30 in the residual stream and 0.75 in the
  output logits, with 80 % of the logits different. Across chunks, `nemotron-official-stack-stage-comparison.json` shows that
  the first decision differences fall mostly in chunks that read the compressed speaker cache, and that the outputs separate by
  more than 0.5 after 5-873 chunks, depending on latency.
- Within one stack, two installations are bitwise identical on every session. The differences are therefore a property of
  the two official stacks, not of our installations. The pre-registered rule (both stacks inside the tolerance) is unchanged.

## SPATEX and PhaseCoder: free official material exhausted

Checked 2026-11-28: arXiv LaTeX sources, PMLR, repository history, issues and releases, Hugging Face, Zenodo, the SPATEX
builder and LOCATA's VAD (`evidence/inputs/spatex-phasecoder-free-asset-final-20261128.json`). None of the 10 in-scope
conditions has a published evaluation protocol: the SPATEX saved scenes, and PhaseCoder's speech-frame rule and recording
lists, are missing. They stay out of Strict PASS. One channel was not readable automatically: the PhaseCoder OpenReview forum,
which shows a challenge page.
The SPATEX scene builder seeds itself and is repeatable for a fixed `--n_workers`. The README default (0) and 4 differ by one
LSB in 13 of 27 test WAVs, and the stored regenerated set reproduces only with `--n_workers 4`. Rebuilding our independent
scenes therefore needs `--n_workers 4`.

## SPATEX recovered-seed scenes against the authors' per-scene results

Golden reference: the first release's per-scene CSVs (`src/spatex@9f9f2b5:results/per_scene/pact_full/<subset>.csv`), whose
means are the paper's Table 1. `tools/spatex_golden_compare.py` compares every finished 500-scene run scene by scene
(`evidence/inputs/spatex-golden-comparison.json`). Facts established 2026-11-28:
- Precision path. The official evaluation runs the model under float16 autocast on CUDA only (`src/training/eval.py:145-147`,
  `use_amp` defaults to True); on CPU it runs in float32. The released configuration sets `eval_batch_size` 8. The authors'
  per-scene values match that default (CUDA, float16, batch 8): on 2-8 matched, the median |difference| is 0.0003 for dIPD
  and 0.0002 for STOI. The CPU run (float32) and a CUDA run with batch 2 differ from it on nearly every scene, by a mean of
  -0.0033 dIPD, +0.0019 STOI and +0.011 dB SI-SNRi. A CPU run is therefore a control of the numeric path, not a second
  installation of the official one.
- dITD on 2-8 matched (6.26 against 6.00). 486 of 500 scenes give exactly the authors' value. The rest of the difference comes
  from 14 scenes. In 13 of them, a microphone pair of the model output has its two highest GCC-PHAT peaks within 1 % (median
  0.15 %), against 8 of 60 agreeing scenes. The official argmax (`src/helpers/utils.py:443-478`, +-8 lags at 8 kHz) then moves
  by whole 125-us lags. Scene 000216: one flipped pair accounts for all of its +83.33 us
  (`tools/spatex_itd_margins.py`, `evidence/inputs/spatex-ditd-near-tie-analysis.json`).
- Published demo scenes. Every regenerated PCM16 sample that differs from the authors' file differs by one step, and each lies
  within 0.0092 LSB of the rounding boundary k + 0.5. The median over all samples is 0.25 LSB
  (`tools/spatex_lsb_rounding.py`, `evidence/inputs/spatex-demo-lsb-rounding.json`). The scenes are equal up to PCM16
  rounding, not byte-identical, so SPATEX stays an independent reproduction.
- The dITD cause, confirmed (`tools/spatex_ditd_flip_check.py`, `evidence/inputs/spatex-ditd-flip-check-3_var_match.json`).
  A replication of the official scorer reproduces our own per-scene dITD exactly on 500/500 scenes. For each of the 14
  differing scenes, moving one near-tied pair to its second GCC-PHAT peak gives the authors' exact value (two pairs in scene
  000383). The margins are 0.006-1.8 %.
- 4_var_unmatch cannot be compared scene by scene. (Corrected 2026-11-28 after the independent audit,
  audit/notready/FINDINGS.md S1. An earlier version of this line gave the wrong reason, 427 of 500 microphone-count
  differences; that figure belongs to the earlier seed rule.) With the recovered seed rule the per-scene microphone counts match
  500/500 (`evidence/inputs/spatex-unmatched-geometry-roster-500.json`), but the random microphone coordinates do not. On the
  published unmatched demo, the recovered seed's coordinates are off by up to 0.140 m and 383,177 of 384,000 mixture samples
  differ; the demo matches only after the authors' coordinates are substituted (`evidence/inputs/spatex-published-unmatched-geometry.json`).
  Scenes built by the released generator are therefore not the authors' scenes. No 500-scene set is built, and the subset stays
  blocked.
- Limits of the comparison above. It aligns scenes by sample_id; IDs, order, microphone count, sample_key and scene_id are equal
  on 500/500 scenes (re-checked by the independent audit). On 2-8 matched, the per-scene SI-SNRi agrees to a median 0.014 dB,
  but the largest difference is 1.47 dB and 20 of 500 scenes differ by more than 0.1 dB, so "reproduces the per-scene results"
  overstates it. The 4ch-fixed figures above came from an eval-batch-2 run until the default batch-8 run completes. The GPU
  environment runs torch 2.8.0, not the release's pins (torch 2.4.1, numpy 1.23.5, scipy 1.10.1). In scene 000263 the dITD
  near-tie is in the target, not in the model output.

## Nemotron max_batch_dur (memory-forced) equivalence

The card's command (default `max_batch_dur` 36000) batches all 16 AMI meetings at once and needs 15.2 GiB. The desktop keeps
about 0.75 GiB of the 16 GB GPU, so that command cannot run here (out of memory twice, 16:42 and 16:50). Controlled test, cu13,
AMI SDM 30.4 s, meetings IS1009a, ES2004a, TS3003a and EN2002b in one batch: the card value and our 3000 give bitwise-identical
predictions for all four meetings (`evidence/inputs/nemotron-batching-equivalence-subset4.json`). The same meetings inside the
full 16-meeting batch give slightly different predictions, because each meeting is padded to the longest one in its batch. The
scored runs therefore keep the card's batch composition (`batch_size=32`, so all AMI or AliMeeting meetings form one batch).

## Single command: reuse verification and fresh-sample verification

`python3 tools/reproduce.py --baselines` re-runs every BASELINE READY model in its card's setting. Each runner verifies the
hashes of the stored inputs and outputs, finishes interrupted work and re-scores; on a checkout without outputs it runs the full
inference. Its first real executions found three defects that the dry run did not show, all fixed on 2026-11-28:
- the LS-EEND runner refuses an existing output folder, so finished splits are now skipped;
- the Dixtral runner compared interpreter paths as strings across the relocation symlink, and now compares resolved paths;
- the DiariZen s80 AMI SDM folder predates `command.json`, so the driver now verifies such a folder, refuses to extend it and
  writes nothing into it. One verification-written `command.json` was relabelled
  `verification-command-20261128T170345.json`.
The single command's DiariZen AISHELL-4 steps now equal the stored commands argument for argument, including the
hard-link-only `--share-identical-mono` of the v2 `sox -R` runs and the registered s80 `sox -R` run they depend on.
`python3 tools/reproduce.py --baselines --fresh-sample` (`tools/fresh_sample_check.py`) starts each READY inference path from
nothing on a representative sample in a new folder and compares the result with the stored scored outputs:
- pyannote: AMI SDM EN2002a;
- LS-EEND: the runner's pilot recording;
- DiariZen: AMI SDM EN2002b, both checkpoints;
- DiCoW: LibriSpeechMix-2 recordings 256-511, through the production launcher;
- Dixtral: LibriSpeechMix-2 group-00032 (recordings 32-63), through the official README command.
On GPU the comparison allows only the run-to-run variation measured for that model. A result outside it fails the check.
Reuse verification passed on 2026-11-28 at 18:12 KST: all 59 commands exited 0, and the 43 frozen metric rows were unchanged.
Two further fixes were needed before that:
- A reuse step now takes the GPU lease only for a folder that still needs inference, so it no longer waits up to 15 minutes
  per DiCoW group.
- The 20 lossless mono inputs of the registered `sox -R` AISHELL-4 runs were missing. They were regenerated with the driver's
  conversion and accepted only where both recorded hashes matched, which held for 20/20
  (`tools/restore_repeatable_mono.py`).
The full-batch equivalence cannot be run on this machine at any desktop setting. The official feature extraction with the
card's `max_batch_dur` builds a 6.80 GiB complex STFT for its first sub-batch (about 12 AMI meetings). It then allocates a
second 6.80 GiB for the magnitude while the first is alive (`features.py:658-664`), on top of 7.88 GiB already allocated. The
GPU exposes 15.44 GiB and the desktop holds about 0.75 GiB. Nemotron is therefore not a baseline: equivalence with the official
full batch is undemonstrable here, and 8 of its 12 far-field conditions fail in the pinned stacks.

## Nemotron: the card's command on a 16 GB GPU (scheduled 2026-11-28)

The card's command fails here only in feature extraction. One batched `torch.stft` of the first sub-batch at the card's
`max_batch_dur` holds the padded input, the windowed frames (frames x 512 float32) and the complex output at once. That is 7.4
times the sub-batch audio, measured on CPU: a 2.76 GiB peak rise for a 0.37 GiB input.
With the presorted manifest, the largest card sub-batch is 2.13 GiB of audio for AMI SDM and headset mix and 2.12 GiB for
AliMeeting. Its STFT alone needs 15.7-15.8 GiB of the GPU's 15.44 GiB (`tools/nemo_card_stft_memory.py`,
`evidence/inputs/nemotron-card-stft-memory.json`).
NOTSOFAR-1 batches (at most 32 x 479 s) are never split by the card's value; their STFT needs 6.8 GiB, so the card's command
runs there as it is.
Freeing other tensors cannot make room, because the STFT alone is larger than the GPU. A host-memory feature path was written
and abandoned for that reason. Its CPU check first compared the official featurizer with itself:
`FilterbankFeatures.__init__` binds `self.forward = torch.no_grad()(self.forward)` to the instance (`features.py:429`), so
patching the class has no effect. That check was never cited.
Route instead: CUDA unified memory. `tools/nemo_managed_alloc.c` is a PyTorch pluggable allocator. It gives blocks of 256 MiB or
more from `cudaMallocManaged`, which the driver pages to host memory when the GPU is full, and smaller blocks from the device's
stream-ordered pool. It counts its own malloc and free calls, so its use is proven, not assumed. The official code runs
unchanged; only where the bytes live changes. Same manifest, batch composition, order, padding, dtype and inference settings.
Scheduled after the five baselines' final verification, under both GPU leases, every run guarded and measured by
`tools/nemo_managed.run_monitored`:
- guards: host MemAvailable >= 6 GiB, swap growth <= 1 GiB, a time limit;
- measured: host RAM, swap, /proc/vmstat swap-ins/outs and page migrations, job RSS, GPU memory, and PCIe traffic, which
  bounds unified-memory migration.
1. `tools/nemo_compare_runs.py selftest` in both stacks. A run compared with itself must be identical. Six planted changes must
   each be caught with the right recording or file named: one float32 step, a dropped recording, a swapped order, a dtype cast,
   a cut frame and a removed RTTM line. Done on CPU 2026-11-28: all caught. The stored same-stack repeat compared identical
   (16/16 tensors, 16 RTTMs), and the other stack compared different (0/16).
2. `tools/nemo_managed.py smoke <stack>`, default allocator against unified memory.
   - Bitwise equal: STFT (with unified-memory blocks), mel GEMM, bf16 GEMM + GELU.
   - Activation: the shim's call counter > 0 with unified memory, and PyTorch's own allocation count > 0 without it.
   - Oversubscription: an 18 GiB working set, more than the GPU, is summed exactly.
3. Controls per stack: the stored command (3000) with the default allocator (`control-default`) and with unified memory
   (`control-managed`). Each must reproduce the scored run exactly (`nemo_compare_runs.py compare`: recording IDs and order,
   settings, manifest, per-recording shape, dtype, range and SHA-256, RTTM hashes). `control-managed` must also reproduce
   `control-default` exactly.
4. `tools/nemo_full_batch_features.py`, per official test batch and recording, in a default-allocator pass and a
   unified-memory pass. Recorded: SHA-256 of the full feature row and of its valid frames, the length, shape and dtype, at 3000
   and at the card's value. `allocator_equivalent` requires identical records across the passes. `card_equals_3000` is
   reported.
5. Representatives first:
   - `cu13:nsf-sc:30.4` for the card's command with the default allocator (NOTSOFAR-1 fits);
   - `cu13:sdm:30.4` for the card's command with unified memory.
   Then the NOTSOFAR-1 card command with unified memory against the default allocator, which must be identical, in both stacks.
6. The remaining card runs, far-field before headset. Each needs its stack's controls, the SDM feature equivalence (for
   unified memory) and its kind's representative to have passed.
A setting becomes Strict PASS on this route only if steps 1-6 hold and both stacks are inside the tolerance. A failed step
stops the runs that depend on it, and its cause is recorded rather than retried in the same way.

## Registered 2026-11-28 23:36 KST (hash in .artifacts/logs/protocol-registrations.log), before the runs they govern (user's directive "Official Implementation First")

DiCoW v3.3:
- The baseline path is the UNMODIFIED official tree (commit 4f100c0, `src/ts-asr-pristine-4f100c039dd1`, and its separately
  copied twin `-b`) in the pinned torch 2.7.0 installations `env/dicow-official-torch270` (A) and `-b` (B). The modified trees
  (`ts-asr`, `ts-asr-compact-ctc`, `ts-asr-cuda-ctc`) under torch 2.8.0 are history: their results are kept and labelled, and
  can no longer make a condition PASS. No GPU time is spent proving them equal to the official tree. Their decode workers were
  stopped at 23:27 (finished groups kept).
- One official `src/main.py` process per whole condition on the condition's full cut list (the configured decode uses
  `per_device_eval_batch_size` 2 over per-speaker instances in sequential order, so group-wise decoding could change batch
  composition at group boundaries). The score is main.py's own MeetEval output; every session must be present exactly once.
  Identity with the modified-tree outputs is reported as a diagnostic only.
- Strict PASS: A and B each decoded the whole condition in their own process and both are inside the 0.10 tcpWER tolerance.
- DiariZen-segment conditions: segments from the official driver `utils/diarizen_diar.py` (DiariZenPipeline.from_pretrained,
  release config), then `utils/prepare_diar_cutset_from_rttm_dir.py`. The driver logs and skips a failing cut, so a run counts
  only if every cut of the condition has an RTTM produced in that run; the speaker labels are used as the driver writes them.

Nemotron cu13 allocator smoke test, stopped 23:30 by the swap-growth guard (+1.43 GiB over 1.0 GiB) during its
oversubscription run, while host swap was already 7.5 of 8 GiB used and MemAvailable stayed above 40 GiB. No comparison had
been made (the record holds no bitwise result), so this is a resource stop, not a failed test. It is repeated once, unchanged,
after the main queue's Nemotron steps (`recipes/remediation_gpu_followup.sh`). If the guard stops it again, the cu13
unified-memory route stays failed with host swap pressure recorded as the cause; the guard is not widened.

Dixtral launcher control, stopped 23:30 after rank 0 of LibriSpeechMix-1 decoded: the interpreter check compared two spellings
of the same venv (moved from /dev/shm to disk by `tools/relocate_shm.py` with a verified copy, symlink left). The check now
compares resolved paths (`tools/dixtral_asr_runs.py`); the control is repeated in full, the rank-0 decode included. (Disclosure: that repeat started at 23:33, three minutes before this entry was written; the change only fixes how the interpreter path is spelled and cannot alter a decode or a score.) The control
alone is not taken as proof of equivalence with an 8-process run: the per-rank sampler, batch composition, padding and output
aggregation are measured with a real `torchrun --nproc-per-node=8` of the official data path on CPU
(`evidence/inputs/dixtral-torchrun-datapath-<split>.json`), and both must agree.

## Registered 2026-11-29 00:08 KST: DiCoW launcher (existing rule: a hardware-forced deviation must be equivalent on the whole condition)

The DiCoW release also decodes with `torchrun --nproc-per-node=8` (`scripts/submit_slurm.sh:34` of commit 4f100c0) at
per-device batch 2. Its pinned transformers 4.55.0 and accelerate 1.8.1 are the versions measured for Dixtral with a real 8-process
run (`evidence/inputs/dixtral-torchrun-datapath-*.json`): sequential pairs of speaker inputs dealt round-robin, an incomplete last
batch completed with input 0, and the first occurrence kept (`src/utils/evaluation.py:257-260`).
- LibriSpeechMix 1 and 2 (2,620 and 5,240 speaker inputs, even): one process forms exactly the 8-process batches; no extra step.
- AMI SDM and IHM-mix (63 speaker inputs, odd): under 8 GPUs, the last input is decoded together with input 0. The one-process
  official run is used as it is, plus one official decode that forms that batch from unmodified cuts: the cut list [the
  meeting with 3 speakers, the last meeting, the first meeting] pairs its items (0,1), (2,3), (4,5), (6,7), and (6,7) is
  [last input, input 0]. (Corrected 2026-11-29 shortly after 00:10, before any run: the first wording, "the last meeting followed by the first", does
  not form that pair, because the last meeting starts at an odd index, 59.) If the last input's hypothesis differs, the
  condition's score is recomputed with main.py's scorer using the 8-process hypothesis for that input, and both values are
  reported.

## Registered 2026-11-29 01:42 KST: DiCoW DiariZen-segment conditions with the official segment driver

Before any full run (a one-cut CPU smoke test only, in a scratch folder). For AMI SDM, AMI IHM-mix, LibriSpeechMix 1 and 2:
`tools/dicow_official_diar.py RUN --installation a|b` runs the release's `utils/diarizen_diar.py`, model
`BUT-FIT/diarizen-wavlm-large-s80-md`, with the hub config (batch 32), as `scripts/diarize.sh` does. Then it runs
`utils/prepare_diar_cutset_from_rttm_dir.py`, and `tools/dicow_official_full.py` decodes that cut set in one official main.py
process (`--diar-manifest`). Environment:
- each installation's own DiariZen environment (a: diarizen-gpu, b: diarizen-independent);
- `lhotse` 1.28.0 plus its missing dependencies at the DiCoW lock's versions, in a separate `--target` overlay
  (`env/dicow-diarizen-driver-overlay-<a|b>`), as README §6 asks ("pip install lhotse" in the DiariZen environment), so the locked
  DiariZen environments stay unchanged;
- one compatibility shim, hardware-forced: torch 2.8 (the release's 2.1.1 has no RTX 5080 kernels) loads checkpoints with
  `weights_only=True` and rejects the TorchVersion/pyannote task types stored in them. The overlay's `sitecustomize.py`
  allowlists those four types, which only permits their deserialization; `recipes/ami.py:89-91` does the same for every scored
  DiariZen run.
A run counts only if every cut of the condition has an RTTM written by that run, the driver logs no failed cut, and the driver's
speaker labels are used as written.

Outcome, 2026-11-29 01:59 (Nemotron cu13 allocator smoke test, the one repeat registered at 23:36): stopped again by the swap-growth
guard (+1.59 GiB over 1.0 GiB) before any comparison, host swap near full. As registered, the cu13 unified-memory route stays
failed with host swap pressure as the cause, and the guard is not widened. The card-command runs that need unified memory (AMI
SDM, AMI headset mix, AliMeeting far and near) are therefore BLOCKED (resource) in both stacks, because the cu12 runs are gated on
the cu13 representative. Resource needed: swap headroom on the host (root: swapoff/swapon or a lower swappiness) or a GPU with
more than 15.8 GiB usable.

Cause of the Nemotron guard stops, measured 2026-11-29 02:45 (no change to the guard or the batches):
- About 6.1 of 8 GiB swap was already used by idle desktop applications swapped out over the previous 1.5 days (largest: the disk
  usage analyser 0.98 GiB, Zoom 0.49 GiB, gnome-shell, Notion, VS Code; /proc/*/status VmSwap).
- RAM: 50 GiB available, but about 1 GiB free and 49 GiB page cache; vm.swappiness 60.
- The smoke test's oversubscription needs several GiB of host pages at once. Global reclaim then swaps out more idle anonymous
  pages besides dropping cache, so swap grows by 1.4-1.6 GiB while MemAvailable stays above 40 GiB.
- The repository's own large files hold almost none of the page cache (mincore), so releasing our cache (posix_fadvise) cannot
  help. Pre-filling memory to force reclaim before the run would only move the swap growth outside the guard's window, and is
  not done.
- User-level options are exhausted. Fix, needs root: lower swappiness for the duration of the chain
  (`sudo sysctl -w vm.swappiness=10`, then `sudo sysctl -w vm.swappiness=60`; no data risk; reverts on reboot anyway). Afterwards
  `systemctl --user start strict-remediation-followup` re-runs the gated chain unchanged.

Implementation of the 00:08 DiCoW launcher check: `tools/dicow_launcher_batch.py` (queued by `recipes/remediation_gpu_followup4.sh` after the oracle decodes).

## Registered 2026-11-29 12:10 KST: Nemotron allocator smoke test, one attempt after the reboot (guard and batches unchanged)

Facts from the failed record (`evidence/inputs/nemotron-managed-allocator-smoke-cu13.json`, oversubscribed phase):
- the 18 GiB stress working set moved 11.9 / 17.8 GiB over PCIe in 8.1 s;
- MemAvailable fell from 47 to 34 GiB;
- reclaim swapped out 1.56 GiB of idle pages (pswpout 408,129; swap-in only 17 MB), which trips the 1 GiB swap-growth guard.
MemAvailable never came near its 6 GiB guard, so this is burst reclaim of cold pages, not memory shortage.

After the 11:45 reboot (`free`, `vmstat`, /proc/vmstat at 12:00):
- swap 1.9 GiB used with zero swap-in;
- MemAvailable 44.8 GiB, page cache 54 GiB, of which 23.8 GiB are clean pages of this project's own data files (mincore).
New basis for one attempt: release those clean pages with posix_fadvise(DONTNEED) immediately before the smoke test (user level;
no setting changed, nothing swapped), so the burst can be served from free memory. If the swap-growth guard stops it again, the
route stays BLOCKED, and the remaining remedy needs root: `sudo sysctl -w vm.swappiness=10` and/or
`sync; echo 1 | sudo tee /proc/sys/vm/drop_caches` before the chain, then `sudo sysctl -w vm.swappiness=60`.

## Registered 2026-11-29 12:22 KST, before the runs: page-cache release in the Nemotron chain, DiariZen new-inference path, GPU order
- Implementation of the 12:10 attempt: `tools/release_own_page_cache.py` calls posix_fadvise(POSIX_FADV_DONTNEED) on every
  regular file under `.artifacts` (its symlinked data folders included); it skips tmpfs files and files changed in the last
  10 minutes, and records /proc/meminfo before and after. It runs inside both GPU leases right before
  `tools/nemo_managed.py smoke cu13` (`recipes/priority_chain_20261129.sh`). One attempt; if a guard stops it, Nemotron's
  unified-memory conditions stay BLOCKED (resource) and the chain goes on.
- If the smoke test passes, the release is repeated before each step of the unchanged unified-memory chain of
  `recipes/remediation_gpu_followup.sh` (control-managed, feature equivalence, representatives, card runs). It changes no
  input, setting, batch or guard; only where the kernel finds free pages. Order: the approved scope (AMI SDM, AliMeeting Far,
  cu13 then cu12) first, then AMI headset mix and AliMeeting Near.
- DiariZen new-inference check: the scored measurement is now the release batch 32, so `tools/fresh_sample_check.py diarizen`
  runs that path (recipes/ami.py without `--diarizen-batch`, both leases, `expandable_segments`, OMP_NUM_THREADS=1, as
  `recipes/remediation_diarizen_batch32.sh`) on AMI SDM EN2002b for both checkpoints and requires byte-identical RTTMs with
  `outputs/diarizen{,-v2}-b32-sdm/EN2002b.rttm`. The batch-4 comparison is history. Because the tool changed, the Community-1
  and Dixtral checks are re-run with it (their earlier records become stale by design).
- GPU order (user, "PRIORITY OVERRIDE", shortest completion first): DiariZen v2 VoxConverse B, smoke test, new-inference check,
  Nemotron chain (only if the smoke test passed), then DiCoW.

## Registered 2026-11-29 12:46 KST, before the runs: DiCoW queue order and restart safety (no criterion changed)
- `recipes/dicow_official_queue_20261129.sh` replaces the DiCoW part of `remediation_gpu_queue_rest.sh` and the waiting
  follow-up queues 3 and 4. Same tools and commands, A and B each decode the whole condition, each segment-condition decode reads
  its own installation's driver cut set. Order, shortest completion first (estimates in `evidence/dicow-gpu-hours-20261129.md`):
  LSMix-1 DiariZen segments, LSMix-2 oracle, AMI SDM oracle (+ launcher), LSMix-2 DiariZen, AMI IHM-mix oracle (+ launcher),
  AMI SDM DiariZen, AMI IHM-mix DiariZen. Tables are rebuilt after each condition.
- A driver or launcher step is not repeated when its passed record, written by the current version of its tool, exists (and,
  for a driver, its cut set still has the recorded SHA-256). A repeated DiariZen driver on the GPU is not bitwise repeatable and
  would invalidate decodes that already read the earlier cut set.
- Open point for the DiCoW approval, not resolved here: the DiariZen-segment conditions of AMI SDM, LSMix-1 and LSMix-2 have an
  odd speaker-item count, so the 8-process last-batch difference of the 00:08 registration applies to them as well;
  `tools/dicow_launcher_batch.py` covers oracle conditions only. To be registered and run before DiCoW can be approved.

Outcome, 2026-11-29 13:01 (Nemotron cu13 allocator smoke test, the one attempt registered at 12:10/12:22): FAILED, stopped by the
swap-growth guard again; the unified-memory route stays BLOCKED (resource), the guard is unchanged and the test is not repeated.
- Facts: `tools/release_own_page_cache.py` (evidence/inputs/nemotron-page-cache-release-20261129-1300-smoke.json) raised MemFree
  from 1.08 to 33.54 GiB (page cache 49.6 -> 17.0 GiB) 9 s before the test. The oversubscribed phase then swapped out
  501,747 pages (~1.9 GiB; swap-in 19,156 pages) in 4.1 s, swap growth 1.73 GiB > 1.0 GiB, while MemAvailable stayed >= 38.55 GiB
  (evidence/inputs/nemotron-managed-allocator-smoke-cu13-20261129-1300.json). The default and managed phases passed their runs.
- So the 12:10 basis (burst reclaim of page cache) is refuted: the swap-out happens with 33 GiB free. No cgroup memory limit
  applies (memory.high/max = max on the whole path), one NUMA node, zone_reclaim_mode 0.
- Hypothesis, not verified: the reclaim is triggered by the UVM driver's own host allocations during GPU eviction (allocation
  flags / direct reclaim), independent of global free memory. Remaining remedies need root (user decision).

## Registered 2026-11-29 17:18 KST, before the runs: DiCoW launcher check for the DiariZen-segment conditions (closes the 12:46 open point; no criterion changed)
The 00:08 rule applies unchanged to the DiariZen-segment conditions. With `data.use_diar` the release's dataset is built from the
diarization cut set (`src/data/local_datasets.py:640-648`; references matched by recording id), so its speaker items are the
estimated speakers of the cut set the installation's own official segment driver made (sorted per cut, `:118`), the cut set the
whole-condition decode read. Measured on CPU: LibriSpeechMix-1, installations a and b, 2,629 items (odd; last cut 1 speaker).
- `tools/dicow_launcher_batch.py` (same tool, same construction): for a `-diar` run it takes the items from the passed driver
  record's cut set (SHA-256 checked, and equal to the one the official whole-condition record names), writes the mini diarization
  cut list [P, last, first] (P only when the last cut's count is even) and the reference cuts with the same ids, decodes it with
  one official `src/main.py` process with `+decode=dicow_v3_beam_joint_diar`, and compares the last item's hypothesis with the
  whole-condition decode of that installation; if it differs, the session is re-scored with the release's `calc_wer` (collar 5)
  and both values are reported. Even item count: nothing to decode.
- Order: LibriSpeechMix-1 DiariZen a and b now (both decodes passed); every other DiariZen-segment condition after its own
  installation's decode passed. Each mini decode holds both GPU leases (a few minutes, serial with the queue).
- The DiCoW approval reports the single-process value (the measurement) and, where the last item differs, the 8-process value.

## Registered 2026-11-29 18:03 KST, before the runs: one GPU boundary; Nemotron smoke test, second and last attempt (user message "Execution Continuation & System Maintenance Approval")
- Boundary (`recipes/gpu_boundary_20261129.sh`): the DiCoW queue shell is paused with SIGSTOP while AMI SDM oracle a runs; that
  decode runs to its end, only the next step waits; SIGCONT resumes the queue (also on any exit of the script). At the boundary,
  in this order: the LSMix-1 DiariZen launcher checks a and b (17:18 registration); the deletion of the five user-approved tmpfs
  leftovers (exact paths; checks recorded in `evidence/inputs/tmpfs-leftover-cleanup-20261129.json`); Nemotron, only if the user
  has set `vm.swappiness=1`. If not, DiCoW resumes at once and Nemotron runs at the first DiCoW step boundary after the change.
- New basis for the attempt: the user's root action `vm.swappiness` 60 -> 1 (the user runs it; no compact_memory, swapoff or
  drop_caches), and the 13:01 record, which shows compaction-driven page migration (`pgmigrate_success` 371,625, no NUMA
  migration) only in the oversubscribed phase, i.e. reclaim tied to large host allocations, which swappiness weights.
  The host state is recorded before the user's change, before and after the smoke test and after Nemotron
  (`evidence/inputs/host-memory-state-*.json`; 18:02 before: swappiness 60, MemAvailable 45.15 GiB, swap used 6.97 GiB).
- Same commands as the 12:10/12:22 registration (own clean page cache released, then `tools/nemo_managed.py smoke cu13`, both
  leases); guards unchanged (MemAvailable >= 6 GiB, swap growth <= 1 GiB, time limit). One attempt.
- Passed: the registered chain up to the approved scope (control-managed, feature equivalence, representatives = the card's
  command, cu13 and cu12 x AMI SDM and AliMeeting Far x 4 latencies, tables). The other unified-memory card runs (IHM, AliMeeting
  Near; outside the approved scope) wait until DiCoW is done. Failed: BLOCKED (resource), no further attempt, DiCoW resumes.
- Afterwards the user restores `vm.swappiness` to 60; the restored value is recorded.

Note 2026-11-29 18:12 (code reading of the untouched tree 4f100c0, no run, no criterion changed): the rest of the 00:08 argument
holds unchanged for the DiariZen-segment conditions. `configs/decode/dicow_v3_beam_joint_diar.yaml` inherits
`dicow_v3_beam_joint` (per-device eval batch 2, 5 beams, CTC weight 0.2, length penalty 0.1) and only adds `data.use_diar` and the
diarization cut lists, which the commands override. Trainer, sampler, collator (padding within a batch) and
`compute_longform_metrics` (`src/utils/evaluation.py:239-288`: an item already seen as (cut, speaker) is dropped, so the first
occurrence is kept; outputs are grouped by recording; tcpWER per session, summed) are the same code in both modes. Hence every
batch except the last is the same pair of items in one process and under 8 GPUs, with the same padding; only the last batch
differs, and the launcher check decodes exactly that batch; the aggregation does not depend on the gather order (each speaker's
segments keep their order, and per-session sums are order-free). Item counts come from each installation's own driver cut set.

Outcome, 2026-11-29 18:19 (first GPU boundary of the 18:03 registration):
- LibriSpeechMix-1 DiariZen-segment launcher check (17:18 registration): 2,629 items in both installations; the 8-process last
  batch [908-31957-0025 speaker 1, 121-127105-0007 speaker 0] decoded with one official process (`+decode=dicow_v3_beam_joint_diar`)
  gives the same hypothesis as the whole-condition decode, a (18:16:08) and b (18:16:16): `identical_to_single_process` true, so
  the single-process value 1.7735 is also the 8-process value (evidence/inputs/dicow-launcher-batch[-b]-dicow-lsmix-1-diar-direct-ctc-native.json).
- tmpfs cleanup: stopped before deleting anything (a parse error in the df record of the RAM/tmpfs state); all five paths intact.
- vm.swappiness was 60, so Nemotron did not run; DiCoW resumed 18:16:28 (AMI SDM oracle b).
- Version 2 of `recipes/gpu_boundary_20261129.sh` (started 18:18:59) pauses the queue at the next step boundary, runs the fixed
  cleanup (`recipes/tmpfs_cleanup_20261129.py`, both leases, same five exact paths and checks), then Nemotron only if
  `vm.swappiness` is 1 and the cleanup deleted the leftovers: swap is full (7.996 of 8 GiB at 18:17), which would make the
  swap-growth guard meaningless, so the smoke test does not run before the cleanup. Commands and guards unchanged.

## Registered 2026-11-29 18:52 KST, before the runs (user message about 18:50): swap headroom for the Nemotron smoke test; one boundary instance
- At 18:51 SwapFree was 9 MB (swap full) with MemAvailable 46.4 GiB and vm.swappiness 60. Of the five tmpfs leftovers, 4.67 GiB
  of the 4.71 GiB rsl2019 partial copy is in swap (mincore, read-only), so the cleanup is expected to free about 4.7 GiB of swap.
- The smoke test runs only if SwapFree >= 3 GiB (three times the unchanged 1 GiB swap-growth guard) right before it, measured
  after the cleanup. Otherwise it does not run at that boundary, DiCoW resumes, and this is reported. Guards and commands unchanged;
  still one attempt only.
- `recipes/gpu_boundary_20261129.sh` version 3 holds a non-blocking singleton lock (`.artifacts/gpu-boundary.lock`) for its whole
  run; a second start exits at once without touching the queue. Version 2 (pid 238337) is replaced by version 3.

## Registered 2026-11-29 19:32 KST, before the runs (user message about 19:30: stability first, `vm.panic_on_oom=1`): memory gate for the Nemotron smoke test
- Right before the one smoke attempt (after the tmpfs cleanup, at a DiCoW step boundary, inside both leases),
  `recipes/nemotron_memory_gate_20261129.py` (read-only) must pass every check; SwapFree >= 3 GiB is necessary, not sufficient:
  vm.swappiness 1 (the user's change; overcommit_memory and panic_on_oom recorded, never changed); SwapFree >= 3 GiB;
  MemAvailable >= 30 GiB (worst-case host demand of the test about 21.5 GiB: at most 19 x 1 GiB managed blocks
  (`int(1.15 x 15.9 GiB) + 1`) plus about 2.5 GiB RSS, plus the 6 GiB guard); Committed_AS <= CommitLimit; memory PSI some
  avg10 <= 1.00 and full avg10 <= 0.10; since boot no OOM kill, page allocation failure, NVRM Xid, panic/BUG/Oops or hung task,
  and no NVRM line other than the two known 16:54:54 warnings; no GPU compute process.
- Any failed check: the test is not run, Nemotron stays BLOCKED (resource), DiCoW resumes; no later attempt today.
- During the test the existing guard is unchanged (`tools/nemo_managed.py run_monitored`): /proc/meminfo every 1 s; MemAvailable
  < 6 GiB, swap growth > 1 GiB or the time limit -> SIGTERM to the test's own process group, SIGKILL after 30 s. At the 13:01 rate
  (1.9 GiB swapped out in 4.1 s) one sampling interval adds about 0.5 GiB beyond the 1 GiB guard, inside the >= 3 GiB SwapFree;
  spikes shorter than 1 s are not resolved, but the test's total host demand is bounded as above.
- `recipes/gpu_boundary_20261129.sh` version 4 (pid 283676, singleton lock) replaces version 3 (19:32).
- Measured 19:31 (gate dry run, discarded): MemAvailable 46.5 GiB, SwapFree 0.02 GiB, Committed_AS 41.9 > CommitLimit 38.2 GiB,
  PSI 0, kernel clean (after narrowing the Xid pattern to NVIDIA's "NVRM: Xid": a network-driver boot line contains "XID").

Outcome and tool fix, 2026-11-29 19:57 (no criterion changed): AMI SDM oracle, installation a, launcher check (00:08 registration)
- First case with a differing last item: items 63, mini cut list [EN2002c, TS3003d, EN2002a], batch [TS3003d:MTD012ME,
  EN2002a:FEO070]; the 8-process hypothesis of MTD012ME differs from the single-process one.
- `tools/dicow_launcher_batch.py` had two defects on this path, never exercised before (every earlier check was even or
  identical): the re-score printed the release's calc_wer table with `json.dumps`, which fails on a path column, so the re-score
  exited 1; and the tool then still computed an "8-process" value with that session counted as 0/0 (14.43126, invalid, not used).
- Fix (same construction, same scorer): print with `default=str`; report the 8-process value only when the re-score succeeded;
  a mini decode that already ran with exit 0 for exactly the same mini cut list is reused instead of decoded again (no GPU); the
  superseded record is kept in the attempt folder. Re-run for installation a at 19:57 (CPU, reused decode attempt-001):
  session TS3003d 759/5267 single-process, 763/5267 with the 8-process hypothesis; condition tcpWER 14.43004 single-process
  (the measurement), 14.43449 8-process; paper 14.5, both inside the tolerance.
- Installation b's check, started 19:55:29 with the previous tool version, is re-scored the same way after its mini decode.
  The LSMix-1/LSMix-2 records were written by the previous version; the fix does not touch their (even or identical) path.

Outcome, 2026-11-29 20:18: AMI SDM oracle launcher check, installation b, and a defect in the shared table code
- b (mini decode 19:55:29-20:14:49 with the previous tool version, re-scored 20:16 on CPU with the fixed tool, decode reused):
  the same batch and the same 8-process hypothesis as a (byte-identical files); TS3003d 763/5267; condition 14.43004
  single-process (the measurement, A = B), 14.43449 8-process; paper 14.5: both values inside the tolerance in both installations.
- The queue's table step after this condition failed (20:14:49-20:15:38): `tools/results.py` stops in
  `tools/publish_protocol_audit.py:323`. For a DiCoW AMI condition at PASS that file requires the paired A/B record
  (`evidence/inputs/dicow-ami-sdm-oracle-native-paired.json`) to name the master row's runs, which are now [the scored A folder,
  the official-tree B record]; `tools/results.py:1111-1117` requires the same file to name the modified-tree A/B runs. No data can
  satisfy both, so any official-tree PASS of an AMI condition stops the table build. It never occurred before because no AMI
  condition had passed on the official tree. Both files are verdict code bound in `audit/REAUDIT.json` for the three READY models,
  so neither is changed here (user decision). The three table files the failed run had partly rewritten (evidence/results.csv,
  evidence/master-evaluation.csv, evidence/model-status.csv; only the DiCoW AMI SDM row and timestamps differed) were restored to
  the last consistent committed version; copies of the partial files are kept outside the repository.

Note 2026-11-29 20:35 (user message "DiCoW Completion & Verdict-Code Conflict Resolution"): the fix of the 20:18 table defect is
prepared and tested on CPU in a separate sandbox and NOT applied; the real verdict code is unchanged until the eight DiCoW
conditions are done (`evidence/verdict-code-fix-20261129/README.md`: patch, 23/23 negative tests, all-or-nothing table write with
an injected failure, READY scope rows unchanged, acceptance dry run). Until then a DiCoW PASS that the combined tables cannot show
is kept condition by condition in `evidence/dicow-official-condition-status.md`, generated from the records
(`tools/dicow_condition_status.py`, read-only). No criterion changed.

## Registered 2026-11-29 21:22 KST, before the switch (user message about 21:15): table step DEFERRED; remaining DiCoW steps in a second queue instance
- The combined table step (`tools/results.py` + `tools/status_levels.py`) is DEFERRED until the prepared verdict-code fix is
  applied after the last DiCoW condition: it stops at the known conflict (20:18) and is not run after each condition any more.
  Each condition is still scored by the official main.py inside its decode; its A/B records, driver records and launcher checks are
  written and kept as before; `evidence/dicow-official-condition-status.md` is regenerated from them. The consistent committed
  tables and the frozen manifest are not touched.
- `recipes/dicow_official_queue_20261129_rest.sh` holds exactly the remaining steps of the first queue (same functions, tools,
  commands and order): LSMix-2 DiariZen installation b (driver, decode), AMI IHM-mix oracle a/b + launcher, AMI SDM DiariZen a/b,
  AMI IHM-mix DiariZen a/b. The first instance (pid 101698) is ended between its steps while its running step (LSMix-2 DiariZen
  decode a) continues; the second instance waits for that step's pid first, so no step runs twice and no passed record is rewritten.
- `recipes/dicow_diar_launcher_20261129.sh` and `recipes/gpu_boundary_20261129.sh` (v4, singleton lock) are restarted with the
  second instance's pid; their passed records and the singleton lock prevent any duplicate.

### 2026-11-29 23:17 — DiCoW approval round: dry run and two prepared amendments (nothing applied)
A sandbox dry run of the approval round (DiCoW READY simulated there only; no audit, no real file changed, no GPU) found two
concrete defects, recorded in `evidence/dicow-approval-prep-20261129/README.md`:
1. the prepared verdict-code fix covered only AMI rows (16 recordings fixed), so the LibriSpeechMix PASS rows of the approved scope
   had no official-pair check and listed only the modified-tree folder as evidence. Amended as v2 (every DiCoW PASS row; the
   scored run's own recording count), `evidence/verdict-code-fix-20261129/verdict-code-fix-v2.patch`;
2. the DiCoW package entries (reproduce, acceptance, fresh-sample) still described the modified trees, so acceptance would have
   checked those and not the official exported trees, installation b's environment, the segment driver's environments, overlays
   and checkpoints. Prepared as `evidence/dicow-approval-prep-20261129/dicow-package-entries.patch` (adds the read-only helper
   `tools/dicow_step_done.py` and the committed copy of the driver overlay's shim).
Both are applied once, at the approval round, after the eighth condition, and reviewed by the independent auditor. The
measurement, the tolerance and every existing check stay as they are.

## Registered 2026-11-30 00:47 KST: user approval of the DiCoW approval round, its patches and the fresh-sample regression (before any of it runs)
User message "FINAL OVERNIGHT EXECUTION DIRECTIVE, 2026-11-30" (received about 00:42) approves, for the round after the eighth
DiCoW condition, exactly these files (SHA-256 checked again right before applying; a different hash means they are not applied):
- `evidence/verdict-code-fix-20261129/verdict-code-fix-v2.patch` 3e4ca548ce0c18b77ad73835fe52e872e90a8e0332b1e4f59e6459cefaaaae10
  (tools/publish_protocol_audit.py, tools/results.py), with `test_dicow_official_pair-v2.py`
  9e1c7f0489353d8cc1e3f92e46dffde978513f5d3ee539ad09bf401a2beae870 as tools/test_dicow_official_pair.py;
- `evidence/dicow-approval-prep-20261129/dicow-package-entries.patch` becea972750b952506a5c7d38385dad4aeb6aeb62de3fcc6f92013ce90144934
  (tools/reproduce.py, tools/acceptance_test.py, tools/fresh_sample_check.py, new tools/dicow_step_done.py, new
  locks/dicow-diarizen-driver-overlay-sitecustomize.py).
No other code change, unless a new concrete defect is found (then recorded here before it is made).

Fresh-sample regression (option 1), once, after the eighth condition, GPU about 15-20 min, in new folders
`outputs/fresh-sample-<time>/` only (no stored output and no driver cut set is written): `tools/fresh_sample_check.py community
diarizen dixtral dicow` as patched. Samples and criteria, fixed now:
- community: one sample per corpus input path, as the 13:01 run (AMI SDM EN2002a, IHM, AISHELL-4, AliMeeting channel 1,
  VoxConverse, AVA-AVD excerpts; shortest recording of at least 15 s; installation A); RTTM byte-identical to the scored run;
- diarizen: AMI SDM EN2002b, s80-md and s80-md-v2, release batch 32; RTTM byte-identical to the b32 runs;
- dixtral: LibriSpeechMix 2, group-00032, the README command path; every hypothesis and reference file byte-identical, no session
  with a different error count;
- dicow: official tree, installation a, LibriSpeechMix 2 speakers: the condition manifest's first 16 cuts with oracle turns; the
  same cuts (extended to an even item count) with installation a's DiariZen segments (driver record of 2026-11-29); the official
  segment driver on the first 4 cuts. Every compared file (ref.json, tcp_wer_hyp.json, tc_orc_wer_hyp.json; RTTM) byte-identical
  to the stored measurement of record.
A difference is reported as a failure; no criterion or tolerance changes. The full evaluations of the READY models are not re-run.

Launcher rule basis for the even item counts (user directive §2.5): `evidence/inputs/dicow-launcher-rule-basis-20261130.json`
(3b21a15a..., by `evidence/dicow-approval-prep-20261129/launcher-rule/basis.py`): the nine library files that do the 8-process
batch split and gather (accelerate data_loader/accelerator/state/operations, transformers trainer, trainer_seq2seq,
trainer_pt_utils, training_args, tokenization_mistral_common) are byte-identical in both DiCoW installations to those of the real
8-process Dixtral measurement; DiCoW's dataset is map-style with one item per (cut, sorted speaker) in cut order, there is no
sampler or eval-dataloader override in src/, the evaluation loop is the HF one, and the first occurrence of an item is kept (10
code facts checked at their lines). So with an even count every natural batch is the same pair (and padding) as in one process,
and the extra 8-rank batches repeat natural pairs and are dropped; an odd count differs only in the last batch, which the
launcher check decodes. The rule is unchanged; this records its basis.

## Registered 2026-11-30 01:32 KST: amendment v3 of the DiCoW verdict code, for the independent re-audit's Major findings (before any code change)
The independent re-audit, phase 1 (`audit/reaudit-dicow/VERDICT_PHASE1.json`, 01:30, BLOCKING_FINDINGS), verified all five done
conditions and the launcher rule, and found three Major gaps in the code that would declare DiCoW READY. They are new concrete
defects (directive of 2026-11-30 §3), so the round's code is amended as follows; every change makes a check stricter, none is
loosened, no measurement or tolerance changes, no GPU work is added:
- DC-M1: one function in `tools/publish_protocol_audit.py` checks a DiCoW condition's official evidence end to end, per
  installation, against its expected installation (a: env/dicow-official-torch270 + src/ts-asr-pristine-4f100c039dd1; b: the
  -b pair) and against the outputs: the A/B record, its tree record and, for DiariZen segments, its driver record: run and
  installation, current tool versions (dicow_official_full, dicow_official_tree_check, dicow_official_diar), commit and the
  number of commit files compared, interpreter, tree, the exact official command (main.py of that tree,
  +decode=dicow_v3_beam_joint[_diar], models/dicow, the condition manifest, for DiariZen the driver's cut set), the attempt folder,
  the log naming the interpreter, all_session_wer.csv (path, SHA-256, every session once, the session ids equal to the
  manifest's cuts, per-session values equal to the record, sums equal to main.py's totals), main.py's tcpWER equal to the record's
  and to errors/length, the driver's model, environment, every cut with an RTTM and no failed cut, A and B in different attempts
  on the same manifest. `tools/results.py` calls it: a condition that fails any check is not PASS (PROVISIONAL, the problems in
  its note), and only this row changes, the tables still build. `dicow_official_pair` asserts it for every PASS row.
- DC-M2: the same function requires both installations' launcher records (current `tools/dicow_launcher_batch.py`, same run,
  installation and cut set, run after the decode it compares with; an odd count: the decode exit 0 and identical, or a successful
  re-score). Every 8-process value must be inside the tolerance like A and B; one outside makes the condition SCORE_MISMATCH.
  The four LibriSpeechMix oracle launcher records were written by an older tool version: they are re-run once now with the
  current tool (even counts: CPU only, no GPU; the old records kept next to them as *-superseded-20261130.json).
- DC-M3: `tools/acceptance_test.py` re-verifies every frozen DiCoW PASS from the stored official outputs: the same function,
  and a re-score of every session's tcpWER (collar 5) from the stored ref.json / tcp_wer_hyp.json with meeteval in the official
  environment, compared with all_session_wer.csv and the records. The freeze binds each official record and each
  all_session_wer.csv by SHA-256.
- Also, from the minor findings: `evidence/diagnostic-results.csv` joins the all-or-nothing snapshot (DC-m3); the evidence
  of a DiCoW PASS row lists the official records first and the official command files (DC-m1); the launcher-rule basis is
  corrected and extended to tree b and the configs (DC-m7: with an odd count the filler batches are shifted pairs, also dropped).
  The card states the remaining minor points (DC-m2 roster dependence, DC-m9 driver environments sharing files, DC-m10 cut order).
Tests before applying: the auditor's 21 end-to-end cases (`audit/reaudit-dicow/scripts/patches_adversarial_v2.py`; C00 accepted,
C01-C20 rejected) plus launcher cases, the extended negative tests, and the READY models' rows and bindings unchanged except
for the verdict-code hashes. The amended patches replace v2 and the package-entry patch at the round; their SHA-256 are
registered here before they are applied. Phase 2 of the independent re-audit reviews them.

## Registered 2026-11-30 02:02 KST: v3 addendum for the user's "FINAL RESEARCH INTEGRITY GATE" (received about 01:58; sandbox only so far)
The integrity gate forbids records of the earlier modified implementations as verification evidence of the official
implementation. v3 (01:32) still used them in two places, both now removed in the v3 sandbox before any application:
- the recording count a DiCoW record must cover came from the modified-tree scored run's score.json (tools/results.py
  audit_resolved, and dicow_official_evidence): it is now the registered condition count (tools/dicow_runs.py conditions: 16 for
  AMI, 2620 for LibriSpeechMix), and coverage is checked against the condition manifest's own cuts and all_session_wer.csv;
- the evidence of a DiCoW PASS row listed the modified-tree scored folder and, for AMI, the modified-tree EMMA receipts and the
  conditioning trace: a PASS row's run evidence is now the two official attempts only, its commands their command.json; the
  modified-tree records stay history for rows that are not PASS and in the notes.
The two official measurement tools still read the modified-tree folders as the condition's roster before decoding (they refuse
otherwise; their code is bound into every record and is not changed). That is a precondition of running, not evidence: no PASS
check reads those folders any more, and the card states it (re-audit DC-m2).
Shared preprocessing and evaluation errors (A = B cannot rule them out): the independent re-audit, phase 2, checks the official
decodes' references against the official sources (AMI: the EMMA reference and evaluator pinned in locks/dicow-emma-reference.json;
LibriSpeechMix: the official lists pinned in locks/librispeechmix-test.json) and the scorer independently (meeteval directly).
Protocol-dependent points stay limitations on the card: LibriSpeechMix cut order not repeatable from the release's preparation
(DC-m10), AMI SDM DiariZen's paper value 18.6 versus the checkpoint card's 18.7, the driver's DiariZen environments sharing files.

## Registered 2026-11-30 02:13 KST: AMI DiariZen-segment driver with the expandable_segments allocator (before the re-run)
The official segment driver (`tools/dicow_official_diar.py`, the release's utils/diarizen_diar.py, model s80-md, hub config batch
32) failed on every AMI cut at 02:10-02:12 in both installations, AMI SDM and AMI IHM-mix: 64 of 64 "Failed to process cut ...:
batch_size (32) is probably too large" (pyannote's CUDA out-of-memory message; the process alone held 13.5 GB). The LibriSpeechMix
recordings are short and passed. This is the 2026-11-28 15:39 case of the DiariZen model itself: the hub value 32 runs on this
16 GB GPU only with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which changes only how the caching allocator maps memory
(controls in evidence/inputs/diarizen-official-call-check.json); the approved DiariZen measurement runs batch 32 that way.
Hardware-forced, so the AMI drivers re-run with exactly that allocator setting and nothing else changed: same tool (its code is
bound into every record and stays unchanged; the driver inherits the caller's environment), same model, config, batch 32,
command, both leases. The setting is set for the driver steps only (the decodes run as before), and the driver process's own
environment is captured while it runs (/proc/<pid>/environ: PYTORCH_CUDA_ALLOC_CONF) into
evidence/inputs/dicow-official-diarizen-driver-allocator-20261130.json. The failed records are kept as
*-failed-oom-20261130-0210.json, their attempts (attempt-001) stay; the new attempts are attempt-002. Order: AMI SDM a, b, then
AMI IHM-mix a, b, each driver followed by its decode, then the launcher checks (recipes/dicow_diar_launcher_20261129.sh restarted
on the new queue). The card states the allocator setting for the AMI driver runs.

## Registered 2026-11-30 02:24 KST: files of amendment v3 (applied only at the round; SHA-256 checked right before)
- evidence/verdict-code-fix-20261129/verdict-code-fix-v3.patch 5c051d06672ffafed3f04aea359670072225de6c950e87068b3cd20a587e0144
  (replaces verdict-code-fix-v2.patch of the 00:47 registration);
- evidence/verdict-code-fix-20261129/dicow-package-entries-v2.patch ea45b8e7a1c864231e1468d385d06ab40661a1301200d834771f2e3f508a2ed4
  (replaces dicow-package-entries.patch);
- evidence/verdict-code-fix-20261129/test_dicow_official_pair-v3.py 10e3a34c50a607c41e8bf7fbf0115322950d806aba91ece7144e82c7ced4f68a.
Both patches apply to HEAD e28aa27f9 (git apply --check). Sandbox results in evidence/verdict-code-fix-20261129/README.md
("Amendment v3"). The independent re-audit, phase 2, reviews these files as applied.

## Registered 2026-11-30 02:53 KST: amendment v4 for the re-audit's phase-2a findings (before any code change)
Independent re-audit phase 2a (`audit/reaudit-dicow/VERDICT_PHASE2A.json`, BLOCKING_FINDINGS): AMI IHM-mix oracle verified (6 of 8);
the official references and scoring match the official sources (AMI ref.json = EMMA reference, EMMA's evaluator gives the official
counts, LibriSpeechMix references = the official lists, audio digests match); the AMI driver allocator setting accepted. Two Major
and five minor findings; v4 resolves them on top of v3 (stricter only; no measurement, tolerance or GPU work changes):
- P2A-M1: for an odd item count the launcher gate opens the launcher's own attempt: its folder, mini cut list(s) by SHA-256, the
  batch it claims recomputed from the cut set ([last cut's last speaker, first cut's first speaker]), main.py's Metrics line in its
  log, the target speaker's hypothesis compared with the whole decode's (must agree with the record's "identical"), and when they
  differ the re-score folder: its hypothesis = the whole decode's with only that speaker replaced, its ref.json byte-equal, the
  8-process value recomputed from the session's re-scored counts. Acceptance re-scores that session with meeteval.
- P2A-M2: the official protocol manifest names, for DiCoW, the official decode (tools/dicow_official_full.py, the exported tree's
  src/main.py) as the implementation and the launcher-rule basis as the batching/speaker-order source; a DiCoW PASS row cites no
  modified-tree record (native batch order, mixture membership, predicted-ids/roster/script records of the batch-4 path stay on
  rows that are not PASS).
- P2A-m1: main.py's own Metrics line is re-read from the whole decode's log and compared with the records. P2A-m3: installation
  b's environment, tree and attempt must be other files than a's (real paths, inodes). P2A-m4: the test picks its "other run"
  relative to the one tested. P2A-m5: a post-hoc decision may name the condition it belongs to; the AMI SDM DiariZen-label
  decision is attached to the DiariZen condition only.
- P2A-m2 (statement): the 02:02 block said no PASS check reads the modified-tree folders. That holds for the DiCoW PASS checks,
  but the table build still asserts on some modified-tree history records (it fails closed, never a false PASS) and acceptance
  still checks the modified trees and their environments as part of the package (the roster precondition). Stated as such on the
  card.

## Registered 2026-11-30 03:41 KST: files of amendment v4 (applied only at the round; SHA-256 checked right before)
- evidence/verdict-code-fix-20261129/verdict-code-fix-v4.patch 5bf49567bd5e664dc73a25d52bf8926e529f219baf58696181f2d812ce424961
- evidence/verdict-code-fix-20261129/dicow-package-entries-v3.patch 6d57ffa1f3ebde311471c9447bb40b39368c931d0cbcf0e3c256792f9736f3d0
- evidence/verdict-code-fix-20261129/test_dicow_official_pair-v4.py ab0ecbb4550c0ba5181e58926a546c4820faac5d7e455d6b076fe025b8e25593
They replace every earlier patch file of this round. Both apply to HEAD a3744324e. Sandbox results: the README there, "Amendment
v4". Phase 2b of the independent re-audit reviews them as applied in the real tree.

## Registered 2026-11-30 08:16 KST: amendment v5 for the re-audit's phase-2b part-1 findings (before any code change)
Phase 2b part 1 (`audit/reaudit-dicow/VERDICT_PHASE2B_PART1.json`, BLOCKING_FINDINGS): AMI SDM DiariZen (A and B) and AMI IHM-mix
DiariZen A verified from the outputs; all four AMI drivers verified (16/16 RTTMs, allocator captured, cut set read by each
decode; AMI SDM a and b turn-identical to the approved DiariZen batch-32 runs); the paper's 18.6 is the registered,
score-independent target of AMI SDM DiariZen (the checkpoint card's 18.7 is a disclosed source conflict). v5, on top of v4,
stricter only:
- P2B-M1: the segment driver's attempt is opened: the decoded cut set must be the file inside that attempt, its rttm/ names must
  equal the condition's cut ids and be written by that run, and its driver.log must hold no "Failed to process cut".
- P2B-m1: v3's launcher checks come back (single-process value and session equal to the whole decode's).
- P2B-m2: the mini decode's own all_session_wer.csv must agree with its Metrics line, and acceptance re-scores the mini decode's
  last session with meeteval against that csv.
- P2B-m3: the two installations' decode attempts share no file (device, inode).
- P2B-m4: an unreadable DiCoW record makes that row PROVISIONAL instead of stopping every table.
- P2B-m5: item 0 and item N-1 are taken over cuts that have speakers (no index error).

## Registered 2026-11-30 08:43 KST: files of amendment v5 (applied only at the round; SHA-256 checked right before)
- evidence/verdict-code-fix-20261129/verdict-code-fix-v5.patch 6769f144fd2e16b1dd036542da91cfd2da1c09f7259d8ecfe54caae66bdf0d4a
- evidence/verdict-code-fix-20261129/dicow-package-entries-v4.patch b0e4aef6b832beb4b3fe7b3d7189738bad1d44db2697bf56cf38980098e42cfb
- evidence/verdict-code-fix-20261129/test_dicow_official_pair-v4.py ab0ecbb4550c0ba5181e58926a546c4820faac5d7e455d6b076fe025b8e25593 (unchanged)
They replace every earlier patch file. Both apply to HEAD 7521def19. Sandbox results: README "Amendment v5".

## Registered 2026-11-30 09:37 KST: amendment v6 for the re-audit's phase-2b part-2 findings (before any code change)
Phase 2b part 2 (`audit/reaudit-dicow/VERDICT_PHASE2B_PART2.json`, BLOCKING_FINDINGS): all eight conditions verified, v5 applied
exactly as registered (byte-identical files), the READY models' scope rows and entries unchanged. One Major and two minor findings,
fixed in the real tree (the round is under way; no sandbox step is evidence):
- P2B2-M1: `tools/publish_protocol_audit.py` added `evidence/inputs/dicow-ami-sdm-diar-native-mask-pair.json` (a modified-tree
  aligned-label record of 2026-11-27) to the AMI SDM DiariZen row whatever its status; it gets the same `status!='PASS'` guard as
  the other modified-tree receipts. The auditor's allowlist scan (`audit/reaudit-dicow/scripts/p2b2_scan_allowlist.py`) must then
  find no non-official DiCoW record in any PASS row.
- P2B2-m1: a DiCoW record that is valid JSON but not an object is an unreadable record of its row (PROVISIONAL), not an error
  that stops every table.
- P2B2-m2: an unreadable installation-b record is named as such in the row's note instead of "awaiting installation b".
No measurement, tolerance or other check changes. The tables are rebuilt; the re-audit re-checks and then writes the bindings.

## Registered 2026-11-30 09:45 KST: amendment v7, the audited-conditions reader (before the code change)
The reuse verification of 09:43 (`evidence/inputs/reproduce-baselines-reuse-20261130-0943.log`, kept, EXIT 1) stopped at its first
step: `tools/publish_protocol_audit._audited_conditions` (it marks conditions an independent re-audit VERIFIED) reads every
audit/reaudit-*/VERDICT.json and raised AttributeError on the new audit/reaudit-dicow/VERDICT.json, whose `conditions` is an object
keyed by condition name instead of the list of objects with `condition_id` the earlier re-audits wrote. That one file stopped every
table: the same defect class as P2B-m4. v7: the reader takes a list or an object of entries, counts only entries that are objects
with a `condition_id` and verdict VERIFIED, and skips an unreadable file; nothing else changes. The re-audit is asked to write its
conditions in the established list form with condition_id. The code change makes the 09:43 log a log of older code (it stays in
the repository); the bindings become stale and the re-audit re-confirms them once more; then reuse, freeze and acceptance run again.

## Outcome 2026-11-30 10:09 KST: DiCoW v3.3 BASELINE READY (the fourth)
All eight conditions of the approved DiCoW scope are Strict PASS from the untouched official tree's own whole-condition A/B decodes
(AMI SDM 14.430 / 18.581, AMI IHM-mix 10.983 / 15.256, LibriSpeechMix 1 1.696 / 1.773, LibriSpeechMix 2 2.144 / 3.089, oracle /
DiariZen segments; A = B; every 8-process value inside the tolerance). The independent re-audit (`audit/reaudit-dicow/VERDICT.json`,
phases 1, 2a, 2b and the final confirmation) VERIFIED all eight and re-confirmed the bindings of community, diarizen and dixtral; its
seven Major findings were fixed before approval (amendments v3-v6, v7 for the audited-conditions reader), each registered here
first. Fresh sample (evidence/inputs/fresh-sample-check-20261130-0912.json) identical for all four READY models; reuse
(reproduce-baselines-reuse-20261130-0950.log) EXIT 0; freeze (research_baseline/BASELINES_FROZEN.json); acceptance
(acceptance-test-20261130-1004.json) 254/266 with 0 approved-scope failures. Strict PASS 27 of 149 (27 of the 81 zero-cost).
Limitations stated on the card: AMI SDM DiariZen holds against the paper's 18.6 only (checkpoint card 18.7); AMI drivers with the
expandable_segments allocator; driver environments sharing files; the roster precondition; LibriSpeechMix cut order; shared base
interpreter; the driver's torch 2.8 shim.

## Registered 2026-11-30 10:11 KST: DiCoW official path for the zero-cost conditions outside the approved scope (before any run)
User message "FINAL BASELINE APPROVAL, REMAINING REPRODUCTION & CLEAN CODE" (about 10:05): continue the executable official
reproduction; Nemotron has GPU priority as soon as the user's root action is in place. Until then the GPU runs the eight DiCoW
conditions of the zero-cost scope that are outside the approved scope and have a complete roster, with exactly the approved
procedure and tools (no change): per condition, installation a then b, `tools/dicow_official_full.py` (oracle) or
`tools/dicow_official_diar.py` + `tools/dicow_official_full.py` (DiariZen segments), then `tools/dicow_launcher_batch.py` for a and b.
Order, shortest first (speaker items): Libri2Mix clean, Libri2Mix both, LibriSpeechMix 3 speakers, Libri3Mix clean; oracle, then
DiariZen segments. NOTSOFAR-1 and Libri3Mix both are not run (their rosters are incomplete, so the official tools refuse).
A segment driver that fails with pyannote's batch-32 out-of-memory message is re-run once with the allocator setting of the 02:13
registration (expandable_segments, captured from the running driver), nothing else changed. Strict PASS as registered (A and B
and every 8-process value inside the tolerance). The table step stays DEFERRED until the last of them, so the four READY bindings
stay valid meanwhile; then the tables are rebuilt once, and because the DiCoW binding covers all DiCoW rows, the re-audit
re-confirms it for exactly the changed rows (outside the approved scope). The GPU boundary script is restarted on the new queue so
that Nemotron (registered 18:03 / 19:32) takes the GPU at the next step boundary once vm.swappiness is 1.

## Note 2026-11-30 11:12 KST: Phase 2 directive; Nemotron gate state; deep official search started (nothing run, no criterion changed)
User message "PHASE 2 — Nemotron Priority & Deep Official Artifact Recovery" (about 11:05): Nemotron first, then LS-EEND, SPATEX and
PhaseCoder from new official evidence, then independent evaluations of public official models (Track B, never counted as READY),
then the extra DiCoW conditions. The GPU boundary (`recipes/gpu_boundary_20261129.sh`, restarted 10:12 on the extra-DiCoW queue)
gives Nemotron the GPU at the next DiCoW step boundary once vm.swappiness is 1; the registered memory gate (19:32) then decides.
Measured 11:10: MemAvailable 48.4 GiB, SwapFree 3.4 GiB, memory PSI 0, overcommit_memory 0, panic_on_oom 1, swappiness 60, no Xid /
OOM / panic / hung-task line since boot, GPU 12.9 GB used by one DiCoW decode. Committed_AS 54.8 GiB > CommitLimit 40.1 GiB: by
commit charge (VmData+VmStk) Chrome about 13.5 GiB, VS Code 11.4, the agent CLI 5.4, the DiCoW decode 4.8 (stopped at the
boundary), cups 3.3. Without the DiCoW decode it is still about 45 GiB, so the gate's Committed_AS <= CommitLimit check would fail
and Nemotron would stay BLOCKED (resource) without a smoke test. The gate is kept as registered; the user's options are to close
large desktop applications before the attempt and to set vm.swappiness=1. Four independent read-only search agents started
(LS-EEND, SPATEX, PhaseCoder official material; Nemotron's officially supported execution options), results to
research_baseline/deep-search-20261130/. The author requests were sent by the user (their message).

## Correction 2026-11-30 11:20 KST to the 11:1x note (measurement only; nothing run, no criterion changed)
- Units: at 11:10 Committed_AS was 54,787,192 kB = 52.2 GiB and CommitLimit 40,092,820 kB = 38.2 GiB (the note wrote 54.8 / 40.1
  "GiB", which were the kB values read as millions).
- The per-application figures of that note (Chrome 13.5, VS Code 11.4 GiB) were VmData+VmStk, a virtual-size proxy, not physical
  memory and not the exact commit charge. Re-measured at 11:2x per process tree (smaps_rollup; commit = the size of VMAs flagged
  `ac`, accountable, in /proc/<pid>/smaps): Chrome 27 processes PSS 2.0 GiB, RSS 3.8 GiB (shared pages double-counted), SwapPss
  0.15 GiB, accountable 13.2 GiB; the DiCoW decode 5 processes PSS 2.5, accountable 5.0 GiB; slack 3.1; the agent CLI 0.3; other
  user processes 7.3 GiB. VS Code was no longer running (Committed_AS had fallen to 42.9 GiB). The rest of Committed_AS (about 14
  GiB) is in root-owned processes and shared memory (Shmem 5.4 GiB), not attributable per user process here.
- Gate projection: at the next DiCoW step boundary (decode exited) Committed_AS would be about 37.9 GiB against CommitLimit 38.2
  GiB, a margin of about 0.3 GiB, less than its normal fluctuation; with Chrome closed about 24.7 GiB. SwapFree 4.1 GiB and
  MemAvailable 46.9 GiB pass. The agent CLI runs in gnome-terminal and the GPU queue and boundary under the systemd user manager,
  so closing Chrome affects neither.

## Note 2026-11-30 11:22 KST: user root action for the one Nemotron attempt
The user closed Chrome (Committed_AS 52.2 -> 29.2 GiB with the DiCoW decode running; about 24 GiB expected at the boundary, against
CommitLimit 38.2 GiB) and set vm.swappiness=1 in their own terminal (seen at 11:22:06). The boundary (pid 2345611) runs the registered
memory gate at the end of the running DiCoW step (Libri2Mix clean oracle a), then, only if every check passes, the one smoke test
and the registered chain. Afterwards the user restores vm.swappiness=60 (sudo needs their terminal; the agent cannot run it).

## Outcome 2026-11-30 11:27 KST: Nemotron memory gate FAILED at the 11:26 boundary; Nemotron stays BLOCKED (resource)
`evidence/inputs/nemotron-memory-gate-20261130-112618.json`, measured right after the DiCoW decode (Libri2Mix clean oracle a) ended:
swappiness 1, SwapFree 4.4 GiB, MemAvailable 51.1 GiB, Committed_AS 24.1 GiB <= CommitLimit 38.2 GiB, GPU idle: passed.
Failed: (1) the kernel check: two new NVRM lines at 10:11:46, two seconds after a DiCoW decode started, "Out of memory
[NV_ERR_NO_MEMORY] ... system_mem.c:356" and "... pRmApi->Alloc(... NV01_MEMORY_SYSTEM ...) @ nv_gpu_ops.c:4969": the NVIDIA driver
failed a host-memory allocation (the same class as 2026-11-29 16:54, and exactly the kind of allocation the unified-memory route
makes in bulk); (2) memory PSI full avg10 0.27 > 0.1 (avg60 0.13, avg300 0.03), at the moment the decode released its memory.
As registered (19:32, v4): no smoke test, Nemotron BLOCKED (resource), DiCoW resumed (11:26:18), no later attempt. The user restores
vm.swappiness=60. The agent's watcher had read a kernel log file that no longer updates and did not see the 10:11 lines; it now
reads journalctl. A further attempt needs new evidence and the user's decision (e.g. a fresh boot, or the documented
max_batch_dur knob as a separate, user-approved condition: research_baseline/deep-search-20261130/nemotron.json).

- 2026-11-30 11:30: the user restored vm.swappiness=60 (seen 11:30:08).

## Note 2026-11-30 11:35 KST: results of the deep official search (read-only; nothing run; no status changes)
Files: research_baseline/deep-search-20261130/{lseend,spatex,phasecoder,nemotron}.json (each finding with URL, revision, lines,
SHA-256 and status). No finding resolves a blocker of a Strict condition:
- LS-EEND: stays MISMATCH. New: the release's AMI config sets max_speakers 4 while the paper's rule gives 5 (CONFLICTING; our
  5-speaker control already exists); the first author named Kaldi egs/ami/s5c in issue #7 (THIRD-PARTY CLUE for the data
  preparation; s5c has no 8 kHz step); the released ami.ckpt is the file the released config loads (OFFICIAL PARTIAL), not shown
  to be the Table VII model. No control experiment is justified. Track B: the raw AMI eval/dev rows meet the implementation
  criteria from existing records (official code, released checkpoint, new inference in two installations, the README's evaluator)
  with a MISMATCH 21.213 / 21.568; a candidate only, not independently confirmed.
- SPATEX: stays BLOCKED (asset). New: the archived 4_var_unmatch per-scene CSV averages 13.80 dB while the paper's Table 2 says
  13.82 (CONFLICTING; no published export gives 13.82); the paper says the dataset is public, the repository has only the
  generator (CONFLICTING); the official demo selection rule (scripts/build_demo.py:58-66) agrees with the recovered seed rule
  (seed 42 + index) on the published demo scenes (OFFICIAL PARTIAL, microphone count and geometry type only; check in
  research_baseline/deep-search-20261130/spatex-demo-check/). Wording correction: the authors' microphone-count columns of
  3_var_match and 4_var_unmatch are identical by construction, so "4_var_unmatch counts match 500/500" is the matched roster, not
  independent evidence.
- PhaseCoder: stays BLOCKED (asset). New: Orbax's own tests show the README loader can never read checkpoints/v1 without the
  missing _METADATA (OFFICIAL PARTIAL); Appendix A/D fix the azimuth reference (centroid, atan2(y, x), counter-clockwise, 0 to the
  right) (OFFICIAL PARTIAL); the colab's 37-step grid (9.73 deg) and Appendix A's 10 deg grid disagree (CONFLICTING); the public
  LOCATA documentation and toolkit define the azimuth frame, the per-source VAD labels and Munkres assignment with a 30 deg gate
  (OFFICIAL CONFIRMED; basis for a Track B evaluation).
- Nemotron: max_batch_dur is NVIDIA's documented knob for feature-extraction OOM and, in the pinned source, only splits feature
  extraction (OFFICIAL CONFIRMED); no official source states bitwise or DER invariance, so the 3000 runs stay a separate condition
  without a user-approved amendment; the speaker-counting rule we use is the official one.

## Registered 2026-11-30 11:36 KST: SPATEX Track B, "OFFICIAL MODEL — INDEPENDENT EVALUATION" (before any run; never a Strict PASS)
Directive "PHASE 2" §5/§7 (Track B): the released variable-array model, unmodified, on test sets built by the official generator
with its documented command, scored by the official evaluator; the result is an independent benchmark, not the paper's evaluation
sets, and is never counted as Strict PASS or READY. Fixed in advance (plan: research_baseline/deep-search-20261130/spatex.json):
1. Model: official tree src/spatex @ 9d0cd2d5 with no tracked change (git status clean), checkpoints/spatex_variable.pt and
   configs/spatex_variable.json copied as experiments/spatex_variable/{85.pt,config.json} (README); SHA-256 checked first.
2. Test sets: `python -m src.training.build_testsets --librispeech_root .artifacts/data/libri-verified/LibriSpeech
   --out_root .artifacts/outputs/spatex-trackb-20261130/Testset --segments 2 --num_samples 500 --subsets 1_4ch_fixed 3_var_match
   4_var_unmatch` (README defaults: seed, --n_workers 0) in the pinned CPU environment env/spatex (torch 2.4.1+cpu, numpy 1.23.5,
   scipy 1.10.1, pyroomacoustics 0.9.0); a SHA-256 manifest of every written file.
3. Evaluator: `python -m src.training.run_testsets spatex_variable --testset_root <that Testset> --segment seg_2s --subsets
   1_4ch_fixed 3_var_match 4_var_unmatch --checkpoint 85.pt --paper_metrics --out_root .artifacts/outputs/spatex-trackb-20261130/metrics
   --use_cuda --gpu_ids 0` (README) in env/spatex-gpu (torch 2.8.0+cu128: a hardware-forced deviation from the 2.4.1 pin, disclosed),
   under both GPU leases (it starts at a GPU step boundary).
4. Reported, descriptively, against the paper (2-8 unmatched against both 13.82, the paper, and 13.80, the archived CSV): every
   metric the evaluator prints with --paper_metrics, per subset, over all 500 scenes. Nothing is tuned; no per-scene comparison with
   the authors' CSVs; no PASS label whatever the outcome. Out of scope: 9-10 microphones (no generator), fixed-4 rows (no 97.pt).
5. Independent check afterwards (a fresh-context reviewer, read-only): commands, hashes, tree state, coverage, metric aggregation.

## Registered 2026-11-30 11:38 KST: PhaseCoder Track B, "OFFICIAL ENCODER — INDEPENDENT EVALUATION" on public LOCATA (before any run; never a Strict PASS)
Directive "PHASE 2" §6: the released 6M encoder, unmodified, on the public LOCATA protocol; not Table 1 (its recording lists,
speech-frame rule and decoding are unpublished); never counted as Strict PASS or READY. Fixed in advance (plan:
research_baseline/deep-search-20261130/phasecoder.json, track_b_plan):
1. Model: a pristine export of google-deepmind/phasecoder 7db2e47c (git archive, every file equal to the commit's blob; the working
   tree src/phasecoder carries local patches and is not used), phasecoder_model.py SHA-256 77ea50be...; checkpoint checkpoints/v1 as
   released, restored by the unmodified checkpoint_utils.load_model on a copy that adds only the missing _METADATA (83eba750...;
   equivalence: evidence/inputs/phasecoder-official-loader-equivalence.json, 16/16 bit-identical). Environment env/phasecoder (A)
   and env/phasecoder-independent (B), CPU.
2. Data: LOCATA final release (local copy, manifest data/locata/manifest.json), array benchmark2 (NAO), microphones 1-8; every
   public recording of Task 1 (dev 1-3, eval 1-13) and Task 2 (dev and eval, all public), none dropped (the paper's 14-recording
   list is unknown); Task 3 not in this evaluation.
3. Input: 48 kHz -> 16 kHz by scipy.signal.resample_poly(x, 1, 3); non-overlapping 250 ms frames (4000 samples) on the array clock,
   the model input of 4352 samples centred on each frame (zero padding at the recording edges); microphone coordinates in metres
   from the official array position and orientation files, in the array's own frame.
4. Truth and scored frames: source azimuth from the 8-microphone centroid in the array frame, the paper's convention (Appendix A:
   atan2(y, x), counter-clockwise; checked numerically against LOCATA's own azimuth); a frame is scored if at least 50 % of its
   samples are active for at least one source by the official VAD_benchmark2_<source>.txt (variants "any active" and "all active"
   reported too).
5. Decoding: argmax over the direction classes on the official colab's grid (np.linspace(0, 360, 37, endpoint=False)); the
   no-source class reported as its own rate; the Appendix-A 10 degree grid reported as a secondary.
6. Metrics: circular absolute error to the nearest active source (primary) and the LOCATA-style Munkres assignment with a 30 degree
   gate (secondary, implemented after the official measures.m); MAE and Acc@10 (error <= 10 deg; < 10 also reported) pooled over
   scored frames, per task and split, and per recording; installation A, and B on the same frames (equality reported).
7. Independent check afterwards by a fresh-context reviewer (read-only): export, loader, inputs, conventions, coverage, metrics.
RSL2019 is not evaluated here: the array's 0 degree mark relative to the microphone frame is not fixed by public documentation.

## Outcome 2026-11-30 11:58 KST: PhaseCoder Track B as registered (official encoder, public LOCATA; never a Strict PASS)
Record evidence/inputs/phasecoder-trackb-20261130.json, runner recipes/phasecoder_trackb_20261130.py (the version that produced the
registered run, 8ef2d9e6..., is kept as runner-as-used-for-registered-run.py in .artifacts/outputs/phasecoder-trackb-20261130/).
Pristine export of 7db2e47c (27 files equal to the commit's blobs), released checkpoint with the regenerated _METADATA (83eba750...,
reproduced by an unmodified Orbax save), unmodified load_model; all 31 public LOCATA Task 1/2 recordings, 540 scored frames
(>= 50 % VAD), installations A and B bit-identical (31/31 recordings, 771 frames). Registered result (colab grid
np.linspace(0, 360, 37)): MAE 155.44 deg, Acc@10 0 %; the no-source class wins the full argmax on 98 % of scored frames; Munkres
(30 deg gate) associates 0.19 % of frames. An independent TDOA check of the truth (GCC-PHAT) agrees with the truth directions, not
their opposites, for every source, so the 180 deg offset lies in the mapping of the model's classes to angles.
Post-hoc diagnostic, NOT adopted: re-decoding the stored posteriors (no new inference) with a signed grid -180..+180 deg (the
paper's Appendix A labels are atan2(y, x), signed; PROTOCOL.md 2026-11-26 had read the grid that way, and its synthetic-direction
control then gave 35.0 deg against 146.7 deg for the colab grid) gives MAE 12.00 deg, Acc@10 59.63 % (Munkres MAE 8.86 deg,
89.4 % associated). Adopting it would be a decision taken after the result: it needs the user's decision and a registered
amendment that names its score-independent basis (Appendix A, the 2026-11-26 synthetic control), and stays disclosed as post hoc.
The independent review (item 7) is still open.

## Registered 2026-11-30 12:02 KST: PhaseCoder Track B amendment, decoding grid (POST HOC, user decision)
User decision (question answered 2026-11-30 about 12:00): adopt for the PhaseCoder Track B result the signed decoding grid
g_j = -180 + 10 j deg, j = 0..36 (the paper's Appendix A eq. 11 with v_min = -180, v_max = 180, the signed atan2(y, x) label range of
eq. 7), in place of the colab grid np.linspace(0, 360, 37, endpoint=False) registered at 12:0x.
- Taken AFTER the registered result was known (colab grid: MAE 155.44 deg, Acc@10 0 %); disclosed as post hoc.
- Score-independent basis: the paper's Appendix A (labels are atan2(y, x), a signed range; eq. 11 an endpoint-inclusive grid), as
  this protocol already read it before the registrations ("PhaseCoder v2 Appendix B gives the signed atan2(y, x) label and an
  endpoint-inclusive grid ... a candidate grid of -180 to +180 in 10 degree steps"), and the 2026-11-26 synthetic-direction control
  (known synthetic directions, not LOCATA; .artifacts/outputs/phase-directions-geometry: appendix_signed 35.0 deg against the colab
  grid 146.7 deg; run with the earlier patched loader). The official colab's grid conflicts with it (CONFLICTING, deep search).
- Adopted Track B result (stored posteriors re-decoded, no new inference, A = B): all 31 recordings, 540 scored frames: MAE 12.00 deg,
  Acc@10 59.63 %; Munkres (30 deg gate) MAE 8.86 deg with 89.4 % of frames associated; per task/split in
  .artifacts/outputs/phasecoder-trackb-20261130/posthoc-signed-grid-{A,B}.json. Both results stay reported. It is an independent
  evaluation of the official encoder on public LOCATA, labelled "post hoc decoding grid", never a Strict PASS, and not Table 1.
Not entered in research_baseline/post_hoc_decisions.json (that register belongs to the 149 master-table conditions, and changing it
would change verdict-code hashes of the READY package without any effect on them).

## Correction 2026-11-30 14:11 KST: Track B outcomes after the independent review (audit/trackb-review-20261130/VERDICT.json)
SPATEX Track B (VERIFIED by the review): reference SI-SNRi 13.204623 / 14.403841 / 13.460454 dB (fixed-4 / 2-8 matched / 2-8
unmatched), 500 scenes each; the generator re-run by the reviewer gave all 6003 files byte-identical; the means re-derived from
the evaluator's own batches. Disclosed (review minors): the GPU environment differs from the release pins in Python 3.12, numpy,
scipy, pandas, torchaudio and soundfile, not only torch; the experiments/ copies are symlinks (content equal); the evaluator exits 0
even if a subset fails (all three completed, 63/63 batches); the test sets depend on the generator's thread count (one thread:
2167 files differ by at most 1 LSB); dITD is fragile across devices (CPU 12.31 against GPU 13.79 on the same unmatched scenes; the
pinned CPU evaluator gives unmatched SI-SNRi 13.470877, +0.010 dB). Independent evaluation on official-generator scenes, not the
paper's sets; never a Strict PASS.
PhaseCoder Track B (review: every number recomputed; NOT VERIFIED only on the amendment's documentation, fixed here):
- PC-1 (Major): the 12:02 amendment cited .artifacts/outputs/phase-directions-geometry, which was made with the locally modified
  model (jnp.tile instead of the release's jnp.repeat; RUN_NOTES.md:88); that is not admissible evidence. The score-independent
  basis is instead the release twin .artifacts/outputs/phase-directions-release (unmodified official package; re-run bit for bit
  by the reviewer): synthetic known directions give signed grid 2.81 deg, colab grid 172.40 deg, colab + 180 deg 7.60 deg. It
  supports the -180 deg origin and the 10 deg spacing. The adopted numbers do not change.
- PC-2: the label definitions are in the paper's Appendix B (not A); the paper never states v_min / v_max as numbers, so -180/+180
  is an inference (supported by the release twin above).
- PC-3: the adoption is recorded here and in evidence/inputs/phasecoder-trackb-20261130.json; the run's own posthoc files keep
  their original "not adopted" note (written before the decision; not edited).
- PC-4: the registered 10 deg secondary grid used v_min = 0, unlike this protocol's earlier reading; disclosed.
- PC-5: the TDOA check of the truth covered 31 of 60 sources (Task 2 sources with under 0.5 s of solo speech excluded).
- PC-6: 98 % of scored frames are won by the no-source class and the result depends on input level (LOCATA at -62 to -48 dBFS RMS;
  at x10 gain the no-source share is 49 % and the signed-grid MAE 10.08 deg); disclosed as a limitation, nothing tuned.
- PC-7/PC-8: A and B have identical package versions (reproducibility, not robustness); LOCATA's truths lie between 22 and 148 deg,
  so LOCATA alone cannot pin down the class-to-angle map (the synthetic release twin does).

- 2026-11-30 14:12 (review PC-9, wording): the score-independent basis of the PhaseCoder grid amendment is the reviewer's re-run with the unmodified official package, audit/trackb-review-20261130/out/pc-direction-control-official.json (bit-identical to .artifacts/outputs/phase-directions-release, which was made on 11-26 with a near-release patched runtime). Both Track B results are VERIFIED by the independent review.

## Registered 2026-11-30 14:13 KST: LS-EEND Track B, "OFFICIAL IMPLEMENTATION — VERIFIED, RESULT MISMATCH" (existing records; before the review; never a Strict PASS)
Directive "PHASE 2": a model whose official code and checkpoint were run in a real new inference and scored by the official
evaluator may be reported as Track B after an independent review. Scope fixed in advance, no new run and no rescoring choice:
- Rows: AMI eval and AMI dev, mixed headsets, 8 kHz, no median filter (master_evaluation.csv: A = B 21.21262 / 21.56796 against the
  paper's 20.76 / 20.97, MISMATCH). The oracle-SAD rows are NOT included (official sad_post_process.py needs a local one-line patch;
  no evaluator stated). CALLHOME, DIHARD and the simulated sets: not available (access / assets).
- Basis: research_baseline/deep-search-20261130/lseend.json track_b_implementation; official code adcdde13 with only the key rename
  the official streaming_infer_dia.py:128-129 performs, unmodified abb1e53 bit-identical on all 34 meetings
  (evidence/inputs/lseend-unmodified-release-equivalence-full.json); released checkpoint sha256 5b1df8f0...; two separately
  provisioned installations with byte-identical outputs; README evaluator (metrics.py, 10 ms labels, no collar, no median filter).
- Open Strict blockers stay open (8 kHz conversion command unknown; max_speakers 4 vs 5 CONFLICTING; reference PARTIAL). The Track B
  value is the result of the official implementation on our 8 kHz input, not a reproduction of Table VII.
- An independent fresh-context review (read-only) decides VERIFIED / NOT VERIFIED; a review finding never changes the numbers.

## Outcome 2026-11-30 14:38 KST: LS-EEND Track B review (audit/trackb-review-lseend-20261130/VERDICT.json): VERIFIED, result MISMATCH
Registered scope only (AMI eval / dev, mixed headsets, 8 kHz, no median filter). The reviewer recomputed DER with the official
metrics.py gen_ref (collar 0, threshold 0.5, median 1, 10 ms labels) from the stored h5: 21.21262401342392 / 21.567969024181366,
A = B, component counts equal score.json; re-ran the unmodified first release abb1e53 (34/34 meetings bit-identical); checkpoint
5b1df8f0... (README Drive id); 16/16 eval and 18/18 dev meetings; the 8 kHz files re-created with the recorded ffmpeg soxr command
match both installations. No Critical or Major finding. Disclosed (review minors; no number or label changes):
- LS-1: the same official run also prints a 100 ms-resolution DER of 20.736 / 21.051 (within 0.10 of the paper's 20.76 / 20.97).
  The registered evaluator is metrics.py at 10 ms (README; first author in issues #5 and #14), so the label stays MISMATCH; the open
  Strict blocker is "scorer resolution and reference", not only "reference PARTIAL". Not adopted: choosing the scorer after the
  score is forbidden; it needs the authors' answer.
- LS-2: "README evaluator" = the official gen_ref with the README's AMI settings; the literal README commands do not run as shipped
  (hard-coded author paths; their defaults are collar 50 and median 11).
- LS-3: installations A and B share 22,458 of 24,932 package files and 1,195 overlay files by inode (uv hard links), and the
  interpreter, source tree, checkpoint file and ffmpeg: A = B shows repeatability, not two independent installations (the DiCoW rule
  would not accept it). "Separately provisioned" in the registration overstated this.
- LS-4: ffmpeg soxr was fixed at the package rebuild (f6e6617eb, 2026-11-25 22:58) after a pre-reset pipeline with scipy
  resample_poly had given 21.927 % on eval; no reason was recorded. It cannot explain the MISMATCH (that value was further away).
- LS-5: "only the key rename" is wording: the patch also adds map_location, a .get("state_dict") and drops a no-op line (all
  behaviour-neutral, abb1e53 bit-identical); the tree also carries an unused sad_post_process.py edit and __pycache__ folders.

## Registered 2026-11-30 19:52 KST: Nemotron retry after the reboot (user decision: option (a))
User message (about 19:50): rebooted (boot 19:44:44), set vm.swappiness=1 in their own terminal, "continue the reproduction".
This is option (a) of the 11:26 gate failure. Runner recipes/nemotron_after_reboot_20261130.sh = nemotron() of
recipes/gpu_boundary_20261129.sh v4 unchanged: the memory gate (recipes/nemotron_memory_gate_20261129.py, unchanged; any failed
check -> nothing runs, BLOCKED), the one allocator smoke test (second and last attempt, guards unchanged), and only if it passed
the control, feature equivalence, representatives and the approved-scope card runs (cu13 and cu12; AMI SDM and AliMeeting Far;
latencies 30.4 / 1.04 / 0.64 / 0.32). Differences, none affecting a result: no DiCoW pause (no queue after the reboot), no tmpfs
step (done 2026-11-29); the "tables" step is deferred to one rebuild after the DiCoW zero-cost extras (a rebuild now would change
DiCoW's out-of-scope rows and its READY fingerprint mid-way); then the DiCoW zero-cost queue resumes (its step interrupted by the
reboot, Libri2Mix clean DiariZen decode b, is repeated from the start; the interrupted attempt is kept).
Inputs after the reboot: the five cu13 manifests' audio all exist; AMI SDM / IHM / AliMeeting on disk; NOTSOFAR SC from the
content-addressed cache /run/user/1000/speech-official-audio-cache, re-created at boot, 160/160 files hash = name. Host: swappiness
1, SwapFree 8.0 GiB, MemAvailable 47.1 GiB, Committed_AS 20.9 / CommitLimit 38.2 GiB, PSI 0, no NVRM line but the module load.

## Outcome 2026-11-30 19:54 KST: Nemotron retry after the reboot: gate PASSED, smoke test FAILED (last attempt)
Memory gate 19:52:45 passed (evidence/inputs/nemotron-memory-gate-20261130-195245.json). Smoke test cu13 (second and last
attempt, guards unchanged; evidence/inputs/nemotron-managed-allocator-smoke-cu13-20261130-1952.json): default and managed phases
exit 0; the oversubscribed phase was stopped by the unchanged guard after 7.1 s: "swap use grew by 1.40 GiB, above the 1.0 GiB guard" (host
MemAvailable minimum 25.71 GiB, GPU 15834 MiB, PCIe rx/tx 28.34/53.66 GiB),
with vm.swappiness=1 on a fresh boot. No NVRM, Xid or OOM line. As registered: the unified-memory route stays BLOCKED (resource)
and is not repeated; nothing of the chain ran; the card's literal command remains impossible on this 16 GB GPU. Remaining route:
the existing max_batch_dur=3000 runs as a separate condition, only with the user's approval (never a Strict PASS of the card
command). The DiCoW zero-cost queue resumed at 19:53:30.

## Registered 2026-11-30 20:06 KST: Nemotron Track B, "OFFICIAL MODEL — MEMORY-FORCED max_batch_dur" (user decision; never a Strict PASS)
User decision (question answered about 20:05, after the last smoke test failed): report the max_batch_dur=3000 runs as a separate
Track B condition. Fixed before any new run and before the review:
- Scope: the approved scope, AMI Test SDM and AliMeeting Test Far x latencies 30.4 / 1.04 / 0.64 / 0.32 s (8 conditions), every
  card metric of those rows. Installation A = env/nemotron-official-cu13, B = env/nemotron-official-cu12 (the release's two
  pyproject stacks); outputs .artifacts/outputs/nemo-official-<stack>-<channel>-<latency>.
- Procedure (unchanged since 2026-11-28 15:05): the official e2e_diarize_speech.py of NeMo 9b3fd80 with the card's arguments,
  checkpoint 52a4326, plus max_batch_dur=3000 (card default 36000; feature extraction split only, NVIDIA's documented OOM knob),
  chunk_left_context=0 and ignore_overlap=false (stated defaults); the card's batch composition (batch_size=32); scored by the
  official scorer path recipes/nemo_score.py.
- Existing runs are used as they are. The two missing B runs (cu12 SDM 0.64 and 0.32; never started because night_nemo_official.py
  "repeat" runs B only when A is inside the paper tolerance, and A was outside) are run with the same tools/run_nemo_latencies.py
  (recipes/nemotron_trackb_20261130.sh, at a DiCoW step boundary). Track B needs both installations whatever the paper value.
- Reported as they are, with the gap to the paper per row; rows outside the 0.10 tolerance are reported as MISMATCH inside Track B.
  Limitations stated: max_batch_dur 3000 instead of the card's 36000 (bitwise-identical on a 4-meeting subset; full-batch
  equivalence not measurable on this GPU, and the unified-memory route that would test it is BLOCKED); the tables stay deferred.
- An independent fresh-context review decides VERIFIED / NOT VERIFIED; findings never change the numbers.

## Outcome 2026-11-30 21:21 KST: Nemotron Track B VERIFIED by the independent review (audit/trackb-review-nemotron-20261130/VERDICT.json)
Two missing B runs done (cu12 AMI SDM 0.64: DER 13.0801, 21:09-21:12; 0.32: 13.0887, -21:18; one attempt each). The review
(fresh context, CPU, read-only) checked all 16 runs: NeMo 9b3fd80 unmodified in both envs (787 nemo files), script equal to the
commit; checkpoint sha256 867c53f5... = 52a4326; arguments = the card's and its latency table plus max_batch_dur=3000; the full
official sets (16 AMI SDM Array1-01 meetings, 20 AliMeeting Test_Ali_far meetings, the card's references; collar 0, overlap
included, whole recording); every DER recomputed with the official NeMo scorer and independently (max difference 1.2e-13), equal
to score.json, the logs and the 42 filled master cells; RTTMs regenerate byte-identically; one attempt per run. No Critical or
Major finding. Results (DER %, gap to the paper/card, tolerance 0.10):
| condition | A cu13 | B cu12 | paper | Track B row |
|---|---:|---:|---:|---|
| AMI SDM 30.4 s | 11.1104 (-0.030) | 11.1284 (-0.012) | 11.14 | inside |
| AMI SDM 1.04 s | 12.8155 (+0.016) | 12.6974 (-0.103) | 12.80 | MISMATCH (B) |
| AMI SDM 0.64 s | 13.1760 (+0.116) | 13.0801 (+0.020) | 13.06 | MISMATCH (A) |
| AMI SDM 0.32 s | 13.3918 (+0.442) | 13.0887 (+0.139) | 12.95 | MISMATCH (A, B) |
| AliMeeting Far 30.4 s | 10.4732 (+0.003) | 10.4848 (+0.015) | 10.47 | inside |
| AliMeeting Far 1.04 s | 10.8210 (+0.021) | 10.8377 (+0.038) | 10.80 | inside |
| AliMeeting Far 0.64 s | 11.0197 (-0.010) | 11.0386 (+0.009) | 11.03 | MISMATCH (B speaker count 90 % / MAE 0.10 vs 85 % / 0.15) |
| AliMeeting Far 0.32 s | 11.6392 (+0.039) | 11.6281 (+0.028) | 11.60 | inside |
Disclosed (review minors; no number changes):
- NM-1: the registration's limitation understated the max_batch_dur evidence. Full-batch feature equivalence WAS measured for B:
  evidence/inputs/nemotron-full-batch-features-*-{sdm,ali-far}-30.4-cu12.json (2026-11-28) give the card's 36000 features bitwise
  equal to the 3000 features, 16/16 and 20/20; for A the evidence is the 4-meeting subset (4/4 bitwise) and NOTSOFAR-1 SC, where the
  card command and the 3000 runs agree on 160/160 recordings. Not shown: end-to-end card-command DER on AMI / AliMeeting (OOM here).
- NM-2: A and B share 28,816 files by hard link and the same base interpreter (torch, CUDA libraries and nemo are separate).
- NM-3: AliMeeting Far uses channel 0 of the 8-channel array; the card names no channel; no recorded basis.
- NM-4: the A SDM 30.4 run was started outside the registered runner before the 2026-11-28 13:25 stack registration; same arguments,
  later repeats bitwise identical.
- NM-5: tools/reproduce.py nemotron runs B only when A is inside the tolerance, so a clean checkout would not regenerate B for SDM
  0.64 / 0.32; use tools/run_nemo_latencies.py --stack cu12 directly (the Track B runner did).
- NM-6: the deviation list also omits model_path (instead of pretrained_name) and output-only arguments (equivalent).
- NM-7: A and B (different torch/CUDA stacks) are never bitwise equal: corpus DER differs by up to 0.30 points (SDM 0.32), single
  meetings by up to 15.3 points; whether a row falls inside the tolerance depends on the stack for SDM 1.04, SDM 0.64, Ali 0.64.
- NM-8: master_evaluation.csv lacks B for SDM 0.64 / 0.32 until the deferred rebuild.
Status: Track B VERIFIED (official model, memory-forced max_batch_dur=3000; 4 of 8 conditions inside the tolerance in both
installations, 4 MISMATCH). Strict official reproduction: NOT achieved and not achievable on this GPU (the card command needs more
than 16 GB; the unified-memory route BLOCKED). Never counted as Strict PASS or READY.

## Registered 2026-11-30 22:15 KST: PHASE 4 (research-grade finalization), fixed before any of its runs
User directive "PHASE 4 — Research-Grade Baseline Finalization". Strict PASS / BASELINE READY criteria unchanged; Track B never
added to them; the four READY models, their bindings and all Track B results untouched (no edit of tools/results.py,
master_evaluation.py, publish_protocol_audit.py, status_levels.py, acceptance_test.py, reproduce.py, fresh_sample_check.py,
BASELINE_CARDS.md, BASELINES_FROZEN.json, audit/REAUDIT.json). Three separate labels per model: STRICT OFFICIAL REPRODUCTION,
VERIFIED OFFICIAL IMPLEMENTATION (Track B), RESEARCH BENCHMARK READY (input, output and evaluation validity checked for research
use; official execution alone is not enough). Summary file: RESEARCH_BASELINE_STATUS.md.
1. Nemotron research path, fixed on official support, not on scores: installation A, env/nemotron-official-cu13 (the release
   README: "uv sync --extra all --extra cu13  # CUDA 13.x (recommended)", "our supported stack (Python 3.13, PyTorch 2.12, CUDA
   13.2)"); B = cu12 (the documented alternative) as the repeatability check. Command: tools/run_nemo_latencies.py <channel>
   --latencies <L> --stack cu13 (B: --stack cu12, run directly, whatever A scored; reproduce.py is not changed). AliMeeting Far
   input = array channel 0, kept as it is (no official basis: the card names no channel; not chosen by score, no other channel
   run); disclosed as a judgment-dependent input. No repeat of the card's default-batch command.
2. PhaseCoder output validity (official 6M encoder; CPU). Configuration data: synthetic scenes with known directions made for
   this purpose, the official colab demo, and LOCATA dev Task 1/2 (5 recordings). Validation data: LOCATA eval Task 1/2 (26
   recordings), used once after the configuration is fixed (its Track B scores are already known; disclosed). Steps, each from
   the official code / colab / paper only: input amplitude and normalisation, sampling rate and STFT, microphone geometry and
   channel order, class-to-angle mapping, the official decoding of the no-source class, speech-frame selection, temporal
   alignment of truth and frames. A change is adopted only if the official code or demo specifies it (not because it scores
   better) and is fixed on the configuration data. Metrics on speech frames (>= 50 % official VAD): no-source prediction rate
   (also on non-speech frames), source detection precision and recall, localization coverage, conditional MAE and Acc@10 (frames
   with a predicted source and an active truth), overall Acc@10 on all speech frames (no-source = failure). An argmax that
   excludes the no-source class is reported only as a diagnostic, never as overall localization performance. Research approval
   is withheld unless the cause is identified and the held-out outputs are valid; the decision stays with the user. Gemma LoRA
   and the spatial projector (unpublished) remain the full-system blocker.
3. SPATEX research path (released spatex_variable, 85.pt): functional checks only, no paper claim and no repeat of the
   official-generator evaluation: 2-8 microphone inputs, array geometry and target-direction arguments, multichannel output,
   the official pre/post-processing, application to a real multichannel recording with known geometry and direction (public
   LOCATA), inference time, RTF and peak VRAM; GPU work short and under both leases.
4. LS-EEND research path: MISMATCH by metrics.py (10 ms) kept; the official run's 100 ms values reported next to it, never
   chosen. A copy-installed environment (no hard links to the existing ones, built offline from the same locks) runs one
   representative AMI meeting on CPU and is compared with the stored outputs; no full re-evaluation. Input/output interface and
   long-recording processing documented from the code and the existing runs.
5. Benchmark facts for all eight models (checkpoint, repository/commit, environment and command, input format and channels,
   output format, streaming/offline, speaker or window limits, oracle information, latency/RTF, peak VRAM, reproduction status,
   usable scope, limitations) from existing records; tasks are not compared on one metric; any common-dataset protocol is
   registered separately and never mixed with paper reproduction.
6. GPU order: PhaseCoder (CPU), SPATEX checks, LS-EEND / Nemotron paths, benchmark facts, then the DiCoW out-of-scope extras
   (paused at a step boundary while the SPATEX GPU checks run; no running step is killed).

## Outcome 2026-11-30 22:39 KST: PhaseCoder output validity (PHASE 4 item 2; evidence/inputs/phasecoder-validity-20261130.json)
Configuration fixed on synthetic scenes, the colab demo and LOCATA dev (frozen 22:36:25, runner checksum recorded), then one run
on LOCATA eval. Causes of the no-source collapse:
- C1, input length (fix adopted, official basis): Track B fed 4352 samples per inference (the colab formula, colab:192), which the
  official STFT (utils.py:41-46) turns into 35 frames; the paper (33 STFT frames = 250 ms; non-overlapping 250 ms segments) and
  model_hparams.py:30,45 (num_frames = 33) specify 33 frames = 4000 samples, as does the colab's own comment. The official demo
  run as written (35 frames, -3 dBFS) prints "No source detected" for 10/10 seeds; its first 4000 samples detect 10/10. The
  official material conflicts (colab formula vs paper/hparams); 33 frames adopted on the paper/hparams basis; authors to confirm.
  Consequence for Track B: the VERIFIED Track B result stays as registered but used 35-frame inputs; this is disclosed with it.
- C2, input level (no official fix): nothing in the official chain normalises the waveform; on synthetic 8-mic speech at 33
  frames the no-source share is 98 % at -58 dBFS, 17 % at -46, 0 % from -34 to -16 dBFS; LOCATA speech frames sit at about -55
  (dev) / -54 (eval) dBFS median, so the model mostly answers no-source.
- Ruled out: sampling rate, geometry units/frame/channel order, the signed class-to-angle grid (0-1.6 deg on known directions),
  the official decoding (argmax over all 38 classes, class 37 = no direction), VAD rule and timing.
Held-out LOCATA eval, adopted configuration (33 frames, no gain, official 38-way decoding, signed grid): no-source 85.2 % of
speech frames, precision 100 %, recall = coverage 14.8 %, conditional MAE 5.5 deg / Acc@10 85.3 % (n = 68), overall Acc@10 12.6 %.
(Track B configuration: no-source 97.8 %, coverage 2.2 %, overall Acc@10 1.5 %.) Diagnostics only, NOT a configuration (a gain
is not in the official pipeline, and these were run on the validation set after the freeze, so adopting any gain later would be
post hoc): +20 dB gives no-source 8.9 %, coverage 91.1 %, conditional 6.3 deg / 80.4 %, overall Acc@10 73.2 %; +30 dB 0.7 % /
99.3 % / 6.5 deg / 80.9 % / 80.4 %. The 37-way argmax is a diagnostic only.
Decision: PhaseCoder is NOT research benchmark ready at native input levels (85 % of speech frames unlocalised). Its direction
outputs are valid only for 250 ms / 16 kHz inputs at roughly -46 to -16 dBFS speech level with good SNR; any level normalisation
would be a user-side preprocessing choice that needs the user's decision and its own registration before use. The validity
thresholds the investigator declared (no-source <= 20 %, precision >= 90 %, conditional Acc@10 >= 70 %, MAE <= 12 deg) were set
by the investigator before the eval run, not in this protocol; they are reported, not binding. Task 2 (several speakers):
conditional Acc@10 about 70-80 % against 94-98 % for Task 1.

## Registered 2026-11-30 23:03 KST: PHASE 5 ("Complete All Eight Baselines"), fixed before any of its runs
Strict PASS / BASELINE READY criteria unchanged; the four READY models and all Track B results untouched; three separate labels
per model (STRICT OFFICIAL REPRODUCTION, VERIFIED OFFICIAL IMPLEMENTATION, RESEARCH BENCHMARK READY), never added together.
1. PhaseCoder Track B correction (record kept, not deleted): the VERIFIED Track B result (2026-11-30 12:0x; colab grid 155.4 deg,
   post-hoc signed grid 12.0 deg / 59.6 %) verifies the execution, as registered, of the unmodified official encoder with the
   colab-formula input of 4352 samples = 35 STFT frames. The paper and model_hparams.py specify 33 frames (4000 samples). It is
   therefore NOT a validation of the adopted 33-frame implementation and is not cited as one; it stays labelled "35-frame input".
2. PhaseCoder official input scale: search the official code, colab, paper (data generation, source/RIR/noise scaling, SNR rules,
   STFT magnitude handling, no-source class training) and related official Google DeepMind material for an input-scaling rule. If
   one is found, it is registered here before use.
3. PhaseCoder research preprocessing (only if no official rule is found; a separate research condition, never the paper
   reproduction; the official encoder unmodified): one gain common to all microphones (inter-channel level and phase kept);
   causal (computed from past samples only, so usable in streaming; no whole-recording normalisation); a maximum gain cap;
   clipping and noise-amplification checks. Its form and parameters are fixed on synthetic scenes and LOCATA dev only, frozen in a
   timestamped file before any holdout use, without searching for paper scores. The earlier LOCATA eval Task 1/2 +20/+30 dB
   results stay diagnostics; LOCATA eval Task 1/2 is not a holdout for this condition.
   Holdout: LOCATA eval Tasks 3-6 with the benchmark2 array (never used to set any input level; earlier diagnostic exposure of
   some recordings with other model variants is disclosed), Tasks 3 and 5 (one moving talker) for the criteria, Tasks 4 and 6
   (several talkers) for the multi-talker characteristics; plus a fresh synthetic holdout whose generator settings are fixed
   before it is generated. If no unused recording remains, independent generalisation is recorded as not verifiable.
   Research criteria for the 6M encoder, fixed now, before the holdout (single active talker, speech frames >= 50 % VAD):
   detection recall (= localization coverage) >= 0.80; detection precision >= 0.90; false-alarm rate on frames without speech
   <= 0.10; conditional MAE <= 12 deg and conditional Acc@10 >= 0.70; overall Acc@10 on all speech frames (no-source = failure)
   >= 0.60; no clipped samples after the gain. Also reported: no-source rate, level sensitivity, multi-talker and overlap
   behaviour. Approval needs all criteria on the holdout and an independent fresh-context review; multi-talker use is approved only
   if the criteria also hold there. The unpublished 1.5M checkpoint and the Gemma-based full system stay BLOCKED.
4. SPATEX: finish the functional checks (warm-up and CUDA synchronisation in timings; compute vs microphone count; memory vs
   length; moving-talker and overlap constraints; whether any public multichannel corpus has a target reference image); the
   quantitative result stays the VERIFIED Track B on official-generator scenes (not regenerated); no Strict claim.
5. Nemotron final path: streaming settings per latency (chunk, right context = look-ahead, cache), algorithmic vs compute latency
   (one single-stream GPU timing per latency on one AMI meeting, cu13, under both leases; nothing scored or recorded as a
   result), maximum speakers, the memory the card's default command needs per condition (for a possible larger GPU, presented to
   the user; no other machine or paid service without approval; no repeat of the OOM runs).
6. GPU order: SPATEX checks, Nemotron single-stream timing, then the DiCoW extras resume (the boundary waits for GPU_DONE, now
   created by the coordinator when both are done).

## Outcome 2026-11-30 23:31 KST: SPATEX research checks (evidence/inputs/spatex-research-20261130.json) and one registered follow-up
Interface (official pact.inference.extract / pact.infer): 8 kHz only, 2-8 microphones (1, 9, 12 rejected), channel order = mic_xyz
rows, metres in any frame (centred by the model; rotation matters because the azimuth is read in that frame), one fixed oracle
azimuth per call (from +y toward +x, whole degrees, no elevation), output = reverberant target image at every input channel at
input scale; offline only (non-causal attention, centred STFT), memory ~ M * T^2 (16 GB GPU: about 6 s per call at 8 mics, 10 s at
4). Official-generator scenes, 2-8 mics (42 scenes fixed by name): shapes kept, no NaN/Inf, level within about 1 dB of the
reference, phase cues kept; one 2-mic sparse scene extracts the wrong talker. Speed (GPU, warm, synchronised, median): 6 s input
0.23 / 0.46 / 0.71 / 0.94 s for 2 / 4 / 6 / 8 mics (RTF 0.04-0.16), peak allocated 2.1-6.8 GB. Real recordings (LOCATA dev Task
1/2, NAO head array, mics 1-8, 3-D, about 11 cm): runs, but direction conditioning is unreliable: 3 of 6 target cases extracted
(target within 3 dB, interferer about -19 to -24 dB), 2 single-source targets removed (-30 / -37 dB), output depends on the
coordinate frame (14-24 dB); the head array is outside the trained family (horizontal linear / square-grid, 2.5-8 cm). No local
real corpus has a per-microphone target image; separation quality stays the Track B result.
Follow-up registered now, before any download or run (closes the gap "no real recording from an array of the trained family"):
LOCATA dev Task 1/2 recordings of the DICIT array (a horizontal linear array) are fetched read-only from the official Zenodo
record 3630471 (dev.zip members of task1/task2 dicit only). Microphone subset fixed from the official geometry before any audio is
processed: 8 microphones of the horizontal line forming a uniform spacing inside 2.5-8 cm (else the closest uniform horizontal
subset; reported). Same measurements as the NAO test (least-squares projection on the dry loudspeaker signals: target change,
interferer change, target-to-interferer in -> out; steering sweep; frame-rotation control), CPU only. Cases with an implausible
dry-source alignment lag (outside the propagation range given the official positions) are excluded by that data check before
SPATEX outputs are examined. Functional criterion for real-data research use, fixed now: in at least 80 % of target cases the
target changes by >= -3 dB and, where interferers are present, they are suppressed by >= 10 dB. Real-data separation quality
remains unmeasured (no reference image).

## Outcome 2026-12-01 00:21 KST: PhaseCoder research condition VERIFIED by the independent review (audit/phasecoder-research-review-20261130/VERDICT.json)
Official input-scale search (item 2): no rule in the official code, colab, README, repository history, paper (v1/v2) or talk; the
waveform goes straight to a linear-magnitude STFT. Research condition (item 3), frozen 2026-11-30 23:21:25 (runner 4b413cf0):
official 6M encoder unmodified, 4000-sample (33-frame) inputs, official 38-way decoding on the signed grid, plus one causal gain
common to all microphones: level = max(loudest frame of the past 2 s, quietest frame of the past 10 s + 30 dB), gain = -22 dBFS -
level, limited to -20...+20 dB, 0 dB on the first frame. Holdout (LOCATA eval Tasks 3+5, benchmark2, 844 speech / 374 non-speech
frames; read only after the freeze): recall 90.76 %, precision 98.71 %, false alarms 2.67 %, conditional MAE 7.43 deg,
conditional Acc@10 80.94 %, overall Acc@10 73.46 %, 0 clipped: all seven criteria PASS pooled and per task (Task 3 recall 80.77 %,
2 frames above the bar). Without the gain: recall 40.05 %, overall 35.31 % (FAIL). Synthetic holdout (54 streams, unseen speakers,
rooms, 4-8-mic arrays): PASS. Tasks 4+6 (several talkers, nearest talker): recall 94.4 %, overall Acc@10 69.2 %; one direction per
frame only. The review recomputed every number (<= 1e-7), confirmed the freeze order, the causality (300 perturbations), the
coverage (all 20 Task 3-6 recordings) and found no Critical or Major finding; the cap of 20 dB was set by the dev clipping rule and
is not a leak (the earlier eval diagnostic favoured +30 dB).
Label: RESEARCH BENCHMARK READY for single-talker azimuth localization with the official 6M encoder and this frozen causal gain
(a research condition: not the paper reproduction, not Track B). Limitations that go with it (review PR-1...PR-7): on LOCATA the
gain sits at its 20 dB cap (Task 3 = a plain +20 dB boost); valid only in a narrow level window (inputs 10 dB louder clip, 10 dB
quieter drop recall to 72.9 %); 5 of 10 criteria recordings miss at least one criterion individually; SNR 10 dB fails (overall
48.3 %); the synthetic holdout is in-distribution; one array, one room, one campaign; the angle grid is inferred from the paper and
the 33-frame input conflicts with the colab formula; one direction per frame (multi-talker: approved only as "nearest talker" on
frames, never as localizing all talkers); latency 250 ms block. The 1.5M checkpoint and the Gemma-based system stay BLOCKED.

## Outcome 2026-12-01 00:34 KST: SPATEX DICIT real-recording follow-up: criterion FAILED (evidence/inputs/spatex-research-dicit-20261130.json)
60 LOCATA dev Task 1/2 DICIT members fetched read-only (CRC-32 checked; .artifacts/data/locata-dicit-dev/). The 13-microphone
horizontal line is nested, so no 8-microphone uniform subset exists; the subset fixed from the official geometry before any audio
(23:36:25) was microphones 5, 6, 7, 9, 10 (uniform 4 cm, 16 cm aperture). Lag check before any output: no exclusion. Result
(official extract, CPU): 4 of 8 target cases meet "target >= -3 dB and interferers suppressed >= 10 dB" (50 % < 80 %): FAIL
(without the oddly aligned task2/recording3: 2 of 5). Failures: two single loudspeakers attenuated (-11.8 dB) or removed (-25.6 dB
at every steering angle), two neighbouring talkers 16-18 deg apart confused, frame-rotation dependence up to 25 dB; target level
differences between channels not kept (4.1-5.3 dB). Deviations disclosed: 5 instead of 8 microphones (none uniform), sources 5-12
deg above the array plane, 30 deg sweep grid fixed before running.
Label: SPATEX is NOT research benchmark ready for real multichannel recordings. Its validated research scope is simulated scenes of
the official generator family (horizontal linear / planar arrays, static talkers in the array plane, oracle azimuth, 8 kHz, 2-8
mics, offline, <= 6-10 s per call on 16 GB), with quality as measured by the VERIFIED Track B.

## Registered 2026-12-01 00:38 KST: SPATEX on measured real room impulse responses (MIRD), before any download or run
Gap: no real recording with a per-microphone target reference exists locally, and the two LOCATA arrays are outside the trained
family or nested. The Multi-Channel Impulse Response Database (MIRD; Hadad, Heese, Vary, Gannot, IWAENC 2014; public download from
RWTH IKS, https://www.iks.rwth-aachen.de/forschung/tools-downloads/databases/multi-channel-impulse-response-database/) gives
measured RIRs of an 8-microphone horizontal linear array, sources in 15 deg steps from -90 to 90 deg at 1 m and 2 m, RT60 160 /
360 / 610 ms. Fixed now:
- Data: the three uniform 8-8-8-8-8-8-8 cm archives (RT60 160, 360, 610 ms), fetched read-only with SHA-256 recorded, into the new
  folder .artifacts/data/mird/. The angle convention (sign of MIRD angles vs microphone index) is checked on the direct-path delays
  of the RIRs before any SPATEX run; array on the x-axis, broadside = +y, SPATEX azimuth from +y toward +x.
- Scenes (generated before inference, fixed seed, settings written first): LibriSpeech test-clean speech (the local verified copy,
  speakers drawn by the seed), RIRs resampled to 8 kHz, one target + two interferers at distinct MIRD positions >= 15 deg apart
  (the training rule), SIR uniform -5...5 dB, no added noise, 2 s segments; 40 scenes per RT60 x distance (240 in all). Reference
  = the target convolved with its RIR at every microphone (the target image), as in the official generator.
- Model and metric: official pact.inference.extract with the released spatex_variable checkpoint, unmodified; the official metric
  code of the repository (reference SI-SNRi, dILD / dIPD / dITD). CPU.
- Criterion for "research use on measured-RIR linear-array scenes", fixed now: mean reference SI-SNRi >= 10 dB over the 240 scenes
  and wrong-talker rate (reference SI-SNRi < 0 dB) <= 10 %; reported per RT60 and distance. This is semi-real (measured RIRs,
  convolutive mixing), not a live recording, and never the paper's sets or a Strict result.
- PhaseCoder secondary (characteristic only, approval unchanged): the frozen research condition on single sources from the same
  RIRs (16 kHz, LibriSpeech), azimuth error folded for the linear-array front/back mirror, level sensitivity; reported, not scored
  against the criteria.

## Outcome 2026-12-01 01:50 KST: SPATEX on measured MIRD RIRs: criterion PASSED (evidence/inputs/spatex-mird-20261201.json)
Three uniform 8 cm MIRD archives fetched read-only (sizes and SHA-256 recorded). Angle convention checked on direct-path delays
before any run (00:49:19; SPATEX azimuth = -(MIRD angle) mod 360, slope r = 0.9999). Settings written first (seed 20261201), 240
scenes generated with the official generator's mixing code (1 target + 2 interferers, SIR -5...5 dB, no noise, 2 s, 8 kHz).
Official extract and official metric code: mean reference SI-SNRi 15.41 dB (median 16.55), wrong-talker rate 3.3 % (8 of 240):
PASS (>= 10 dB, <= 10 %). Per RT60 x distance 14.67-16.65 dB, 0-7.5 % wrong talker; by separation to the nearest interferer 15 deg
10.8 dB / 12.5 %, 30 deg 16.9 / 0, 45 deg 16.0 / 0, >= 60 deg 17.7 / 0; broadside 16.7 dB / 0 %, endfire 13.5 dB / 8.2 %; all 8
failures are endfire targets with an interferer 15 deg away. dILD 0.67-0.98 dB (larger than on simulated scenes). Not tested:
other MIRD spacings. Disclosed: MAT mic_factors not applied; 13-16 ms measurement delay in the RIRs; 1 m is outside the 1.5-3 m
training range. Label: research use supported on measured-RIR linear-array convolutive scenes (8 mics, 8 cm, oracle azimuth, static
talkers, no noise, 2 s, offline); NOT extended to live recordings (LOCATA NAO 3/6 and DICIT 4/8 failures stand).
PhaseCoder secondary (characteristic only, frozen condition unchanged, front/back folded): native without gain recall 86.4 %,
conditional MAE 10.4 deg / Acc@10 69.5 %, overall 60.1 %; with the frozen gain recall 94.5 %, conditional 11.0 deg / 67.3 %, overall
63.6 %, but 6,707 samples with |y| >= 1 (peak 1.93) at native level: the causal gain, raised during digital silence, clips at speech
onsets (mostly 1 m sources); +10 dB: 280,945. Latency per 250 ms frame 13.6 ms (gain 0.10 ms). Recorded as a limitation of the
research condition (clipping at onsets after silence on noise-free input); no setting changed after this result.

## Outcome 2026-12-01 02:39 KST: PHASE 6 LS-EEND official-evidence search (research_baseline/deep-search-20261201/lseend.json)
Blocker (a), which DER Table VII reports, resolved in favour of the registered evaluator: FS-EEND commits 805ab3c / 8969648
(2023-10-26) renamed the test-step value "test/DER" to "test/preliminary_DER" between the first author's two issue-#5 comments
("test-step DER monitors convergence; the final DER is metrics.py"); metrics.py's decision logic and 10 ms reference labels never
changed (2023-09-25 to 2025-11-17); the committed .pyc files show the released code is the authors' 2025-02 working tree, whose
output path is test_step -> gen_h5_output -> metrics.py; the frame counter descends line by line from hitachi EEND's training
monitor, whose "final DER" was md-eval on RTTMs (metrics.py is its torch port). No official source points to the 100 ms value.
MISMATCH 21.213 / 21.568 stands; no rescoring. Still open: (b) 16 -> 8 kHz conversion (UNKNOWN), (c) max_speakers 4 / 5 / 8 (three
official statements, none tied to Table VII), (d) the authors' reference files (PARTIAL), (e) training settings (ami.ckpt holds no
hparams; the release YAML cannot produce "281_285_avg"). No experiment to register; Strict needs the authors' answers (three
questions drafted in the JSON).

## Outcome 2026-12-01 02:43 KST: PHASE 6 SPATEX and PhaseCoder official-evidence searches (research_baseline/deep-search-20261201/)
SPATEX (spatex.json): repository, history (7 commits, no LFS, data/ and *.wav ignored), arXiv v1 source, HF, Zenodo, author pages:
no scene manifest, seed or test-set archive. The per-scene CSVs identify scenes only by index and microphone count. The recovered
rule (seed = 42 + index) matches the authors' 3_var_match counts 500/500 (chance about 1e-422) and every published field of the
fixed and matched demos; the README default seed matches 73/500 (chance). Identity stays unprovable without the authors' files
(rule unpublished; equal at most up to PCM16 rounding). Existing recovered-seed runs (2026-11-28, evidence/inputs/
spatex-golden-comparison.json) give SI-SNRi 12.906 / 14.231 against the authors' CSV means 12.903 / 14.233 (paper 12.9 / 14.23);
that agreement is not identity evidence. Strict-capable only with the user's decision on CE1 (scene-identity amendment, post hoc) or
the authors' meta files (CE3, not sent). 2-8 unmatched (coordinates), 9-10 mic sets (no rule) and all 97.pt rows: not recoverable.
No approved scope is registered for SPATEX.
PhaseCoder (phasecoder.json): nothing new settles a Strict blocker; all 7 conditions stay BLOCKED. Strengthened (OFFICIAL PARTIAL):
N1 the colab formula counts frames without edge padding while utils.py's jax.scipy.signal.stft pads, and the paper's "250 ms
snippets" fit 4000 samples only; N2 the paper's QA strings follow the endpoint-inclusive Appendix B grids (distance and elevation
lists match exactly; azimuth 090 / 180 are not on the colab grid); N10 SPHERE (arXiv 2611.00402, same first author) scales PCM16 by
1/32768 with no level normalisation. The 1.5M checkpoint and the Gemma adapter / projector are unavailable in every channel checked.

## Outcome 2026-12-01 02:49 KST: PHASE 6 Nemotron Strict analysis (research_baseline/deep-search-20261201/nemotron.json)
Memory of the card command (max_batch_dur 36000), AMI SDM: model 0.185 GiB, padded audio batch 2.834, targets 0.071, and at the
first sub-batch's torch.stft (12 meetings): pre-emphasis mask 0.531, pre-emphasised copy 2.126, centre-padded copy 2.126,
windowed frames 6.803, complex output 6.829 = 21.51 GiB (AliMeeting 21.11); this matches the measured 21.444 and the OOM line.
Correction of earlier wording (PROTOCOL.md sections "Nemotron max_batch_dur (memory-forced) equivalence" and the 11-28 memory
notes): the 6.80 GiB request is the windowed-frames tensor and the second large tensor the 6.83 GiB complex output; "15.2 GiB"
is out of date. NeMo's oom_safe_feature_extraction pre-splits by duration only and catches no OOM; no official option lowers
this peak while keeping features identical (expandable_segments saves about 0.23 GiB). Equivalence: nothing after features
reads max_batch_dur; same-stack repeats bitwise; cu12 card features = 3000 features bitwise on the full conditions (unified
memory); cu13 not measurable here without relaxing a guard (CPU FFT differs; cuFFT and cuBLAS guarantee bitwise results only per
plan, version and GPU model). The four MISMATCH rows: card table and command byte-identical in all 21 card revisions with
results; no official evaluation detail differs from our runs; the spread across three stacks (A, B, the earlier torch 2.8.0
runs) is 0.32 / 0.17 / 0.48 / 0.50 DER points on AMI SDM (30.4 / 1.04 / 0.64 / 0.32 s), driven by one or two meetings (up to 15.3
points per meeting), and the card values lie inside that range; AliMeeting Far spread <= 0.03; the AliMeeting 0.64 speaker-count
row is one recording (R8008_M8014, a fourth stream peaking at 0.527 in A, 0.426 in B). Hardware for the literal command: about
21.9-22.5 GiB visible to PyTorch (a board showing >= 23.5 GiB, e.g. RTX 3090/4090 class; not ECC 24 GB boards showing about
22 GiB; 32 GB not required). Conclusion: Strict READY is not attainable on this machine, and on any other GPU the low-latency
AMI SDM rows become new numerical draws (both installations inside on all 8 conditions estimated at about 1e-5 under a simple
resampling model); not attainable without a scope or tolerance change, which is not made. Proposed E1 (cu13 tail-shape
features, diagnostic) and E2 (other GPU, user approval) are not run.

## Registered 2026-12-01 03:01 KST: SPATEX Strict attempt on recovered-rule scenes (user decision: CE1, POST HOC) and its approved scope
User decision (question answered 2026-12-01): adopt the recovered scene rule (seed = 42 + index) for 1_4ch_fixed and 3_var_match
as the authors' scenes "equal at most up to PCM16 rounding; rule recovered, not published; post hoc (recovered-seed runs had
already been compared with the authors' per-scene CSVs on 2026-11-28)". Entered in this protocol; the label stays with every
result. Approved scope for SPATEX (released 85.pt only): 4ch fixed; 2-8 matched; 4ch fixed with absolute DOA cue error 5, 10, 15
deg (5 conditions, every published metric of those master rows). Not in scope (not recoverable): 2-8 unmatched, 9-10 matched /
unmatched, every 97.pt row.
Scene identity (score-independent, all required BEFORE any evaluation; spec research_baseline/deep-search-20261201/spatex.json
CE1): unmodified official tree 9d0cd2d5 with only dataset._compose_sample_seed replaced by (base, epoch, index) -> base + index
(epoch 0 asserted); builder command README@9d0cd2d5:39-42 for 1_4ch_fixed and 3_var_match, --segments 2 --num_samples 500
--n_workers 0, env/spatex (py3.8.20, torch 2.4.1+cpu), thread settings recorded, per-file SHA-256 manifest; (i) per-scene meta
equal on every field to .artifacts/outputs/spatex-strict-search-20261201 metadata/py38-torch241/recovered/seg_2s jsonl; (ii)
n_valid_mics 500/500 against pact_full/3_var_match.csv; (iii) seg_6s demo indices rebuilt the same way within +-1 LSB of the
authors' published demo WAV PCM; (iv) a thread control reporting the count of +-1 LSB differences. Any failure: stop, no
evaluation.
Evaluation (only after identity passes): the official CUDA path (src.training.run_testsets --use_cuda --gpu_ids 0, release
eval_batch_size 8, AMP float16 as released, --paper_metrics) and the official DOA scripts as in this protocol's SPATEX sections
(eval_doa_preservation for DOA drift / Pres@5 with the SRP-PHAT label cache; Figure 2 offsets; eval_doa_mismatch for the +-5,
+-10, +-15 deg cue errors, signed offsets averaged per main.tex:590), in installation A (env/spatex-gpu) and installation B (a new
copy-installed GPU environment from the same lock, no hard links, built offline). Gated metrics and tolerances are the registered
ones (tools/results.py registered_tolerance: reference SI-SNRi, reference SNRi, Figure-2 SI-SNRi, DOA drift 0.10; STOI 0.01);
the other metrics are reported. Strict PASS of a condition needs A and B inside on every gated metric; the verdict code is changed
only after every scope condition passes, and then through the usual approval round (auditor, fresh sample, freeze, acceptance).

## Registered 2026-12-01 03:02 KST: LS-EEND third official max_speakers reading (8), before any run
User instruction (2026-12-01): no author contact; reproduce as far as possible with the official code, model and evaluator, on the
paper's stated facts. Three official readings of the inference speaker bound exist (deep-search-20261201/lseend.json): 4 (release
YAML, v2 ablation), 5 (tex:330 rule on the AMI adaptation set; control already run: 21.030 / 21.760), 8 ("the maximum number of
speakers is arbitrarily set to 8 in this work", v1:1239 / v2:1414; also tex:330 under the author's FS-EEND reading of "training
set" as the simulated pre-training set, Sim 1-8). The 8 reading is run now with recipes/lseend_speaker_bound_eval.py (the 5
control's code path, bound as a parameter), env/lseend, CPU, AMI eval (test) and dev, scored with metrics.py (collar 0, threshold
0.5, median 1, 10 ms reference). All three readings are reported together. Because 4 and 5 are already known, adopting 8 (or any
reading) for Strict would be a post-hoc decision that needs the user's approval and an independent installation (B) run; this
registration adopts nothing.

## Outcome 2026-12-01 13:47 KST: SPATEX Strict attempt measured (evidence/inputs/spatex-strict-20261201.json); LS-EEND max_speakers 8
(The coordinator session was interrupted by an expired login from about 03:30 to 13:46; the GPU work had finished at 04:12 and
the DiCoW extras queue ran to its end at 12:26 with no failed step. The SPATEX record was written by its collect script at 13:47.)
SPATEX scene identity (i)-(iii) passed before any evaluation (4,002 files; per-scene meta equal on every field; 3_var_match
microphone counts 500/500 against the authors' CSV; demo published fields and coordinates equal). Installation B
(env/spatex-gpu-b): copy-installed, 0 shared inodes with A. Official CUDA evaluator and eval_doa_preservation, A = B on every
value. Gated metrics (registered tolerances), A / B against the paper:
4ch fixed: reference SI-SNRi 12.8978 (12.9), Figure-2 SI-SNRi 12.9057 (12.8984), DOA drift 2.1672 (2.1661): inside.
2-8 matched: reference SI-SNRi 14.2311 (14.23), reference SNRi 14.8144 (14.81), STOI 0.891005 (0.891), DOA drift 2.8700
(2.871): inside. Cue error 5 / 10 / 15 deg: SI-SNRi 12.0665 / 9.1098 / 4.6937 (12.0742 / 9.1193 / 4.6999), DOA drift 2.3222 /
3.1495 / 4.8866 (2.3224 / 3.1467 / 4.8868): inside. Reported, no registered tolerance: dIPD 0.6162 / 0.6145 (0.614 / 0.615), dITD
5.29 / 6.26 (5.0 / 6.0; the documented GCC-PHAT near-tie effect), dILD 0.1651 (0.165), PESQ 3.4116 (3.41), Pres@5 90.8 (90.4).
Amendment (registered now, official basis, independent of scores): the registration named eval_doa_mismatch for the cue-error
SI-SNRi. On the released 85.pt it stops before any inference (KeyError in _best_checkpoint, eval_doa_mismatch.py:53: it always
selects "best" from val_metrics, which is empty in the released checkpoint), so it cannot produce a number; the official
docs/DATA_AND_METRICS.md@9d0cd2d5 gives eval_doa_preservation with --offsets -15 -10 -5 0 5 10 15 on 1_4ch_fixed as the cue-error
command (the route of tools/spatex_figure2.py already used for the registered DOA drift runs). The cue-error SI-SNRi is therefore
taken from those eval_doa_preservation runs. No alternative existed that could produce a different value, so there is no
selection by score; disclosed and put to the independent audit.
Other deviations (record "deviations"): thread control 1 vs 4 threads; run_testsets --n_workers 0 (loaders only); first A
DOA group lost 5 runs to CUDA OOM at start-up with 4 parallel processes, re-run unchanged with 2 parallel.
LS-EEND max_speakers 8 (third official reading, CPU, A): AMI eval 20.6316 (paper 20.76, -0.128), dev 22.4274 (paper 20.97,
+1.457): outside. All three official readings fail (4: 21.213 / 21.568; 5: 21.030 / 21.760; 8: 20.632 / 22.427). Nothing adopted;
LS-EEND stays MISMATCH. (The first dev attempt failed on the partly restored /dev/shm AMI dev folder; relinked to its verified
disk copy, evidence/inputs/shm-relink-after-reboot-20261201.json, and re-run.)

## Outcome 2026-12-01 14:08 KST: SPATEX Strict attempt: independent audit NOT VERIFIED; user decision: criteria kept, READY withheld
Audit (audit/reaudit-spatex/VERDICT.json): all 13 gated values recomputed (A = B, all inside); no Critical; Major SPX-M1 (the
cue-error command amendment was written after the values were known and needs a decision), SPX-M2 (the existing verdict code
requires every metric row of a PASS condition to carry a registered tolerance and be inside it: publish_protocol_audit.py:924-926,
master_evaluation.py:189-190; 4ch fixed and 2-8 matched contain dIPD, dITD, dILD, PESQ and Pres@5 rows with no registered
tolerance, the only 14 such rows in the master table), SPX-M3 (the label "equal up to PCM16 rounding" overstates: the +-1 LSB
comparison covers only the two 6-s demo scenes; 4ch fixed at 2 s has no per-scene author datum; source utterance, offset, RIR and
target of the evaluated scenes are implied by same code + seed, not compared), SPX-M4 (post-hoc decisions not in the registers).
User decision (2026-12-01, question answered): keep the Strict criteria; no tolerance is added after the results and the scope is
not narrowed; SPATEX is NOT BASELINE READY. Status: 4ch fixed and 2-8 matched cannot be Strict PASS under the existing criteria
(rows without a registered tolerance; dITD 5.29 / 6.26 against 5.0 / 6.0); the three cue-error conditions stay unconfirmed (the
command amendment is not adopted). No verdict code, register or scope was changed; the sandbox patch is not applied. The measured
values stay recorded as the strongest evidence, labelled per the audit's required_label_text: scenes consistent with every published
author datum, not shown to be the authors' scenes; recovered rule, post hoc.

- 2026-12-01 (correction, re-audit D1-m1): the 19:52 block "Nemotron retry after the reboot" names the DiCoW step interrupted by the
  reboot as "Libri2Mix clean DiariZen decode b"; it was Libri2Mix both DiariZen decode b (first attempt stopped at 35 % with no
  result; the second attempt, from scratch, is the measurement). No value is affected. DiCoW binding re-bound 14:30 after the 8
  out-of-scope conditions became PASS on the unchanged verdict code (audit/reaudit-dicow-20261201/VERDICT.json); card updated
  (16 Strict PASS, 35 of 149); freeze and acceptance follow.

## Registered 2026-12-02 01:42 KST: SPATEX on the authors' released test sets (before any inference on them)
New official asset (user directive "FINAL AUTONOMOUS BASELINE REPRODUCTION DIRECTIVE", 2026-12-02; author e-mail quoted there):
the authors released all seven evaluation sets, HF dataset Heiheihaha17/SPATEX-testsets @ e644e8496c99e74b259bc01e1f098553ae0d0ef9
(CC BY 4.0). Downloaded by recipes/spatex_official_download_20261202.sh to .artifacts/data/spatex-official-testsets-e644e84/
(7 archives, LFS sha256 verified against the hub tree listing; 14,007 extracted files listed in files.sha256, sha256 of that list
1f223bd2...; 3,500 scenes, 10,500 WAVs, all 8 kHz PCM_16, mixture/target 16,000 frames, enrollment 24,000 frames;
wav_format_summary.json). Microphone counts: 1_4ch_fixed 4; 3_var_match and 4_var_unmatch 2-8 (58/73/75/60/76/84/74 scenes);
9ch_* 9; 10ch_* 10.
Fact found before any inference (no score involved): the CE1 recovered scenes of 2026-12-01 equal the released WAVs up to PCM16
rounding: 1_4ch_fixed and 3_var_match, 1,500 files each, 500 sample-identical (max |diff| 0) and 1,000 with max |diff| 1 LSB; none
byte-identical (header); per-scene meta differ only in keys the release omits (dataset_epoch, sample_seed, source_azimuths_deg).
Evaluation (new inference, both installations A = env/spatex-gpu, B = env/spatex-gpu-b, official tree 9d0cd2d5 clean, released
85.pt sha256 99d87335...), script recipes/spatex_official_20261202_gpu.sh, outputs .artifacts/outputs/spatex-official-20261202:
1. README command, unchanged: python -m src.training.run_testsets spatex_variable --testset_root <released root> --segment seg_2s
   --subsets 1_4ch_fixed 3_var_match 4_var_unmatch --checkpoint 85.pt --paper_metrics --use_cuda --gpu_ids 0 (+ --n_workers 0,
   loaders only; + --detailed --detailed_out_root, the documented per-scene export; aggregates unaffected).
2. 9- and 10-microphone sets: the release gives no command for them (README: the bundled generator "does not generate the
   separate 9-10 microphone subsets"). run_testsets passes the config's test_data.max_n_mics (8) to the loader, which would SLICE
   9/10-channel scenes to their first 8 channels (dataset.py:685-697). Choice, fixed now on code evidence only: the loader's
   documented default budget, the subset's own meta.json max_n_mics (dataset.py:581-583: "Defaults to the max_n_mics recorded in
   the subset's meta.json"), i.e. 9 for 9ch_*, 10 for 10ch_*. Implemented without touching tracked files: experiment folders
   experiments/spatex_variable_budget9 and _budget10 (untracked, like the README's experiments/spatex_variable), each = the
   released config with only test_data.max_n_mics changed + a byte copy of 85.pt; same run_testsets command otherwise. The network
   is channel-count agnostic (network_TACDeFTAN2.py:360-440: b, m, n = input.size(); every per-channel op is masked; geometry
   embedding is per-microphone MLP), so max_n_mics only sets padding. Deviation from a README command: none exists for 9-10.
3. eval_doa_preservation (official, docs/DATA_AND_METRICS.md): SRP-PHAT label cache built on CPU per installation and subset
   (--build_label_cache, tools/spatex_figure2.py arguments), then offset 0 on all 7 subsets and offsets -15 -10 -5 5 10 15 on
   1_4ch_fixed; --max_n_mics = the subset's meta value (9/10 for those sets, default 8 otherwise); --batch_size 2 --n_workers 0;
   explicit --pretrain_path to the released 85.pt; at most 2 parallel processes (4 caused CUDA OOM on 2026-12-01).
Metric mapping (paper Table 1/2/3, Figure 2): "4ch fixed" = 1_4ch_fixed; "2-8 matched/unmatched" = 3_var_match / 4_var_unmatch;
"9-10 matched/unmatched" = the 1,000 scenes of 9ch_* + 10ch_* pooled (equal sizes, so the mean of the two subset means);
SI-SNRi/SNRi = reference_* columns; dIPD/dITD/dILD/PESQ/STOI from run_testsets --paper_metrics; DOA drift and Pres@5 from
eval_doa_preservation offset 0; Figure 2 cue error m = mean of offsets -m and +m (documented in DATA_AND_METRICS.md).
Verdicts: the Strict criteria, tolerances and verdict code are unchanged (user, 2026-12-01 and 2026-12-02). These runs are first
reported under the new, separate PAPER-FAITHFUL track (directive section 2.B), with per-metric paper differences; whether any
condition can become Strict PASS is decided afterwards under the unchanged rules (rows without a registered tolerance cannot pass;
nothing is adopted retroactively).
- 2026-12-02 01:45 amendment (environment only, before any inference; no score known): torchaudio 2.8's ffmpeg backend in
  env/spatex-gpu(-b) cannot open the 9-channel WAVs ("Failed to create input filter ... channel_layout=0x0"), so the label caches
  of 9ch_* failed. Every run of this registration therefore sets TORIO_USE_FFMPEG_VERSION=5 (FFmpeg 5 is absent, so torchaudio
  falls back to its soundfile backend; requirements.txt pins soundfile 0.13.1 next to torchaudio 2.4.1). Measured on all 10,500
  released files (records/backend-equality-A.json): wherever ffmpeg decodes (9,500 files) it equals soundfile bit for bit, and
  soundfile equals int16/32768 on all 10,500; the only change is that the 1,000 nine-channel files become readable.

## Registered 2026-12-02 01:59 KST: PhaseCoder PAPER-FAITHFUL evaluation of the public 6M encoder, RAW and GAIN conditions (before any run of it)
User directive 2026-12-02: PAPER-FAITHFUL and IMPLEMENTATION tracks are reported separately; Strict criteria unchanged. Three
components are reported separately: (1) public 6M Spatial Encoder, (2) 1.5M Spatial Encoder, (3) Gemma-based Spatial Audio LLM; a
partly done component is "COMPONENT COMPLETE", never the whole system. The official evaluation lists and the speech-frame rule are
unpublished (deep searches 11-30 and 12-01; re-search 12-02 in .artifacts/outputs/phasecoder-paperfaithful-20261202/
official-search-20261202.json), so the selection rule below is defined from the paper's text before any result of this evaluation.
Label: "paper-faithful conditions, our selection rule" - never a Strict PASS. Fixed in advance:
1. Model: as Track B item 1 (pristine 7db2e47c export, checkpoints/v1 plus the regenerated _METADATA, unmodified load_model,
   get_mag_phase_features, eval_step; state digest equal to Track B). Installation A = env/phasecoder, B = env/phasecoder-independent;
   CPU. A and B posteriors are compared; the CSV columns ours_A / ours_B are these two installations.
2. Input (v2 L220 "33 STFT frames (a total of 250 ms)", L349 "250 ms non-overlapping audio frames"; model_hparams.py num_frames 33;
   deep-search N1): 16 kHz; non-overlapping 4000-sample frames from the first sample of each recording, the remainder dropped; each
   frame alone is one model input (33 STFT frames under the release STFT). Resampling scipy.signal.resample_poly (48 kHz: 1/3).
3. Microphones and channel order: LOCATA NAO microphones 1-8 in released order (v2 L345), metres, array frame, from
   position_array_benchmark2 (the research loader recipes/phasecoder_research_20261130.py load_recording, rigid check < 1 mm).
   RSL2019: ReSpeaker MIC1-4, radius 32 mm, the recording authors' axes (evidence/inputs/rsl-recording-geometry.json, bearings
   135/225/315/45 deg); dev 4-channel files channels 0-3, test 6-channel files channels 1-4.
4. Truth (Appendix B): azimuth atan2 about the microphone centroid. LOCATA: official source and array positions at the frame centre on
   the array clock (research loader; frames > 0.25 s from a valid tracker row unscored). RSL: the angle in the file name
   (dev RSL_<cm>_<deg>_*.wav, test test_<cm>_<deg>_t<type>.wav).
5. Decoding (Appendix B, deep-search N2): argmax over the 38 classes; class 37 = no source; class j < 37 -> -180 + 10 j deg. The
   colab grid is computed from the same posteriors as a labelled diagnostic only.
6. Recordings - the full public splits matching the paper's conditions, none dropped: LOCATA Task 1 dev 1-3 + eval 1-13 = 16 (paper:
   16) and Task 2 dev 1, 3 + eval 1-13 = 15 public NAO recordings (paper: 14; the omitted one is unknown, so all 15 are used);
   LOCATA Task 3 dev 1-3 + eval 1-5 for the Sec. 4.1 claim (9.85 deg). RSL2019 dev: the complete archive population, 25,920 speech
   members of Zenodo 4925958 (MD5 dd52ddd1..., SHA-256 068678d9...), the stereo RSL_100_210_F001_30.wav reported as unscorable;
   the registered subsets by filename angle modulo 10 also reported ("PhaseCoder RSL development population"). RSL2019 test: all 80.
7. Speech frames (the paper: frames "where speech is detected"; it adopts GI-DOAEnet's metrics, v2 L340): a source is active in a
   frame if its activity covers >= 2/3 of the frame (GI-DOAEnet af865978 model/FFT.py:52 vad_threshold=2/3, model/main.py:20
   0.6666). Activity: LOCATA the official VAD_benchmark2_<source>.txt (sample level, array clock). RSL the WebRTC VAD that
   GI-DOAEnet names for RSL Dev/Eval (py-webrtcvad 2.0.14, library default aggressiveness 0, 10 ms decisions on MIC1 int16 at the
   native 48 kHz; 25 decisions per frame, active if >= 17). Speech frame: >= 1 active source, all active sources with known truth.
   Non-speech frame: no active VAD sample (LOCATA) / no speech decision (RSL) in the frame. Other frames are ambiguous and enter no
   rate. Secondary, reported, never substituted: threshold 50 %; RSL WebRTC modes 1-3.
8. Scoring: circular absolute error to the nearest active source (GI-DOAEnet's minimum-error permutation reduced to one estimate);
   Acc@10 = error <= 10 deg. PRIMARY comparison with Table 1: speech frames on which the model outputs a direction (conditional
   MAE / Acc@10). Also reported: detection precision and recall, no-source rate on speech and on non-speech frames, localization
   coverage, Acc@10 over all speech frames (no source = miss), the 37-way argmax on all speech frames (the reading that ignores
   the no-source class), all model-detected frames regardless of VAD (the reading "detected by the model"), single-talker versus
   overlapping (>= 2 active) frames.
9. Aggregation: PRIMARY = mean over recordings of the per-recording metric (GI-DOAEnet eqs. 26-27: per utterance, then averaged over
   the dataset); recordings without a scored frame are counted and excluded from that metric. LOCATA = unweighted mean of the dev and
   eval values (v2 L349), each the mean over that split's Task 1 and Task 2 recordings. Secondary: frames pooled per split, overall
   and per task.
10. Two input conditions, run and reported separately: RAW = the official amplitude (unit full scale: int16/32768, float WAV as
   stored; deep-search N10), no gain. GAIN = the frozen research causal common gain, unchanged (frozen-design.json SHA-256
   e74f9cc1..., runner 4b413cf0...; cap 20 dB, target -22 dBFS), applied per recording from its first frame. Gain statistics and
   clipped samples (|y| >= 1) reported.
11. Paper values, 6M (Table 1): RSL dev 4.33 deg / 95.54 %, RSL test 11.63 deg / 82.31 %, LOCATA 7.44 deg / 86.96 %; LOCATA Task 3
   MAE 9.85 deg (Sec. 4.1). Absolute differences are reported for every reading; no setting is chosen by score; tolerances
   unchanged.
12. Seen before - nothing here is a holdout: LOCATA Task 1/2 dev and eval (Track B and validity 11-30, research configuration on dev),
   Task 3 dev and eval (11-26 diagnostics, research configuration and holdout), the complete RSL dev population and all RSL test
   recordings (11-26 to 11-28 diagnostics at 4000-sample framing, unit-scale and cast PCM, these axes, WebRTC modes 0-3).
13. 1.5M encoder and Gemma system: assessed from the paper; implemented or trained only if the architecture and training data are
   specified and training fits on this machine today; otherwise the missing information or compute is documented. Untrained or
   random weights never count.
Outputs: .artifacts/outputs/phasecoder-paperfaithful-20261202/, evidence/inputs/phasecoder-paperfaithful-20261202.json,
research_baseline/paper_faithful/phasecoder_20261202.csv; runner recipes/phasecoder_paperfaithful_20261202.py.

## Registered 2026-12-02 01:59 KST: LS-EEND paper-faithful configuration (separate PAPER-FAITHFUL track; Strict criteria unchanged, LS-EEND stays STRICT MISMATCH)
User directive 2026-12-02 (via the coordinator): complete LS-EEND as "PAPER-FAITHFUL REPRODUCTION" / "IMPLEMENTATION COMPLETE"
with the official model, checkpoint and evaluator, preprocessing restored from the strongest implementation evidence, full splits,
and an honest paper difference; a difference > 0.10 does not block this track. Settings are fixed below by implementation evidence
only, never by closeness to Table VII. Scope: Table VII AMI headset mix, eval (test, 16 meetings) 20.76 and dev (18) 20.97
(primary); oracle-SAD 16.66 / 16.74 (secondary, see 8). Evidence record: evidence/inputs/lseend-paperfaithful-20261202.json.
1. Audio: AMI Mix-Headset 16 kHz (Edinburgh files, sha-locked manifests), unchanged. Basis: v1 tex:381 / v2 tex:437,459 "AMI head(set)
   mix"; ami_infer.yaml:76 val_data_dir .../ami/mhs/data/test; the first author's Kaldi s5c question (FS-EEND#7), s5c find_audios
   = *Mix-Headset.wav.
2. Partition and reference: BUT AMI-diarization-setup 2509d89 lists and only_words RTTMs, Kaldi segments/utt2spk as before
   (lseend_ami.prepare logic; must be byte-identical to outputs/lseend-native-<split>/{segments,utt2spk,reco2dur}). Basis: s5c
   run.sh:61-77 uses only_words; Table II overlap 13.4/14.1/14.6 = only_words 13.39/14.13/14.58 (word_and_vocalsounds 15.70/16.49/
   16.16 does not fit); EEND-EDA TASLP (Table II rows identical) uses the BUT/VBx setup. No UEM (ref+hyp extent), as verified.
3. 16 -> 8 kHz (CHANGED from our ffmpeg soxr, which has no basis): `sox -R -t wav - -t wav - rate 8000` (SoX 14.4.2,
   .artifacts/tools/sox, binary sha256 85af8756...) from the 16 kHz file on stdin to an 8 kHz PCM16 WAV. Basis: (a) FS-EEND
   README.md:38 (adcdde13) sends data preparation to hitachi-speech/EEND egs/callhome/v1/run_prepare_shared.sh, and paper v2
   tex:390 follows the recipe of [horiguchi2022online]; in that recipe the only 16 -> 8 kHz conversion is eend/bin/make_mixture.py:39
   (b851eec) `resample_cmd = "sox -R -t wav - -t wav - rate {}"` ("-R forces the default random seed for reproducibility"),
   applied to every utterance (:77) and to the raw 16 kHz MUSAN noise (:100; local/make_musan.py:7 keeps MUSAN at 16 kHz;
   run_prepare_shared.sh:45 simu_opts_overlap=yes selects make_mixture.py, :196 --rate=8000). The 8 kHz simulated data that the
   AMI conversion is meant to match (LS-EEND/README.md:37, v2 tex:468) was produced with this command. (b) EEND-vector-clustering
   (dd1a0cd) eend/bin/make_mixture.py is a symlink to the same Hitachi file. (c) Kaldi's generic utils/data/resample_data_dir.sh
   (e02e35f, sha256 2fd2c4c8...) uses the same SoX rate effect at default quality (`sox -t wav - -c 1 -b 16 -t wav - rate $freq`,
   no -R); measured now on a 2 s IS1008a excerpt: the s5c chain `sox f -t wav - remix 1 | sox -R -t wav - -c 1 -b 16 -t wav - rate
   8000` gives PCM identical to the Hitachi command (0/16000 samples differ; the remix stage is the identity on the mono file).
   (d) In every lineage tool the conversion is SoX `rate` at default quality followed by SoX's automatic TPDF dither to 16 bit
   (`sox -V3` effects chain: input -> rate -> dither -> output); no lineage tool uses ffmpeg, soxr, librosa or torchaudio
   (third-party ONNX/CoreML ports use librosa, their own choice). (e) -R: the authors' dither draw is unknowable; -R is Hitachi's
   documented setting and makes the draw repeatable, so A and B can be compared byte for byte. DISCLOSURE: this exact command was
   already run on both full splits at max_speakers 4 on 2026-11-29 (installation A only; 21.130 eval / 21.287 dev, "X" variant,
   evidence/inputs/lseend-ami-upstream-sox-{test,dev}.json), so this registration is not blind; the choice rests on (a)-(d) only.
4. Reading and PCM scale: plain 8 kHz PCM16 WAV files in wav.scp (the recipe materialises evaluation audio as WAV files,
   run_prepare_shared.sh:215-228 wav-copy), read by the official kaldi_data.load_wav -> soundfile float64 in [-1, 1) (kaldi_data.py:90).
   Kaldi int16 scaling is not on the official path: feature.py:61-89 takes |STFT| of that float signal; logmel23_cummn is
   log10(max(mel, 1e-10)) minus the cumulative mean, so a constant gain cancels except at the 1e-10 floor. Diagnostic (reported,
   changes nothing): per meeting, the number of mel bins below the floor and the max feature difference float vs x32768.
   Reading through a pipe (float32) was already measured: 0 changed decisions on IS1008a (evidence/inputs/lseend-kaldi-reader.json).
5. Features, frames: unchanged official code (STFT 200/80 samples = 25/10 ms at 8 kHz, FFT 256, logmel23_cummn, splice +-7,
   subsampling 10 -> 100 ms; v2 tex:472; release YAML context 7, label_delay 0, chunk 100000 = one chunk per meeting).
6. Checkpoint and program: released ami.ckpt (sha256 5b1df8f0..., the file ami_infer.yaml:22 loads) with the README inference
   program, `train_dia_fintun_real.py --configs <ami_infer.yaml with paths, n_workers 0 and max_speakers set> --test_from_folder
   <dir with ami.ckpt>`, CPU, OMP/OPENBLAS/MKL threads 1 (as README.md:209 here), patched only by patches/lseend-real-checkpoint.patch
   (the key rename of streaming_infer_dia.py:128-129). Output preds -> T_hat = sigmoid (gen_h5_output.py).
7. max_speakers: PAPER-FAITHFUL reading = 5. Basis: the paper's rule (v1 tex:256, v2 tex:330) "S is set to the maximum number
   appeared in the training set"; the release operationalises that rule for adapted models as the maximum of the adaptation set
   for every other dataset (infer YAMLs: CALLHOME 7 = Table II Part 1 2-7, DIHARD II 10, DIHARD III 10; simulated 8; commit 635691f
   for the training YAMLs); the AMI adaptation set has 3-5 speakers (Table II; EN2001a/d/e among the 136 public train meetings);
   the training code labels every speaker of a recording (num_speakers empty -> feature.py:293-295) and trains with max(n_spks)+2
   attractors (oln_tfm_enc_dec_spk_pit_on_the_fly.py:60-80), so max_speakers acts only at test time (:215, :238). The release AMI
   value 4 (ami_infer.yaml:48) is reported as the OFFICIAL_CONFIG reading; 8 (v1 tex:1239 / v2 tex:1414 "arbitrarily set to 8";
   pre-training maximum) as the third reading. All three are run and reported. DISCLOSURE: all three are known on the soxr input
   (4: 21.213 / 21.568; 5: 21.030 / 21.760; 8: 20.632 / 22.427); by mean absolute distance to the paper 4 (0.525) is closer than
   5 (0.530) and 8 (0.793), so this reading is not the closest one.
8. Decoding and scoring: threshold 0.5, median 1, collar 0, overlap scored, official metrics.py gen_ref with 10 ms reference
   labels (registered evaluator), pooled over meetings; per-meeting components from the same metric object. Oracle-SAD rows:
   official sad_func with the local line-61 patch (patches/lseend-oracle-sad-frames.patch; stops with a shape error otherwise),
   scored by metrics.py at 10 ms (metrics.py:103 datatype "sad_post"); secondary, reported with that caveat.
Runs (recipes/lseend_paperfaithful_20261202.py; outputs .artifacts/outputs/lseend-paperfaithful-20261202/; nice -n 10; at most 4
concurrent processes; a new process starts only while MemAvailable > 16 GiB):
- Pilot: shortest dev meeting IS1008a, S = 5, installation A (smoke test of the program; not a result).
- A: env/lseend + env/lseend-lightning-overlay, source .artifacts/src/lseend (adcdde13 + the two patches above), conversion from
  the raw 16 kHz files, both splits, S = 5, 4, 8. Checks: segments/utt2spk/reco2dur byte-equal to the stored native runs; each
  8 kHz WAV byte-equal to the 2026-11-29 X-run WAV (sha256 in outputs/lseend-upstream-sox-<split>/<uid>.json).
- B (independent re-run): env/lseend-copyinstall-20261130 + its own overlay, a fresh `git archive adcdde13` tree with the same two
  patches (all files compared with A's tree), conversion repeated from the raw files (same SoX binary: the only one available
  offline; disclosed), both splits, S = 5, 4, 8. IMPLEMENTATION VERIFIED needs A = B (8 kHz PCM, preds, DER components).
- Diagnostic, registered now and never replacing a result: three clock-seeded SoX draws (same command without -R = the behaviour
  of Kaldi resample_data_dir.sh and Hitachi make_mixture_nooverlap.py:40), installation A, S = 5, both splits; all three reported
  as the spread due to the unknowable dither draw; none is selected.
Reported whatever the values: paper, official-config (S = 4, this input), paper-faithful (S = 5), S = 8, the Track B soxr values,
A/B, |difference| in points, miss / false alarm / confusion, RTF and peak RSS (/usr/bin/time -v). The Strict verdict stays
MISMATCH; master_evaluation.csv and the verdict code are not touched.

## Registered 2026-12-02 02:07 KST: Nemotron paper-faithful track (before any of its GPU runs)
User directive 2026-12-02 (via the coordinator): a separate PAPER-FAITHFUL REPRODUCTION track for Nemotron-3-Diarization on this
16 GB RTX 5080, aiming at "PAPER-FAITHFUL REPRODUCTION" + "IMPLEMENTATION COMPLETE". Strict criteria, tolerances, verdict code,
master_evaluation.csv and every frozen file are unchanged; nothing in this track can make a Strict PASS or READY.
1. Inventory (card @52a4326 tables = the 32 master conditions; paper 2611.12246v1 Table 1 = DER at 30.4 / 1.04 / 0.32 s; the card
   adds 0.64 s, SCA, speaker-count MAE, subgroup DERs and an RTFx table):
   - DIHARD III eval and CALLHOME Part 2 (8 conditions): paid LDC audio (LDC2022S14, LDC2001S97; zero-cost rule 2026-11-28) - out
     of scope, not run.
   - Reused as they are, not re-run (official stacks A = env/nemotron-official-cu13, B = env/nemotron-official-cu12, one run each):
     AMI SDM x4 and AliMeeting Far x4 (Track B VERIFIED 2026-11-30), AMI MHM x4 A/B, AliMeeting Near 1.04/0.64/0.32 A/B and 30.4 A
     (all max_batch_dur=3000); NOTSOFAR-1 SC x4 A/B with the card's literal command (2026-11-29 card-default runs; they fit, 9.07 GiB).
   - Free and not yet run in the official stacks: AliMeeting Near 30.4 s in B (never started: the night runner ran B only when A was
     inside the tolerance), run with tools/run_nemo_latencies.py's call (recipes/nemotron.py --feature-budget 3000) into this
     track's folder; NOTSOFAR-1 MHM x4 in A and B (only torch 2.8.0 runs exist), run with the card's literal argument set (NOTSOFAR
     batches are never split at 36000), input = the existing local headset mix (data/nemotron-eval/mhm.json, manifest checked row
     by row against the 2026-11-26 runs). NVIDIA's mix is unpublished, so that input stays judgment-dependent and is labelled so.
2. Memory route for the card's default batch composition (max_batch_dur 36000) on AMI SDM/MHM and AliMeeting Far/Near:
   - Reviewed: official options (max_batch_dur is the only one; expandable_segments saves ~0.23 GiB) - insufficient; CPU feature
     extraction - CPU FFT differs from cuFFT (evidence/inputs/nemo-frontend-full-sdm-{cpu,cuda}.json), not equivalent, not used;
     splitting feature extraction with the batch kept = max_batch_dur=3000 (the existing route); unified memory - BLOCKED, not
     retried; tensor lifetime - new compatibility patch tools/nemotron_lean_frontend.py (sha256 9aad87d6...), outside the official
     tree: the waveform batch stays in host memory (test_batch, process_signal), each feature sub-batch is moved to the GPU inside
     the featurizer, the time mask is freed after its last use, and torch.stft is replaced by the same operations (torch/functional.py
     centre padding, window zero-padded to n_fft, as_strided framing, window product, torch._fft_r2c, transpose) with each input
     freed once its successor exists. Sub-batch boundaries, shapes, dtypes, the cuFFT/cuBLAS calls and everything after the STFT are
     the official code verbatim; the patch asserts the sha256 of the two official files it copies (NeMo 9b3fd80) and counts the calls
     of every patched function (spy; the official featurizer is wrapped with a counter too). Expected peak at the 12-meeting AMI
     sub-batch: 6.80 (frames) + 6.83 (complex) + ~0.26 GiB, against 15.44 GiB exposed. CPU checks done before this entry (no GPU):
     lean == official bitwise for features and STFT (4 shapes, both stacks), and end to end on 3 AMI excerpts with a forced split
     (predictions identical, spy counts as expected, official featurizer never called).
   - Validation, tools/nemotron_lean_frontend_check.py (sha256 afcef90e...), whole conditions, both stacks, nothing scored: per
     official test batch the features official_3000, lean_3000, lean_card and official_card (only where 36000 does not split the
     batch: NOTSOFAR-1 SC). The patch is valid for a stack and condition iff lean_3000 == official_3000 on every recording,
     lean_card == official_card where that runs, lean_card == the stored unified-memory official card features where they exist
     (cu12: SDM, MHM, Ali Far, Ali Near, NSF SC; evidence/inputs/nemotron-full-batch-features-*-cu12.json), lean phases ran only the
     patched featurizer and official phases only the official one, and nothing ran out of memory.
   - Decision rule, fixed now: where the patch is valid and lean_card == official_3000 bitwise on every recording, the stored 3000
     runs are the card-default outputs (nothing after the features reads max_batch_dur; same-stack repeats are bitwise identical)
     and are the paper-faithful results. Where valid but not equal, the end-to-end patched runs (card composition) are the
     paper-faithful results for that stack and condition and the 3000 runs stay Track B. Where not valid or not fitting, the 3000
     route stays the paper-faithful route with the deviation stated.
   - End to end (tools/nemotron_paperfaithful_20261202.py lean-e2e, sha256 9b5921f5...): the card's argument set with max_batch_dur
     removed plus the patch, for AMI SDM, AliMeeting Far, AMI MHM, AliMeeting Near x 4 latencies x both stacks, only where the
     stack's NOTSOFAR-1 SC check and the condition's check passed; one attempt each; each compared exactly with the stored run
     (tools/nemo_compare_runs.py). A failure (OOM, guard) is recorded and not retried.
3. Reported per runnable condition: DER (collar 0, overlap included, whole recording; recipes/nemo_score.py = NeMo's scorer), SCA and
   speaker-count MAE (the card's definitions via NeMo's _count_speakers_in_manifest_region, as in every earlier score), NOTSOFAR
   subgroup DERs; algorithmic latency = (chunk_len + right_context) x 80 ms (card) plus look-ahead of the oldest/newest frame;
   compute latency per streaming step, single stream (IS1009a, batch 1; A from 2026-11-30 reused, B measured now with the unchanged
   audit/nemotron-research-path-20261130/scripts/single_stream_timing.py); RTF and RTFx from each run's official InferenceProfiler
   line (batch 32, eager; the card's batch-32 eager RTFx is on an RTX PRO 5000); peak VRAM (memory.json of the run where present,
   otherwise the named record); A/B spread |A - B|; every difference from the card's command. No tuning, no selection, one attempt.
4. GPU: every step "flock large-gpu.lock flock dicow-second-gpu.lock nice -n 10", started only with MemAvailable >= 12 GiB; guards
   MemAvailable >= 10 GiB and swap growth <= 1 GiB; PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (the trackb and timing calls
   keep the environments of their earlier runs). Order (recipes/nemotron_paperfaithful_20261202_gpu.sh, sha256 e0a06c9f...): checks
   cu13 NSF SC and SDM; Ali Near 30.4 B; NSF MHM card x4 A then B; B timings; remaining checks; lean end-to-end runs.
5. Outputs .artifacts/outputs/nemotron-paperfaithful-20261202/; summary evidence/inputs/nemotron-paperfaithful-20261202.json and
   research_baseline/paper_faithful/nemotron_20261202.csv; verdict fields implementation_complete, paper_faithful (+ reason),
   strict (unchanged).

## Registered 2026-12-02 02:17 KST: SPATEX fixed-4 model, independent retraining plan (directive 4.4; nothing trained yet)
The paper's fixed-array-trained model (Table 3 "fixed-4" row, Figure 2 fixed-array curve; archived as pact_fixed4 97.pt) is not
released (checkpoints/manifest.json lists only spatex_variable.pt). Plan, fixed before any training: official
src.training.train with configs/spatex_fixed4.json materialised by the official scripts/prepare_experiment.py; the only other
change is n_workers 64 -> 12 (data-loader processes, 16-core host; no numeric role). Data: LibriSpeech train-clean-100 and dev-clean
rebuilt byte-for-byte from HF openslr/librispeech_asr @71cacbfb parquet (CC BY 4.0; the same source's test split equals the verified
test-clean FLACs on all 2,620 files; counts 28,539 / 2,703 utterances, 251 / 40 speakers = LibriSpeech's), test-clean = the verified
copy. One GPU, batch 8 (= the release's global batch 8), all other settings as released (99 epochs, Adam 5e-4, AMP fp16, clip 0.5,
seed 230). Checkpoint selection exactly as the release (best validation SI-SNRi). The selected checkpoint is evaluated once on the
released 1_4ch_fixed set with the same commands as the variable model (run_testsets --paper_metrics; eval_doa_preservation offsets
0, +-5, +-10, +-15). It is labelled "independently retrained, not the authors' 97.pt" and never enters the Strict table. It runs only
if the measured GPU throughput makes 99 epochs fit the day after the higher-priority GPU work (SPATEX evaluation, Nemotron);
otherwise the measured throughput and the missing GPU-hours are reported.

## Amendment 2026-12-02 02:44 KST to "Registered 2026-12-02 02:07 KST: Nemotron paper-faithful track" (before any v2 run)
- Fact: the cu13 AMI SDM check (02:41, patch v1) ran out of memory in its lean_card phase after the batched FFT had fit: at
  view_as_real(X).pow(2).sum(-1) the complex spectrum (6.83 GiB), the full |.|^2 temporary (6.83 GiB) and the sum's output (3.42
  GiB requested at 13.88 GiB allocated, 1.10 GiB free of 15.47 GiB). Its official_3000 and lean_3000 phases ran and were bitwise
  equal on 16/16 recordings, and official_3000 reproduced the stored hashes. The cu13 NOTSOFAR-1 SC check (v1) passed: lean_card ==
  official_card == official_3000 == stored on 160/160 recordings (lean peak 7.56 GiB, official card 6.8-9.1 GiB).
- Change (patch v2, tools/nemotron_lean_frontend.py sha256 8e6ab0c1...; check tool sha256 21ce846f..., which now moves an earlier
  attempt's folder aside instead of deleting it and also counts the new function): |X|^2 summed over (re, im) is computed one
  batch row at a time into a tensor with the official full-tensor reduction's layout (probed on a slice of the same tensor;
  contiguous), and the complex spectrum is freed before sqrt. The sum of two squares has one rounding (a + b) whatever the
  chunking; sqrt, pow, the mel matmul and everything else run on the full tensors as before. CPU checks repeated with v2 (both
  stacks, synthetic shapes; end to end on the 3 AMI excerpts): all bitwise equal, spy counts as expected.
- Both v1 check folders are kept (moved to .artifacts/outputs/nemotron-paperfaithful-20261202/interrupted/ by the re-run). The two
  cu13 checks are re-run once with v2 (recipes/nemotron_paperfaithful_20261202_recheck.sh, sha256 04633b10..., same leases and guards);
  every later check and end-to-end run of the main queue uses v2 (each copies the patch when it starts). The validity criteria
  and the decision rule are unchanged. This is a fix of a memory failure, not a repeat chosen by a result: no score exists for
  any lean phase.

## Outcome 2026-12-02 03:31 KST: LS-EEND paper-faithful track measured: IMPLEMENTATION COMPLETE, PAPER-FAITHFUL REPRODUCTION with a residual difference; Strict stays MISMATCH
Record: evidence/inputs/lseend-paperfaithful-20261202.json (+ research_baseline/paper_faithful/lseend_20261202.csv); outputs
.artifacts/outputs/lseend-paperfaithful-20261202/ (A/, B/, dither/, pilot/, summary.json); driver recipes/lseend_paperfaithful_20261202.sh
(02:03-03:30, 0 failed jobs, watchdog never fired), runner recipes/lseend_paperfaithful_20261202.py, record
recipes/lseend_paperfaithful_20261202_record.py. Pilot IS1008a (S=5) ran first: 11.864 (smoke test only).
Input and implementation checks (all passed): the 34 8 kHz WAVs made by A and by B (separate conversions from the sha-locked 16 kHz
files) are byte-identical to each other and to the 2026-11-29 X-run files; Kaldi segments/utt2spk/reco2dur byte-equal to the
native runs; B's tree (git archive adcdde13 + the two patches) equals A's tree on 72/72 tracked files; A = B for every split and
bound (identical preds .npy, h5 and DER components, raw and oracle SAD). At S=4 the README test program reproduces the X-run
logits bit for bit (0 of 1,304,928 / 1,392,044 decisions changed, max |logit difference| 0).
DER % (metrics.py, 10 ms, collar 0, median 1), A = B, signed difference to the paper (eval 20.76, dev 20.97):
- PAPER-FAITHFUL (S=5): eval 20.9926 (+0.233), dev 21.4512 (+0.481). Miss / FA / confusion: eval 11.484 / 3.814 / 5.694,
  dev 9.699 / 4.981 / 6.770.
- OFFICIAL CONFIG (S=4, release YAML, same input): eval 21.1301 (+0.370), dev 21.2866 (+0.317); M/FA/C eval 11.480 / 3.646 / 6.005,
  dev 9.786 / 4.793 / 6.707.
- Third reading S=8: eval 20.5623 (-0.198), dev 21.9845 (+1.015); M/FA/C eval 11.236 / 3.856 / 5.471, dev 9.760 / 5.407 / 6.818.
- Track B (S=4, earlier ffmpeg soxr input, unchanged): 21.2126 / 21.5680. Effect of the restored conversion at equal S (SoX -R
  minus soxr): S4 -0.083 / -0.281, S5 -0.038 / -0.309, S8 -0.069 / -0.443 (eval / dev).
- Oracle SAD (secondary; local line-61 patch; paper 16.66 / 16.74): S5 17.306 / 17.837, S4 17.519 / 17.621, S8 17.110 / 18.388.
- Lightning test-step "preliminary_DER" (100 ms, reported only, not adopted): S5 20.518 / 20.942, S4 20.659 / 20.775.
Registered dither diagnostic (clock-seeded SoX draws, A, S=5; none selected): eval 21.067 / 21.147 / 21.069, dev 21.672 /
22.306 / 21.549. With the -R draw the four eval values span 20.993-21.147 and the dev values 21.451-22.306; the dev spread comes
from one meeting, ES2011d (29.1 / 34.3 / 46.6 / 30.4 % DER; head activity moves between the first two speakers), so +-1 LSB of
TPDF dither alone moves the pooled dev DER by up to 0.85 points, more than the paper difference. The authors' draw is unknowable.
Scale diagnostic: 7/16 eval and 4/18 dev meetings have mel bins below the 1e-10 floor (digital silence, e.g. ES2004d 1,461 bins);
there an int16-scaled input would change features by up to 1.01; elsewhere the difference is float rounding (<= 2.4e-7). The
official reader gives float [-1, 1), which all runs use. SoX reports clipping in 14 of 34 meetings (e.g. IS1009d 4,404 samples in
rate, 3,879 in dither); this is inherent to the lineage command and identical in A and B.
Cost: one single-thread CPU process per split and bound (4 concurrent): wall-clock RTF 0.015-0.025 (pilot alone 0.017); peak RSS
of the process 4.7-4.9 GiB (S4), 5.3-5.5 GiB (S5), 7.1-7.3 GiB (S8). MemAvailable at every spot check >= 26.7 GiB (lowest seen
28,019,872 kB); recover16 untouched.
Verdict fields (record): implementation_complete true; paper_faithful true (all settings fixed by implementation evidence in the
01:59 registration; residual unknowns disclosed: authors' 8 kHz files and dither draw, Table VII checkpoint identity, the S
conflict, unpublished reference files); paper difference eval 0.233 / dev 0.481 points (> 0.10); strict MISMATCH. The Strict
criteria, master_evaluation.csv and the verdict code are unchanged.

## Outcome 2026-12-02 03:42 KST: SPATEX on the authors' released test sets (registration 01:42; record evidence/inputs/spatex-official-20261202.json)
New inference on all 3,500 released scenes, installations A (01:46-02:41) and B (02:41-03:41, one wait for a Nemotron lease), every
run exit 0, official tree still clean afterwards. A = B on every value of every subset (tables, per-scene exports, DOA summaries).
Paper conditions (A = B; paper in brackets): 4ch fixed SI-SNRi 12.8975 (12.9), Figure-2 SI-SNRi 12.9057 (12.8984), DOA drift 2.1674
(2.1661), dIPD 0.6162 (0.614), dITD 5.2917 (5.0); 2-8 matched SI-SNRi 14.2310 (14.23), SNRi 14.8143 (14.81), PESQ 3.4116 (3.41),
STOI 0.8910 (0.891), dIPD 0.6145 (0.615), dITD 6.2685 (6.0), dILD 0.1651 (0.165), DOA drift 2.8704 (2.871), Pres@5 90.8 (90.4);
2-8 unmatched SI-SNRi 13.8000 (13.82); 9-10 matched SI-SNRi 15.0276 (15.04); 9-10 unmatched SI-SNRi 15.9697 (15.98), SNRi 16.2496
(16.26), PESQ 3.6465 (3.65), STOI 0.9207 (0.923), dIPD 0.6078 (0.604), dITD 7.3542 (6.89), dILD 0.2035 (0.203), DOA drift 1.2359
(1.235), Pres@5 96.9 (97.0); cue error 5/10/15 deg SI-SNRi 12.0666 / 9.1098 / 4.6938 (12.0742 / 9.1193 / 4.6999), DOA drift 2.3223
/ 3.1495 / 4.8866 (2.3224 / 3.1467 / 4.8868). All 19 values that carry a registered tolerance are inside it in A and B.
Per scene against the authors' archived exports of the same checkpoint (src/spatex@9f9f2b5 results/per_scene/pact_full, 500 scenes
each of 1_4ch_fixed / 3_var_match / 4_var_unmatch): microphone counts equal 500/500; reference SI-SNRi mean |diff| 0.036 / 0.028 /
0.037 dB (p95 0.11 / 0.07 / 0.13); dITD exactly equal on 487 / 486 / 493 scenes, the rest differ by whole GCC-PHAT lag steps
(near-tie argmax flips under different numerics), which accounts for the whole dITD gap (5.29 vs 5.00, 6.27 vs 6.00). So the dITD
difference is not a data-reconstruction effect. Figure 2 signed offsets equal the authors' signed values to <= 0.01 dB / 0.01 deg.
Independent check (evidence/inputs/spatex-official-independent-20261202.json): pact.infer in the pinned CPU env (torch 2.4.1, fp32),
25 scenes per subset, all channels without a loader budget (9/10 via a validation-only config with model_params.max_n_mics 10, same
state dict), own numpy SI-SNR: per-scene |diff| to the GPU exports mean 0.008-0.020 dB, max 0.13 dB; the 9/10-channel budget runs
equal the native all-channel path within AMP noise.
Strict (criteria unchanged): the conditions whose metrics all carry a tolerance (2-8 unmatched, 9-10 matched, cue error 5/10/15) are
inside in A and B on the released data; 4ch fixed, 2-8 matched and 9-10 unmatched still contain rows without a registered tolerance
(dIPD, dITD, dILD, PESQ, Pres@5), which cannot pass under the existing criteria (audit SPX-M2; user decision 2026-12-01: no tolerance
added afterwards, scope not narrowed). The verdict code, master_evaluation.csv, registers and scope are not changed (directive
2026-12-02 section 8), so the master table still shows SPATEX as before; this record is the PAPER-FAITHFUL result.
- 2026-12-02 03:46 amendment to the SPATEX fixed-4 retraining plan (hardware-forced, before any training step completed): batch 8
  on one 16 GB GPU runs out of memory in the first forward (probe, 15.35 GiB in use, alone on the GPU). The release's own
  gradient_accumulation_steps option (train.py:554-601, train_epoch_accumulated) is set to 4: micro-batch 2, effective global batch
  8 = the release's 8 ranks x 1 sample whose DDP gradients are averaged (each micro-batch loss is divided by the group size, so the
  update is the mean of the same 8 per-sample gradients up to summation order). PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
  Nothing else changes.
- 2026-12-02 03:54: micro-batch 2 also ran out of memory (14.75 GiB allocated by PyTorch, first forward). Last attempt: gradient_accumulation_steps 8
  (micro-batch 1 = exactly the per-rank batch of the release's 8-GPU run). If that does not fit either, the retraining is recorded as
  hardware-blocked and not attempted again.
- 2026-12-02 03:55 outcome: micro-batch 1 also runs out of memory in the first training forward (15.28 GiB in use by this process
  alone, under both leases; logs .artifacts/outputs/spatex-fixed4-retrain-20261202/throughput*.log). The release's per-rank training
  step (one 2-s scene padded to 8 microphone slots, AMP fp16) needs more than the 15.47 GiB of this GPU. As registered, the fixed-4
  retraining is HARDWARE-BLOCKED on this machine and not attempted again; no memory-saving change (activation checkpointing etc.) is
  made to the official training code. Prepared for a larger GPU: env/spatex-train-gpu, data/librispeech-spatex-train,
  outputs/spatex-fixed4-retrain-20261202/exp (config = release + n_workers 12; set gradient_accumulation_steps to 1 on an 8-GPU or
  large-memory setup). The Table 3 fixed-4 row and the Figure 2 fixed-array curve stay not reproduced (authors' 97.pt unreleased).

## Outcome 2026-12-02 05:05 KST: PhaseCoder PAPER-FAITHFUL / IMPLEMENTATION tracks (evidence/inputs/phasecoder-paperfaithful-20261202.json)
As registered 2026-12-02 01:59 (runner recipes/phasecoder_paperfaithful_20261202.py, record builder
recipes/phasecoder_paperfaithful_record_20261202.py, outputs .artifacts/outputs/phasecoder-paperfaithful-20261202/, one row per
paper table cell in research_baseline/paper_faithful/phasecoder_20261202.csv, 224 rows). Never a Strict PASS: the 7 PhaseCoder
Strict conditions stay BLOCKED and master_evaluation.csv is unchanged. Whole system: INCOMPLETE.
- Official re-search (20 channels, 01:55-02:01; official-search-20261202.json): nothing new. GitHub byte-identical (HEAD 7db2e47c,
  main only, 0 tags/releases/issues/PRs), arXiv has no v3, Kaggle/TF Hub/HF 0 hits, OpenReview HTTP 403 (not bypassed). No 1.5M
  checkpoint, no evaluation list, no speech-frame rule, no projector/LoRA/BSA-ESA ids. GI-DOAEnet (the metric source the paper
  names): WebRTC VAD for RSL Dev/Eval (mode not stated), per-utterance MAE/ACC10 averaged over the dataset (eqs. 26-27).
- (1) Public 6M encoder: COMPONENT COMPLETE. All Table 1 cells and the Sec. 4.1 Task 3 claim measured, RAW and GAIN separately;
  installations A and B bit-identical on all 245,299 frames. Primary reading (speech frames with a direction, mean over recordings;
  ours vs paper, absolute difference):
  RAW (paper-faithful conditions): RSL dev 4.609 deg / 97.99 % (4.33 / 95.54: +0.28 deg, +2.45 pp; recall 96.2 %);
  RSL test 10.263 / 83.38 (11.63 / 82.31: -1.37, +1.07; recall 84.4 %); LOCATA T1+2 3.817 / 92.59 (7.44 / 86.96: -3.62, +5.63)
  but only on 12.2 % of speech frames (Acc@10 over all speech frames 11.2 %); LOCATA T3 MAE 5.672 (9.85: -4.18; recall 10.9 %).
  GAIN (research condition, not the paper's): RSL dev 4.610 / 98.05 (+0.28, +2.51); RSL test 12.441 / 80.79 (+0.81, -1.52);
  LOCATA T1+2 5.875 / 87.04 (-1.57, +0.08; recall 88.3 %); LOCATA T3 6.665 (-3.18).
  No reading reproduces a paper cell pair within the tolerances (0.10 deg, 0.10 pp). The one cell inside 0.10 pp (LOCATA GAIN
  Acc@10, +0.08 pp) is coincidental: its MAE is 1.57 deg off and the gain is not in the paper.
  Secondary readings (A, all in the record): 37-way argmax on all speech frames (no-source ignored) LOCATA RAW 7.06 deg / 83.1 %,
  GAIN 6.39 / 84.9; RSL test RAW by WebRTC mode 0-3: 10.26 -> 8.89 deg. 50 % activity threshold instead of 2/3: LOCATA RAW
  7.36 / 75.9 (few detected frames per recording), GAIN 5.86 / 86.95; RSL test RAW 10.49 / 83.06, GAIN 13.15 / 79.81; RSL dev
  4.62 / 97.9. Pooled frames instead of the recording mean: LOCATA RAW 4.22 / 92.65, GAIN 6.36 / 84.53; RSL dev RAW 4.51 / 98.21;
  RSL test RAW 10.18 / 83.68, GAIN 12.57 / 80.72. Colab grid: 160-176 deg MAE (signed grid confirmed again).
  Detection: RAW false alarms on non-speech frames LOCATA 0 %, RSL test 0.9 %, RSL dev 15.7 % (10,298 WebRTC non-speech frames);
  GAIN 0 %, 3.2 %, 19.6 %. Gain and clipping: LOCATA gain at the 20 dB cap on 95 % of speech frames, 0 clipped samples; RSL dev
  median -0.8 dB, 0 clipped; RSL test median +8.2 dB, 57 clipped samples (5 frames, max |y| 2.20); RAW 0 clipped everywhere.
  Single talker vs >= 2 active (LOCATA T1+2 pooled): GAIN 5.19 deg / 91.6 % vs 7.94 / 67.9 %; RAW 4.65 / 91.7 vs 5.92 / 81.6 (on
  11-19 % of the frames). RSL test by condition (RAW): t1 4.79 / 95.6, t2 6.19 / 94.2, t3 6.01 / 91.1, t4 (laptop occlusion)
  24.07 / 52.6. RSL dev angle mod 10 = 0: 3.84 / 99.41; = 5: 5.38 / 96.57.
  Seen before (no holdout): every LOCATA Task 1-3 recording and the complete RSL dev and test sets (11-26 to 11-30 runs).
  Incident, corrected before reporting: RSL run 1 (04:16) accepted only 4-channel dev files and left out 8 six-channel dev members,
  contrary to registered items 3 and 6; the runner was fixed (no setting changed) and RSL re-run in A and B (05:05). Run 1 is kept
  as {A,B}/rsl-run1-6ch-dev-excluded and metrics-run1-6ch-dev-excluded.json (its RSL dev values differ by < 0.01 deg / 0.01 pp).
- (2) 1.5M encoder: INCOMPLETE. No official checkpoint. Architecture sufficiently specified: the official model code with the
  printed Small configuration has 1,533,253 parameters (paper 1.5M; Medium 6,138,437 = the released checkpoint; the printed Large row
  gives 84.7M, not 34M). Training data NOT sufficiently specified (LibriSpeech subsets, simulator and its distributions, wall
  materials, microphone and source placement, speech/RIR levels, Freesound subset and distractor spatialisation, label bounds,
  optimizer details, the Small model's steps and stop). Not feasible today: 358.4M training examples ~ 7.1e17 FLOP (XLA count, 3x
  forward) = 1.7-3.5 h of the RTX 5080 at 100 % of peak, 6-12 h at 30 %, on a GPU held by SPATEX and then Nemotron; 1.5M RIRs ~ 8 h
  on 6 cores (measured 0.115 s per set); training audio not on disk. Not trained; nothing reported for it.
- (3) Gemma spatial audio LLM: INCOMPLETE. Projector and LoRA weights, BSA/ESA token ids, QA datasets, Task 4 scorer and inference
  code are unreleased; google/gemma-3n-E4B-it is gated and this account's token gets HTTP 403 (licence not accepted - user action);
  its 15.74 GB bf16 weights do not fit LoRA training on the shared 16 GB card (paper: 1x H100). Specified by the paper: projector
  shape, LoRA r/alpha/dropout, token sequence, prompts, curriculum. Nothing of it was implemented or run.

## Note 2026-12-02 05:49 KST: Nemotron paper-faithful track, spy-file diagnostic (nothing scored)
All 32 lean end-to-end runs (04:14-05:45) completed (exit 0, no guard, scored, compared), but each lean-spy.json shows zero
counters while each memory.json (sitecustomize, main-process only) shows 13.84-13.89 GiB allocated, the patched path's footprint
(the unpatched 36000 path cannot fit: torch.stft alone needs >= 15.8 GiB). The tool therefore marked them NOT PASSED; this is a
recording defect, not a crash and not a tolerance verdict. Diagnostic, before any change to the patch: one GPU run of the same lean
command on the 3 AMI excerpts of the CPU dry run (scratch folder, both leases), with the spy written per process id (pid, parent,
id of the SPY object, counters), to find which process writes the zero file. If the main process's counters are non-zero there,
the spy is fixed to write from the main process only (as the memory hook does) and the AMI SDM and AliMeeting Far 30.4 s lean runs
are repeated once per stack as spy-carrying representatives; the 32 runs stay the records.
- Diagnostic result 05:50: in the GPU run the main process (pid 656307) recorded test_batch 1, process_signal 1 and the lean
  featurizer counts; a torch._inductor compile-worker child (pid 656324, which imports the hook through the inherited PYTHONPATH)
  wrote lean-spy.json 1.5 s later with its own zero counters. Patch v3 (sha256 9483387f...; no computational change) writes the
  record only from a process that ran a patched function. Representatives as registered: lean-e2e AMI SDM and AliMeeting Far
  30.4 s, cu13 and cu12, output suffix -spyrep (tools/nemotron_paperfaithful_20261202.py sha256 7d9b9f14..., NEMOTRON_PF_SUFFIX),
  one attempt each, both leases; compared with the stored runs as before.

## Outcome 2026-12-02 05:53 KST: Nemotron paper-faithful track (registration 02:07, amendments 02:44 and 05:49)
Summary evidence/inputs/nemotron-paperfaithful-20261202.json (sha256 18a39406...), table research_baseline/paper_faithful/nemotron_20261202.csv
(6ce9adc3...; 156 rows), runs .artifacts/outputs/nemotron-paperfaithful-20261202/. Every GPU step ran under both leases (queue 02:08-05:45,
recheck 02:44-02:55, diagnostic and representatives 05:48-05:51); no guard fired (host MemAvailable >= 23.5 GiB throughout).
- Memory route: patch v1 fitted the FFT but ran out of memory at |X|^2 (cu13 AMI SDM, 02:41; kept in interrupted/); patch v2 fits.
  Feature-level checks with v2, whole conditions, all 10 valid: NOTSOFAR-1 SC (160/160, both stacks) lean_card == official_card
  (unmodified, card value) == official_3000; AMI SDM, AMI MHM (16/16), AliMeeting Far, Near (20/20), both stacks: lean_3000 ==
  official_3000 and lean_card == official_3000 bitwise on every recording; in cu12 also lean_card == the stored official card
  features computed by the unmodified code under unified memory on 2026-11-28; official_3000 reproduced the stored hashes in all
  ten. Peak allocated: card composition 13.79-13.85 GiB (FFT of [12 x 297226 x 512] AMI, [17 x 209302 x 512] AliMeeting; 15.47 GiB
  device), 3000 route 4.75-5.54 GiB, NOTSOFAR card 6.06-6.08 (patched) / 6.8-9.1 (official).
- End to end with the card's argument set (max_batch_dur default 36000) + patch v2, AMI SDM/MHM and AliMeeting Far/Near x 4
  latencies x 2 stacks (32 runs): all completed (exit 0, scored), whole-run peak 13.84-13.89 GiB; 31 are bitwise identical
  (predictions.pt and RTTMs) to the stored max_batch_dur=3000 runs, the 32nd (cu12 AliMeeting Near 30.4 s, no stored B run) is
  bitwise identical to today's Track-B call for that condition. The tool's own PASSED flag was false for all 32 only because
  lean-spy.json was overwritten by a torch._inductor compile-worker child (diagnosed 05:49); patch v3 (record written only by a
  process that ran patched code; no computational change) repeated AMI SDM and AliMeeting Far 30.4 s in both stacks: PASSED, spy
  shows test_batch 1, process_signal 1, lean featurizer 2, official featurizer 0, sub-batches [0,12],[12,16] / [0,17],[17,20],
  identical to the stored runs. Decision rule (02:07): the stored 3000 runs are the card-default outputs and are the paper-faithful
  results for AMI SDM/MHM and AliMeeting Far/Near in both stacks.
- New condition runs: AliMeeting Near 30.4 s B (DER 6.4198, SCA 95, MAE 0.05; A 6.4101 / 95 / 0.05; card 6.40 / 90 / 0.10);
  NOTSOFAR-1 MHM with the card's literal command, A / B / card DER: 30.4 s 6.757 / 6.749 / 6.77; 1.04 s 7.790 / 7.757 / 7.70;
  0.64 s 8.027 / 7.987 / 7.99; 0.32 s 8.575 / 8.685 / 8.65 (SCA, MAE and 3-4 / 5-7 speaker DERs in the summary; peak 9.06 GiB).
- Single-stream compute latency, B (IS1009a, batch 1, median step): 11.6 / 11.5 / 11.2 / 11.4 ms at 30.4 / 1.04 / 0.64 / 0.32 s
  (A, 2026-11-30: 10.6 / 9.5 / 9.3 / 9.1 ms); official-profiler RTFx batch 1 eager A / B: 303 / 290, 52 / 46, 39 / 34, 24 / 20
  (card 1340, 38, 25, 12.5 on an RTX PRO 5000); batch 32 eager (NOTSOFAR-1 SC card runs) 6780 / 7069, 422 / 410, 285 / 279,
  144 / 142 (card 12196, 581, 391, 199). torch.compile RTFx not measured.
- Verdicts: implementation_complete = true (all 24 zero-cost conditions of the card tables scored in both official stacks);
  paper_faithful = true (NOTSOFAR-1 by the card's literal command; AMI and AliMeeting by runs shown bitwise equal to the card's
  batch composition on whole conditions and end to end), with stated input-definition deviations (AliMeeting far channel 0; local
  headset mixes for AliMeeting Near and NOTSOFAR-1 MHM) and the unchanged results: DER within 0.10 of the card in both stacks for
  19 of 24 conditions; outside: AMI SDM 1.04 (B -0.103), 0.64 (A +0.116), 0.32 (A +0.442, B +0.139), NOTSOFAR-1 SC 1.04 (A +0.125),
  0.32 (A -0.124, B -0.153); SCA/MAE equal to the card in both stacks for 15 of 24. DIHARD III and CALLHOME Part 2 not run (paid
  LDC audio). Strict: unchanged (criteria, tolerances, verdict code, master_evaluation.csv and frozen files untouched; the card
  command still cannot run unmodified on 16 GB, and the patched route is a compatibility patch, not the unmodified official path).

## Registered 2026-12-02 10:10 KST: Nemotron patch equivalence vs unmodified default path (NEM), before any of its runs
User decision (10-hour directive 2026-12-02, via the coordinator): the Nemotron 16 GB memory compatibility patch is approved on the
condition that it is shown to keep the official model's math, checkpoint, inputs, batch composition and outputs; Strict may be
pursued only if the patched route is an equivalent execution path under the EXISTING Strict criteria. This entry changes no
criterion, tolerance, verdict code, master_evaluation.csv row or frozen file, and runs no approval machinery.
1. What the earlier comparisons compared (read from the 05:53 Outcome and the stored check/run records, before this entry):
   - "feature check 10/10": per stack x channel (cu13/cu12 x NOTSOFAR-1 SC, AMI SDM, AMI MHM, AliMeeting Far, Near). Only NOTSOFAR-1
     SC (160 recordings) compared the patch with the UNMODIFIED official default path (official_card, max_batch_dur 36000; batches
     never split there, so the patch's split code did not run). AMI/AliMeeting compared lean_card with the UNMODIFIED official path
     at max_batch_dur=3000 (different sub-batch composition, per-recording features equal) and lean_3000 with official_3000; only in
     cu12 also with the stored 2026-11-28 unified-memory features of the unmodified default path (official code + unified-memory
     allocator). cu13 AMI/AliMeeting has no unmodified-default reference at all.
   - "end to end 31/31": the 32 patched end-to-end runs (card arguments, max_batch_dur default 36000) against the STORED
     max_batch_dur=3000 runs of the unmodified code (Track B / paper-faithful records), predictions.pt and RTTMs; the 32nd (cu12
     AliMeeting Near 30.4) against today's Track-B call. No end-to-end comparison with the unmodified default path exists for any
     condition; no NOTSOFAR-1 run was ever made with the patch end to end.
2. New GPU comparison (tools/nemotron_equivalence_20261202.py sha256 f31758d7..., queue recipes/nemotron_equivalence_20261202_gpu.sh
   sha256 ccd28f1a..., patch tools/nemotron_lean_frontend.py v3 sha256 9483387f... unchanged): per case and stack, two runs of the
   official e2e_diarize_speech.py with the SAME argument list, manifest and environment, MODE=default (unmodified official code) and
   MODE=patch (NEMOTRON_LEAN=1). A passive observer in both modes (sitecustomize hook; changes no value) records per test batch the
   SHA-256 of every recording's features as the model receives them (valid frames and whole padded row), torch.stft call count
   (official featurizer > 0, patch = 0), the featurizer forward bound on the INSTANCE (NeMo binds self.forward = no_grad(forward) in
   features.py:429), the process_signal/test_batch implementations that ran, the device of the audio at process_signal, sub-batch
   boundaries and peak GPU memory; the patch's own spy (lean counters) is recorded too. Cases (unmodified path fits in 16 GB):
   - nsf-sc-30.4, nsf-sc-1.04: NOTSOFAR-1 SC, the card's literal command (stored 2026-11-29 card-default runs' commands), whole set.
   - sdm-sub4-30.4, sdm-sub4-0.32: AMI SDM, card arguments (max_batch_dur removed -> 36000), recordings EN2002b, TS3003a, ES2004a,
     IS1009a = the card composition's last sub-batch [12,16) of the full condition (same feature tensor as in the full card run).
   - ali-far-sub3-30.4: AliMeeting Far, card arguments, R8006_M8012, R8008_M8017, R8005_M8009 = last sub-batch [17,20).
   - sdm-3000-30.4: AMI SDM whole set with max_batch_dur=3000 in BOTH modes: exercises the patched oom_safe_feature_extraction
     (split path) against the official one end to end (not the card value; a code-path check only).
   Order: cu13 then cu12, each case default then patch (all 12 pairs; ~25-30 min GPU). EXCLUSIVE lease per step
   (flock large-gpu.lock flock dicow-second-gpu.lock nice -n 10 taskset -c 12-15), MemAvailable >= 12 GiB and disk >= 20 GB to
   start, guards MemAvailable >= 10 GiB and swap growth <= 1 GiB, PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True in both modes.
   Posteriors are written to /dev/shm by the official script and stored losslessly as predictions.pt.zst (disk budget <= 1 GB).
3. Criterion per pair, fixed now: EQUIVALENT iff (a) every recording's features are bitwise equal (valid frames and padded rows,
   same order, lengths, dtypes, batch shapes), (b) predictions and RTTMs identical (tools/nemo_compare_runs.py), (c) the NeMo scorer's
   DER/SCA/MAE (recipes/nemo_score.py) bitwise equal, and (d) the spy proves the default run executed only official code (torch.stft
   calls > 0, no lean function, audio on cuda) and the patch run executed the patch (lean featurizer bound on the instance, lean_stft
   = lean_power_sum = featurizer calls, official featurizer calls 0, torch.stft calls 0, test_batch 1, audio on cpu at
   process_signal). Full-set default runs are also compared with the stored runs of the same command (observer passivity). Links:
   default-run features vs the 02:xx check's lean_card/official_3000/official_card hashes for the same recordings. One attempt each;
   a failure (OOM, guard) is recorded and not retried. Whatever the outcome, the cu13 AMI/AliMeeting FIRST card sub-batch
   ([0,12) / [0,17), ~21 GiB unmodified) stays without an unmodified-default reference on this GPU; that limitation is reported.
4. Code diff: the patched functions against the official NeMo 9b3fd80 bodies (test_batch, process_signal, oom_safe_feature_extraction,
   FilterbankFeatures.forward/stft, torch.stft internals), each change classified as allocation/lifetime/device-placement only or
   possibly value-changing (STFT, padding, feature order, batch composition, precision/dtype, posterior, RTTM, scorer).
5. Mismatching conditions (DER outside 0.10 of the card in either stack, or SCA/MAE not equal to the card): cause analysis on
   EXISTING outputs only (A/B stacks, torch 2.8.0 runs, independent re-implementation runs, repeat/dither/postprocessing/count
   evidence); no re-run of the 24 conditions. Any targeted GPU re-run is registered by an amendment before it runs. Joint DER+SCA
   counts per stack and in both stacks, computed from the registered paper-faithful records (no environment chosen after the fact).
6. Decision basis for Strict equivalence (report to the coordinator; no approval procedure, no verdict-code change). Outputs:
   .artifacts/outputs/nemotron-equivalence-20261202/, evidence/inputs/nemotron-equivalence-20261202.json, Outcome block here.

## Registered 2026-12-02 10:15 KST: LS-EEND residual-gap analysis (LSE stream), two input/reader diagnostics before any run
Scope: find whether an officially grounded difference explains the paper-faithful residual (S=5: eval 20.993 vs 20.76, +0.233;
dev 21.451 vs 20.97, +0.481). Registered evaluator unchanged (metrics.py gen_ref, 10 ms, collar 0, median 1); the 100 ms
preliminary_DER is never adopted; S=4/5/8 paper-faithful runs are not repeated. A result can change only through a separate fix
registration that cites a new officially grounded error. Record: evidence/inputs/lseend-gap-20261202.json; outputs
.artifacts/outputs/lseend-gap-20261202/; script recipes/lseend_gap_20261202.py.
Facts measured before this registration (no inference; in-memory PCM, no 8 kHz file written):
- Our SoX is Ubuntu noble 14.4.2+git20190427-4build4. Its upstream tarball is byte-identical to the sox-14.4.2 release tarball
  (sha256 81a6956d...); the 30 Debian patches touch rate/dither numerics nowhere (effects_i_dsp.c malloc->calloc + NULL check,
  fft4g.c size guards). A SoX 14.4.2 built here from the release tarball gives PCM identical to our files on 34/34 meetings;
  the Kaldi s5c chain (`sox f -t wav - remix 1 | sox -R -t wav - -c 1 -b 16 -t wav - rate 8000`) is identical on 34/34 full
  meetings (previously a 2 s excerpt). SoX -V3 chain for all builds: input -> rate -> dither -> output.
- The lineage pins no SoX version: Hitachi tools/Makefile and environment.yml install none (Kaldi uses the system package).
  The other code family is SoX 14.4.1 (system package of e.g. Ubuntu 16.04 and CentOS 7); its rate.c was rewritten in 14.4.2
  ("'Rate' now much faster", ChangeLog). 14.4.1 built here from sox-14.4.1.tar.gz (sha256 9a8c2c6f...) with the same Hitachi
  command differs from our PCM in 148.8 M of 539.4 M samples (mostly +-1 LSB; RMS 0.19-8.7 LSB per meeting; max 732 LSB).
- BUT AMI-diarization-setup full history: the per-meeting only_words RTTMs are unchanged since 126863e (2020-12-23); 5a7aeca
  (2023-10-17) only added concatenated files. Any clone the authors could have used gives our reference.
Diagnostics (installation A env + tree, S = 5, both splits; reported whatever the values, never replacing a result, never
selected; the status does not depend on them):
- D1 "SoX 14.4.1": wav.scp line `<uid> <sox-14.4.1> -R -t wav - -t wav - rate 8000 < <16 kHz Mix-Headset> |` (official
  kaldi_data pipe branch -> float32 reader); no audio written to disk.
- D2 "pipe control": wav.scp line `<uid> cat <paper-faithful 8 kHz WAV> |` (same pipe/float32 branch, our SoX 14.4.2 PCM).
  SoX-version effect = D1 - D2; reader-precision effect (float32 pipe vs float64 file; Kaldi pipe wav.scp is a lineage form) =
  D2 - paper-faithful. Both reported with miss / false alarm / confusion, oracle-SAD rows and per-meeting values.
Why only as diagnostics: no official source names a SoX version, so neither family is more official; the numbers bound what an
unknowable version or reader difference can contribute. Resources: CPU only (`nice -n 10 taskset -c 12-15`), <= 4 processes,
a process starts only while MemAvailable > 16 GiB; new disk <= 1 GB for this stream (runs ~20 MB each), stop below 20 GB free;
no GPU.

## Amendment 2026-12-02 10:16 KST to "Registered 2026-12-02 10:10 KST: Nemotron patch equivalence vs unmodified default path (NEM)" (lease grouping only)
The first pair (cu13 ali-far-sub3-30.4) runs with the per-step queue: default 10:14 (exit 0, 10 s, observer record complete), patch
waiting. Between the two steps another stream's queued `flock -w 600` step (SPX probe) took the large-gpu lease, so per-step release
interleaves every run. The remaining 11 pairs run in the registered order with ONE EXCLUSIVE lease hold for the block
(recipes/nemotron_equivalence_20261202_gpu_block.sh sha256 1f727c68...; same tool, same runs, same guards checked before every run,
expected <= 30 min; GPU priority of this stream until ~11:15 per the coordinator). Nothing else changes.

## Registered 2026-12-02 10:19 KST: SPATEX fixed-4 INDEPENDENT RETRAIN (reduced scale) with a training compatibility overlay (amends the 02:17 plan and its 03:55 HARDWARE-BLOCKED outcome; nothing trained yet)
User decision (10-hour directive, 2026-12-02): a training compatibility patch outside the official tree is allowed if it is proven
numerically equivalent; a reduced-scale retrain is allowed and labelled as such. Measured before this registration (records in
.artifacts/outputs/spatex-fixed4-retrain-20261202/memprofile and .../equivalence; tools in tools/spatex_fixed4_compat/):
- OOM cause (official model, micro-batch 1 = one 2-s scene in 8 microphone slots, AMP fp16, exclusive lease, memory history on):
  every DeFTAN block keeps 2,762 MiB of autograd activations alive (identical for blocks 0-3; 6 blocks -> 16.2 GiB) on top of
  0.7 GiB for encoder/TAC; the forward dies inside block 4 (5th of 6) at 14.5 GiB allocated. network_DeFTAN2.py:485 (the q/k/v
  .float() copy, 128 MiB) is only the allocation that crossed the limit. Live memory at the OOM by allocating line:
  InverseDenseBlock1d conv stacks (:375) 3.06 GiB, co-attention einsum / masked logit aggregation / softmax (:503-508) 3.4 GiB,
  FeedForward (:536-538) 2.9 GiB, PreNorm LayerNorm (:412) 0.66 GiB, TAC blocks 0.8 GiB, q/k/v casts (:481-496) 1.3 GiB.
  Shapes: intra attention 1,040 sequences x 126 tokens, inter (co-)attention 1,032 x 127, logits [B,8,129,4,127,127] fp32.
  Optimizer/gradients are negligible (4.356 M parameters: weights+grads+Adam ~70 MB). Hence: AMP (already on) and gradient
  accumulation (micro-batch 1 already) cannot help; removing the .float() copies would save < 0.3 GiB per block; a fused
  SDPA kernel cannot express the microphone-averaged co-attention logits without reformulating the math. The activation memory
  itself must not be kept -> per-block activation checkpointing.
- Overlay: tools/spatex_fixed4_compat/overlay.py re-binds, at run time only, DeFTANblock.forward_multichannel so that in a
  grad-enabled training forward the UNCHANGED official block function runs under torch.utils.checkpoint (non-reentrant,
  preserve_rng_state=True; recompute in backward). train_overlay.py applies it and runs the official src.training.train via
  runpy (all official arguments; optional per-process memory fraction; optional clean exit after N checkpointed epochs).
  The official tree stays byte-identical (git clean at 9d0cd2d5; sha256 checked before/after each step).
- Equivalence (tools/spatex_fixed4_compat/equivalence.py, same initial weights, same real training items, same RNG seed,
  dropout active, input cropped to 4,000 samples so that the unpatched model fits): fp32: loss and output bitwise equal,
  gradients bitwise equal on 708/737 parameter tensors, max per-tensor relative L2 difference 3.4e-7 = the unpatched model's own
  run-to-run floor (3.6e-7, same 708/737); AMP fp16: loss, output and all 737 gradient tensors bitwise equal.
  Peak at full size (2-s scene): micro-batch 1 4.83 GiB, micro-batch 2 9.62 GiB allocated (official: > 15.47 GiB).
- Throughput probe (official trainer through the overlay, L lease, cap 11.0 GiB): micro-batch 1 0.79 s per scene, micro-batch 2
  0.82 s per scene; segment peak 8.5 GiB allocated / 9.4 GiB reserved (the full validation at eval batch 8 dominates).
Plan (fixed now):
- Config: .artifacts/outputs/spatex-fixed4-retrain-20261202/run/config.json (sha256 c9df7ee9...) = configs/spatex_fixed4.json
  (release) with only: data paths, n_workers 64 -> 3 (loader processes; CPU guard taskset 12-15), gradient_accumulation_steps 8
  (micro-batch 1 = the release's per-rank batch on 8 GPUs; update = mean of the same 8 per-sample gradients, official option,
  amendment 03:46). Everything else as released: Adam 5e-4, AMP fp16 (init scale 1024), clip 0.5, train seed 230, validation
  seed 42, 1,000 dev-clean validation scenes, eval_batch_size 8, fix_lr_epochs 50 (so the LR is the constant 5e-4 throughout).
- Reduced scale: one release epoch (10,000 scenes) takes ~2.2 h here and a lease segment may hold the GPU <= 60 min, so the epoch
  is shortened with the OFFICIAL --n_train_items 3599 (3,600 micro-batches = 3,600 freshly simulated scenes = 450 optimizer
  steps per epoch; scenes are drawn per (seed, epoch, index) as in the release). Exactly 3 epochs (0, 1, 2), fixed now, not
  extended or shortened because of any validation value; one segment = one process = one epoch + full validation + official
  checkpoint <epoch>.pt, then exit; next segment resumes with the official --start_epoch. Total 10,800 scenes, 1,350 optimizer
  steps (release: 99 epochs x 10,000 = 990,000 scenes, 123,750 steps; this is 1.09 %). Driver recipes/spatex_fixed4_retrain_20261202.sh,
  outputs .artifacts/outputs/spatex-fixed4-retrain-20261202/run. GPU: L lease (large-gpu.lock), per-process cap 0.711 x 15.47 =
  11.0 GiB, expandable_segments; ~2.7 GPU-hours. Guards: MemAvailable >= 10 GiB and free disk >= 21 GB before each segment.
- Checkpoint selection (fixed now, release rule): the epoch with the highest validation SI-SNRi (base_metric
  scale_invariant_signal_noise_ratio_i, 1,000-scene dev-clean validation, seed 42); exact tie -> the later epoch (the release
  trainer flags the latest epoch equal to the maximum). No test-set number is ever used for selection.
- Evaluation, once, of the selected checkpoint only: the same official commands as the variable-array runs of 01:42 on the
  released 1_4ch_fixed set: run_testsets --paper_metrics --detailed (experiment folder = release spatex_fixed4.json byte copy +
  the selected checkpoint, untracked under experiments/ like spatex_variable), and eval_doa_preservation offsets 0, -5, 5, -10, 10,
  -15, 15 (--max_n_mics 8, --batch_size 2, the existing 1_4ch_fixed SRP-PHAT label cache of installation A). It needs > 11 GiB at
  eval batch 8 (12.4 GB board for the variable runs), so it runs under the EXCLUSIVE lease (~30 min). Reported against the paper's
  fixed-4 cells (Table 3 SI-SNRi 13.22, dIPD 0.627, dITD 4.75; Figure 2 SI-SNRi 13.2384 / DOA drift 2.0696 and cue errors 5/10/15)
  and per scene against the authors' archived pact_fixed4 export, with absolute differences, steps/data done vs the paper's and
  the remaining compute. Label: "INDEPENDENT RETRAIN (reduced scale), not the authors' fixed-array checkpoint". It never enters
  the Strict table or master_evaluation.csv, and the variable-array (85.pt) results are never labelled as the fixed-array model.

## Registered 2026-12-02 10:25 KST: PhaseCoder-1.5M independent retraining (P15) - paper-based data generation and training at reduced scale, evaluated like the 6M paper-faithful track (before any training step)
Label everywhere: "INDEPENDENT RETRAIN (reduced scale)" - our re-implementation of the paper's training data and recipe; NOT the
authors' 1.5M checkpoint (unreleased in every channel checked); never a Strict PASS; master_evaluation.csv untouched. Runner
recipes/phasecoder_1p5m_retrain_20261202.py, driver recipes/phasecoder_1p5m_train_20261202.sh, evaluation wrapper
recipes/phasecoder_1p5m_eval_20261202.py, independent re-scorer recipes/phasecoder_1p5m_rescore_20261202.py; outputs
.artifacts/outputs/phasecoder-1p5m-retrain-20261202/. Nothing below is chosen by an RSL2019 or LOCATA result.
1. Architecture: the PRISTINE official 7db2e47c phasecoder_model.py (SHA-256 asserted by tb.import_official) with the paper's
   Small row (v2 L1147: embed 256, 2 heads, FF 256, 2 blocks) = 1,533,253 parameters (asserted); official constructor
   initialisation (nnx.Rngs(params=0)); official utils.get_mag_phase_features (STFT 256/128; 4000 samples -> 33 frames) and
   microphone embedding (our vectorised copy asserted equal to arbitrary_mic_geometry_embeddings, max diff 9.5e-16). Training
   needs logits: forward_logits() repeats the pristine __call__ without the softmax. Check done before this registration
   (verify6m-cpu.json): the released 6M checkpoint through our construction + forward_logits gives azimuth/distance/elevation
   posteriors and the 256-d embedding bit-identical to the official eval_step on 2 x 24 LOCATA frames, and bit-identical to the
   stored paper-faithful run A posteriors. Found on the way: the working tree src/phasecoder carries a local edit (jnp.tile
   instead of the release's jnp.repeat for the microphone embedding); with it the posteriors differ by up to 0.67. The pristine
   release (repeat), used by every evaluation, is used for training.
2. Heads and labels (Appendix B; README:75-77; deep-search N2): azimuth grid linspace(-180, 180, 37) + no-source class 37;
   elevation atan2(z, d_xy) on linspace(-90, 90, 17) + class 17; distance linspace(0.1, 6.0, 12) + class 12 (> 6 m -> 6.0 m);
   nearest grid point; coordinates relative to the centroid of the microphones used. No-source = last class of each head: on
   all-zero input the released 6M model gives probability 1.00 to classes 37 / 17 / 12 (verify6m-cpu.json).
3. Data (paper Sec. 3.2; our choice where the paper is silent, with the reason):
   - Speech: LibriSpeech train-clean-100 (paper names no subset; the only training subset on disk), int16/32768, no level
     normalisation (SPHERE scales PCM by 1/32768 only, deep-search N10). Validation speech: 600 dev-clean utterances. test-clean unused.
   - Rooms: pyroomacoustics 0.10.1 ShoeBox, image-source method (paper: image-source simulator). Sides U[3, 10.5] x U[3, 10.5] x
     U[2.5, 5.0] m (paper: maxima only). RT60 target log-uniform on [0.08, 1.42] s: its mean 0.466 s matches the paper's mean 0.47 s
     and range with no free parameter. Frequency-flat absorption and image order from pyroomacoustics inverse_sabine (its documented
     recipe); if a room cannot realise the RT60, a new room is drawn for the same RT60. The paper's "13 wall materials" are NOT
     reproduced (deviation: the materials are unnamed; pyroomacoustics' 13-entry "Massive constructions and hard surfaces" list
     cannot give the stated RT60 range). Image order capped at 100 and one simulation per source (memory: at 10:19 the coordinator
     stopped uncapped workers at 1.2-5.5 GB RSS; capped peak 0.69 GB per worker); rooms that need a higher order lose late
     reverberation (fraction reported). RIRs cut where the remaining Schroeder energy is 60 dB down, at most 28,672 samples, float16.
   - Array: 8 microphones i.i.d. uniform in a ball of diameter U[7, 18] cm, centre >= radius + 0.1 m from walls (paper: 3-8 mics
     within a sphere of 7-18 cm diameter); every example uses a random subset of C of them in random order, C uniform on 3..8 per
     micro-batch of 128 (a subset of i.i.d. points is i.i.d.). Two sources per room, uniform in the room 0.1 m from the walls and
     >= 0.1 m from the array centre (paper's minimum distance); the second source spatialises the Stage-2 distractor.
   - Exact coordinate-frame augmentation (not in the paper; added because the RIR count is reduced): rotation about z by U[-pi, pi)
     and a y-mirror with p = 0.5 applied to microphone and source coordinates; the signals are unchanged (the wave equation is
     invariant under both), labels and microphone embeddings follow the new frame.
   - Snippets: 4000 samples (250 ms) at a uniform position inside a LibriSpeech utterance, convolved with all earlier speech
     (overlap-save FFT on the GPU; equals scipy fftconvolve to 3e-7 relative); no VAD inside utterances (the paper describes none).
     Speech dropout 5 %: all-zero input, no-source labels for all three heads.
   - Stage-2 distractors: ESC-50 (2,000 five-second clips from freesound.org, github karolpiczak/ESC-50 master zip sha256
     805afc61..., CC BY-NC; the paper's Freesound subset is unstated and FSD50K (~24 GB) exceeds the 3 GB disk budget). Folds 1-4
     training, fold 5 validation; 16 kHz, edge silence trimmed. Convolved with the room's second-source RIR, scaled to SNR U[-5, 15]
     dB against the reverberant speech power of the snippet (mean over channels); distractor dropout 5 %, speech dropout 5 %.
   - RIR ring instead of a fixed bank (disk budget 3 GB): shards of 64 rooms, room r seeded (20261202, r); at data step d the trainer
     uses shards [s - 31, s], s = 31 + floor(d / steps_per_shard); the CPU generator (3 workers, cores 0-2, nice 10) stays 8 shards
     ahead and deletes shards no restart can need. Micro-batches of data step d are drawn with a generator seeded (20261202, 1, d),
     so the data stream is a deterministic function of the step. Validation rooms: 64 rooms seeded 20261203, never trained on.
4. Training: loss = CE_azimuth + CE_elevation + 0.5 CE_distance (paper); AdamW = optax.adamw defaults (b1 0.9, b2 0.999, eps 1e-8,
   weight decay 1e-4; the paper names AdamW only); batch 512 = 4 micro-batches of 128, gradients averaged (8 x 64 only if 128 does
   not fit the 2.5 GiB cap; decided by the benchmark before training); float32.
   Stage 1 (clean): linear warm-up over 2000 steps from 0 to 1e-4, cosine to 1e-5 over a horizon H = S1 x 1.5M / 670k, stopped at
   S1 (the paper stopped at 670k of a nominal 1.5M-step schedule; the same fraction keeps the stop LR at ~6.25e-5).
   Stage 2 (distractors): S2 = round(S1 x 30k / 670k) steps; warm-up round(S2 x 2000 / 30000) steps from 0 to 1e-5, cosine to 9e-6;
   AdamW moments carried over from the Stage-1 checkpoint selected in item 6 (fresh moments only if that state was not kept).
   S1 is fixed from the GPU benchmark before the first training step and written to train/plan.json:
   S1 = floor(measured steps/s x 4.5 h x 3600 / 1000) x 1000. Reductions versus the paper: 1.5M RIRs -> the rooms the ring produces
   (reported); 670k + 30k steps -> S1 + S2; Freesound -> ESC-50; 13 materials -> inverse-Sabine absorption. Stage-1 cutoff: if
   Stage 1 is not finished at 17:15 KST (GPU lease contention), it ends at that step with its schedule unchanged and S2 is
   recomputed from the steps done.
   GPU: segments of <= 55 min, each `flock .artifacts/dicow-second-gpu.lock nice -n 10 taskset -c 6-7 <python> ... train`,
   XLA_PYTHON_CLIENT_MEM_FRACTION=0.16; checkpoint (parameters + AdamW state) every 2000 steps and at every segment end; resume =
   re-run recipes/phasecoder_1p5m_train_20261202.sh. A step-0 (random weights) validation is logged as a reference only.
5. Synthetic validation (fixed, seed 20261203): 512 examples per microphone count 3-8 (3,072), clean and noisy (ESC-50 fold 5)
   variants, every 2000 steps: total and per-head loss, azimuth MAE / Acc@10 (37-way argmax on examples with a source), detection
   recall, no-source accuracy on dropped examples, elevation and distance MAE.
6. Checkpoint selection (fixed now; never by an RSL/LOCATA result): Stage 2 starts from the Stage-1 checkpoint with the lowest clean
   validation loss (the paper's "stopped as the validation loss began to increase"); the evaluated model = the last Stage-2
   checkpoint (the paper reports the 2-stage model after its fixed 30k Stage-2 steps). If Stage 2 cannot run, the selected Stage-1
   checkpoint is evaluated, labelled "Stage 1 only". No other checkpoint is evaluated on real recordings.
7. Evaluation: registration 2026-12-02 01:59 items 2-12 unchanged (RSL2019 dev complete population and test 80; LOCATA Task 1+2,
   16 + 15 public NAO recordings, and Task 3; RAW and GAIN separately; 2/3 activity rule, WebRTC mode 0, mean over recordings,
   LOCATA = mean of dev and eval) through recipes/phasecoder_paperfaithful_20261202.py (unchanged, sha256 9e08425e...) with only the
   model object replaced and the output folder .../eval/ (wrapper recipes/phasecoder_1p5m_eval_20261202.py); CPU, installation A
   (env/phasecoder), B (env/phasecoder-independent) if time allows. Reported: primary MAE / Acc@10, coverage (recall of speech
   frames), all-speech Acc@10, single vs >= 2 active sources, false detections on non-speech frames, RTF (model compute / audio) and
   peak RSS. The primary metric is re-scored by recipes/phasecoder_1p5m_rescore_20261202.py (written separately from the
   registration text; on the stored 6M outputs it reproduces every primary value exactly). Paper values (Table 1, "PhaseCoder-1.5M
   Small", columns RSL dev, RSL test, LOCATA): 22.12 deg / 28.03 %, 27.77 deg / 45.73 %, 12.87 deg / 40.00 %. Outputs:
   research_baseline/paper_faithful/phasecoder_1p5m_20261202.csv (one row per Table 1 cell, track "INDEPENDENT RETRAIN (reduced
   scale)"), evidence/inputs/phasecoder-1p5m-retrain-20261202.json. Seen before: all evaluation recordings (6M runs); nothing
   about this model is tuned on them.

## Registered 2026-12-02 10:28 KST: SPATEX PAPER-FAITHFUL tolerance protocol (separate track; Strict criteria, verdict code and master table unchanged)
User decision (10-hour directive, 2026-12-02): a separate PAPER-FAITHFUL tolerance protocol is allowed; it never changes the
Strict criteria and never turns a Strict result into PASS. Disclosure: every value it is applied to (the 31 variable-array cells,
evidence/inputs/spatex-official-20261202.json, A = B) is already known, so this protocol is POST HOC by construction; it is fixed
here before it is applied, and every metric's difference is reported whatever the outcome.
Display precision of the paper (arXiv source main.tex: Table 1 rows "Shared (SPATEX)", Table 2, Table 3; Figure 2 values come from
the authors' archived CSV at full precision): SI-SNRi / SNRi 2 decimals (0.01 dB), PESQ 2 decimals, STOI 3 decimals, dIPD 3
decimals (rad), dITD 2 decimals (us; "6.00", "6.89", "5.00", "4.75"), dILD 3 decimals (dB), DOA drift 3 decimals (deg), Pres@5 1
decimal (percentage points). The paper defines dITD as GCC-PHAT "with a 125-us lag grid" (integer lags at 8 kHz, no interpolation).
Rule, per paper cell (A and B judged separately, both must be inside):
(a) Cells with a registered Strict tolerance (19: reference SI-SNRi, reference SNRi, Figure-2 SI-SNRi, DOA drift 0.10; STOI 0.01):
    the PAPER-FAITHFUL tolerance IS the registered value; nothing new.
(b) Continuous metrics without a registered tolerance (PESQ, dIPD, dILD) and the scene-count metric Pres@5: T = 10 display units
    of the paper's printed value, the same ratio the registered SI-SNRi/SNRi (0.10 = 10 x 0.01) and STOI (0.01 = 10 x 0.001)
    tolerances have to their printed precision: PESQ 0.10, dIPD 0.010 rad, dILD 0.010 dB, Pres@5 1.0 pp (= 5 of 500 scenes,
    10 of 1,000).
(c) dITD (integer-lag quantised: every pair value is a multiple of 125 us, a per-scene value a multiple of 125/P us for P valid
    pairs, and an argmax over 17 lags flips by a whole lag when the two highest GCC-PHAT values are nearly tied, so two equally
    valid executions of the same model differ by whole-lag flips): T = max(10 display units = 0.10 us, 3 x sd(D)/sqrt(N)), where
    D = per-scene dITD difference between two legitimate executions of the official model, data and metric on the condition's
    scenes: (1) the official GPU AMP batch-8 export of installation A (01:42 registration) and (2) a GPU fp32 batch-1 execution of
    the same official model, saved-testset loader and network.metrics (tools/spatex_ditd/ditd_diag.py, S lease <= 2.5 GiB,
    <= 10 min, all 500 scenes of each subset used by the condition); N = scenes in the condition (500; 1,000 for the pooled 9-10
    condition). 3 x sd/sqrt(N) is the 99.7 % band of the mean difference of two executions with independent per-scene flips.
    The comparison with the paper is not used to compute T. If execution (2) cannot be completed for a subset, D comes from the
    existing CPU fp32 pact.infer outputs (every 20th scene, 25 per subset, chosen by index on 2026-12-02 01:5x) and the cell is
    labelled "tolerance estimated from 25-scene samples".
(d) Output words: PF-INSIDE / PF-OUTSIDE per cell; a condition is PAPER-FAITHFUL PASS only if all its cells are PF-INSIDE in A
    and B. Any PF-INSIDE that rests on (c) is flagged JUDGMENT-DEPENDENT (dispersion-based tolerance, values known).
    The fixed-array (fixed-4) cells are not judged with this protocol: the authors' fixed-4 checkpoint is unreleased and only
    the variable-array 85.pt was evaluated; an independent reduced-scale retrain (registration 10:19) is reported with plain
    differences, never as these cells.
Outputs: evidence/inputs/spatex-paperfaithful-tolerance-20261202.json (per cell: paper, A, B, |diff|, T, basis, word), and an
Outcome block here. master_evaluation.csv, audit/, approved scope, verdict code and freeze files are not touched.

## Amendment 2026-12-02 10:52 KST to "Registered 2026-12-02 10:19 KST: SPATEX fixed-4 INDEPENDENT RETRAIN" (leases only; no training value known)
Coordinator GPU instructions (10:22, 10:49): the queued epoch-0 waiter was withdrawn at 10:23 for the Nemotron EXCLUSIVE block and
the driver restarted at 10:49:55 (epoch 0 holds the L lease since 10:49:55). The one evaluation of the selected checkpoint is split
by lease, commands unchanged: run_testsets (eval batch 8, ~12.4 GB) under the EXCLUSIVE lease with a 10-min hold limit, then the 7
eval_doa_preservation runs (2 parallel, ~4-5 GB each) under the L lease (recipes/spatex_fixed4_eval_20261202.sh). Independent
check of the overlay added before training: CPU fp32 (torch 2.8 CPU, 2,000-sample crop) loss, output and all 737 gradient tensors
bitwise equal to the unpatched model (.artifacts/outputs/spatex-fixed4-retrain-20261202/equivalence/cpu_fp32_mb1_2000.json).

## Outcome 2026-12-02 10:56 KST: Nemotron patch equivalence vs unmodified default path (NEM; registration 10:10, amendment 10:16)
Record evidence/inputs/nemotron-equivalence-20261202.json (sha256 a21161f3...; builder tools/nemotron_equivalence_record_20261202.py
8493cbfd...), runs and equivalence-summary.json (761602ba...) in .artifacts/outputs/nemotron-equivalence-20261202/ (613 MB),
code diff code-diff/patch-vs-official.diff (tools/nemotron_equivalence_diff_20261202.py a78d8051..., cu13 python, CPU).
GPU: EXCLUSIVE lease, first pair per step (10:14 default, 10:27:59 patch after the S lease freed), then one block 10:27:59-10:49:22;
24 runs, 21.8 GPU-minutes, all exit 0, no guard; peak allocated 9.061 GiB (unmodified NOTSOFAR-1 card path), patch <= 6.089 GiB.
1. Earlier comparisons (as registered in point 1): "10/10" = NOTSOFAR-1 SC patch == UNMODIFIED card default (unsplit batches) in
   both stacks; AMI/AliMeeting patch == UNMODIFIED path at max_batch_dur=3000 (+ cu12 stored unified-memory default features).
   "31/31" = patched card-composition runs == STORED max_batch_dur=3000 runs (not the unmodified default path).
2. New default-vs-patch, all 12 pairs EQUIVALENT under the registered criterion (features valid+padded bitwise, predictions and
   RTTMs identical, NeMo DER/SCA/MAE bitwise, spy): NOTSOFAR-1 SC 30.4 and 1.04 s whole set (160/160) in cu13 and cu12 (card
   literal command); AMI SDM last card sub-batch (EN2002b, TS3003a, ES2004a, IS1009a) at 30.4 and 0.32 s and AliMeeting Far last
   sub-batch (R8006_M8012, R8008_M8017, R8005_M8009) at 30.4 s, both stacks; AMI SDM whole set at max_batch_dur=3000, both stacks
   (patched split path: oom_safe 1 call, 15 sub-batches identical to the official formula). Spy: default runs called torch.stft
   (5 / 1 / 15 calls), bound FilterbankFeatures.forward, audio on cuda:0, official process_signal/test_batch; patch runs called
   torch.stft 0 times, bound lean_featurizer_forward on the instance, lean_stft = lean_power_sum = featurizer calls, official
   featurizer 0, test_batch 1, audio on cpu at process_signal. Full-set default runs are identical to the stored runs of the same
   command (NOTSOFAR-1 card-default runs of 2026-11-29, AMI 3000 runs): the observer is passive. Links: unmodified-default features
   of the AMI/AliMeeting last sub-batches == the 02:xx check's lean_card features of the full condition (4/4, 3/3, both stacks).
   Remaining limitation (unchanged): the first card sub-batch of AMI ([0,12)) and AliMeeting ([0,17)) needs ~21 GiB unmodified and
   has no unmodified-default reference in cu13 (cu12: feature level only, 2026-11-28 unified memory).
3. Code diff: test_batch/process_signal/oom_safe/FilterbankFeatures.forward changes are device placement, tensor lifetime,
   empty_cache and two unreachable-branch guards (offline normalisation, snip_edges); sub-batch logic verbatim. Two changes are
   re-implementations in the value-changing class: torch.stft -> the same ATen primitives (centre pad, padded window, as_strided,
   window product, _fft_r2c, transpose), and |X|^2 row by row (one IEEE add per element); both bitwise equal wherever compared.
   Checkpoint, dtype/precision, batch composition, posteriors, RTTM writer and scorer are the official code.
4. Mismatch analysis (existing outputs only; A/B as registered plus the stored torch 2.8.0+cu128 runs; nothing re-run): joint
   DER+SCA within tolerance A 14/24, B 15/24, both 12/24 (+MAE: same; all published metrics incl. subgroup DERs: 14 / 14 / 12).
   DER failures (AMI SDM 1.04/0.64/0.32, NOTSOFAR-1 SC 1.04/0.32) and the AliMeeting Far 0.64 B and NOTSOFAR-1 SC count failures
   vary with the CUDA/PyTorch stack (features equal across stacks; the paper value lies inside the three-environment range except
   NOTSOFAR-1 SC 30.4 count, where all environments over-count relative to the card by 1-4). AliMeeting Near 30.4 count: all three
   environments agree (19/20 vs 18/20) -> input definition (local headset mix). NOTSOFAR-1 MHM 1.04/0.64/0.32 counts: the local mix
   makes paired sessions identical, so only even totals are reachable and the card's 127/127/119 are odd -> input definition is a
   necessary cause. Feature extraction, precision (bf16 as the card), postprocessing, scorer and AMI/NOTSOFAR-1 SC inputs are
   excluded by existing evidence; GPU architecture is not separable on one GPU.
5. Strict: nothing changed or run. Decision basis reported to the coordinator (record field strict_decision_basis).

## Outcome 2026-12-02 11:05 KST: LS-EEND residual-gap analysis (registration 10:15): no officially grounded difference found; status unchanged
Record: evidence/inputs/lseend-gap-20261202.json (13 hypotheses: evidence, test, effect on DER, verdict); outputs
.artifacts/outputs/lseend-gap-20261202/ (pcm/, extent/, features/, decomp/, D1-sox1441/, D2-pipe-control/, tools/, downloads/, logs/;
148 MB); scripts recipes/lseend_gap_20261202.py, recipes/lseend_gap_20261202{,_d2}.sh, recipes/lseend_gap_20261202_record.py.
Timing note: the registration block was appended at 10:13 (heading says 10:15); the diagnostic driver started at 10:14:42, after the
append. After the coordinator's RAM limit (10:18, <= 2 LS-EEND processes) the two D2 processes were stopped at 10:19 (partial dirs
kept as D2-pipe-control/aborted-1019-run-*-S5) and D2 was re-run one process at a time after D1 (10:33-11:02); 0 failed jobs.
Diagnostics (S = 5, installation A, metrics.py 10 ms; never replacing a result; paper eval 20.76 / dev 20.97):
- D2 pipe control (our PCM, float32 pipe reader): eval 20.9920 / dev 21.4521 (oracle SAD 17.305 / 17.836). Reader effect vs the
  paper-faithful run (float64 file reader): -0.0006 / +0.0009; 18 / 20 changed decisions of 1.63 M / 1.74 M, max |logit diff|
  0.013 / 0.029 (a CPU proxy for small numerical differences such as GPU arithmetic).
- D1 SoX 14.4.1 (other code family; no official source names a version): eval 21.0645 / dev 21.4287 (oracle 17.351 / 17.813).
  SoX-version effect D1 - D2: +0.073 / -0.023 (949 / 708 changed decisions). It moves eval away from the paper and closes neither gap.
Other hypotheses (no inference): SoX 14.4.2 release build = our PCM 34/34 (Ubuntu git20190427 = 14.4.2 release + non-numeric
patches); Kaldi s5c chain = our PCM 34/34 full meetings; default rate settings in every lineage command; sources 34/34 Mix-Headset
16 kHz mono PCM_16; reco2dur = 8 kHz length 34/34, a Kaldi 6-digit reco2dur would move one 100 ms frame in EN2002d, reference speech
outside the extent 0.05 s / 0 s; RTTM times on the 10 ms grid (2 of 16,157 lines have 3 decimals); librosa 0.10.2.post1 gives
features bit-identical to 0.9.2 on 34/34; BUT only_words RTTMs never modified since 2020-12-23 (full history); pyannote.core 5.0.0 /
metrics 3.2.1 were the latest releases from 2022 until 2025-02, i.e. what an unpinned install before arXiv v1 gets; ami.ckpt
tensors match every model hyper-parameter of paper Sec. IV-B (FF 1024/2048, kernel 16, look-ahead 19, retention decay 0 = gamma 1).
Where the gap lives: 71 s (eval) / 152 s (dev) of scored error. The four SoX draws give eval sd 0.063 (paper 4.9 sd below their
mean) and dev sd 0.385 (2.0 sd), the dev spread coming from ES2011d (0.90 pooled points). Raw minus oracle SAD is 3.69 / 3.61 here vs
4.10 / 4.23 in the paper, while the oracle-SAD gap (+0.65 / +1.10) exceeds the raw gap, so the excess lies in speaker assignment
(confusion/overlap), not in speech detection (oracle rows use the local line-61 patch). IB4002 alone is 16.2 % of the dev error
(DER 70.3 %, one head carries all speakers, identical for every input and S; audio/reference alignment peaks at lag 0).
Conclusion: no new officially grounded error, so no fix is registered and no paper-faithful result is re-run. The residual remains
attributed to undisclosed or unknowable items (the authors' 8 kHz files: SoX version family and dither draw; Table VII checkpoint
identity; the max_speakers conflict; GPU arithmetic). Status unchanged: C IMPLEMENTATION COMPLETE, B PAPER-FAITHFUL (eval +0.233 /
dev +0.481), A STRICT MISMATCH; master_evaluation.csv, verdict code and frozen files untouched; no GPU used.

## Amendment 2026-12-02 11:11 KST to "Registered 2026-12-02 10:19 KST: SPATEX fixed-4 INDEPENDENT RETRAIN" (segment length only; no validation value known yet)
Measured after the start: while an S-lease job shares the GPU (my dITD check 10:58-11:08, then PhaseCoder 1.5M training from
11:08), the trainer runs at ~0.8 micro-batches/s instead of 1.27, so epoch 0 (3,600 scenes, running since 10:49:55, no
checkpoint yet) will take ~70 min instead of ~53 min. Epoch 0 is left to finish unchanged (stopping it would discard 20 min of
GPU work; the official trainer checkpoints only at epoch end); the overrun is disclosed. To keep later segments <= 60 min under
sharing, epochs 1 and 2 use --n_train_items 2399 (2,400 scenes = 300 optimizer steps each). Total planned: 3,600 + 2 x 2,400 =
8,400 scenes, 1,050 optimizer steps (0.85 % of the release's 123,750). This is a resource decision fixed before any validation
number exists; epoch count (3), selection rule, data stream (per (seed, epoch, index)) and everything else are unchanged.
Implementation: the driver now takes the per-epoch item count from items_for() and can wait for a running trainer pid
(SPATEX_WAIT_PID); the old driver shell is stopped (its trainer keeps running) and the new driver resumes from epoch 1 after
0.pt exists.

## Outcome 2026-12-02 11:12 KST: SPATEX PAPER-FAITHFUL tolerance protocol applied (registration 10:28; record evidence/inputs/spatex-paperfaithful-tolerance-20261202.json)
Command: python3 -I recipes/spatex_paperfaithful_20261202.py (reads research_baseline/paper_faithful/spatex_official_20261202.csv,
the installation-A per-scene exports and the dITD second execution; no inference). 31 variable-array cells (85.pt), A = B:
- (a) 19 cells with a registered tolerance: all inside in A and B (unchanged facts; largest |diff| 0.0200 dB, 2-8 unmatched SI-SNRi).
- (b) PESQ 3.4116 / 3.6465 (paper 3.41 / 3.65, |d| 0.0016 / 0.0035, T 0.10); dIPD 0.6162 / 0.6145 / 0.6078 (0.614 / 0.615 / 0.604,
  |d| 0.0022 / 0.0005 / 0.0038, T 0.010); dILD 0.1651 / 0.2035 (0.165 / 0.203, |d| 0.0001 / 0.0005, T 0.010); Pres@5 90.8 / 96.9
  (90.4 / 97.0, |d| 0.4 / 0.1 pp, T 1.0): all PF-INSIDE.
- (c) dITD: 4ch fixed 5.2917 vs 5.00, |d| 0.2917, T = 3 sd(D)/sqrt(500) = 0.544 from the GPU fp32 batch-1 execution of all 500
  scenes (D non-zero on 13 scenes): PF-INSIDE, JUDGMENT-DEPENDENT. 2-8 matched 6.2685 vs 6.00, |d| 0.2685, T = 1.146 (estimated
  from 25-scene CPU samples; the GPU leg reached 290/500 scenes in its 10-min S-lease window, where it gives 0.926): PF-INSIDE,
  JUDGMENT-DEPENDENT. 9-10 unmatched 7.3542 vs 6.89, |d| 0.4642, T = 0.166 (estimated from 25-scene CPU samples of 9ch_unmatch and
  10ch_unmatch; GPU leg not reached): PF-OUTSIDE.
Result: 30/31 cells PF-INSIDE; conditions PAPER-FAITHFUL PASS: 4ch fixed (dITD judgment-dependent), 2-8 matched (dITD
judgment-dependent, sample-estimated tolerance), 2-8 unmatched, 9-10 matched, cue error 5/10/15 deg; 9-10 unmatched PAPER-FAITHFUL
NOT PASS (dITD only). The 11 fixed-array cells (Table 3 fixed-4 row, Figure 2 fixed-array curve) are not judged: they need the
unreleased authors' fixed-4 checkpoint. Strict: unchanged, nothing becomes Strict PASS; master_evaluation.csv, registers, approved
scope, verdict code, freeze files untouched. Earlier audit findings (audit/reaudit-spatex/VERDICT.json): SPX-M3 resolved (released
WAVs), SPX-M4 resolved for this track (paper_faithful/post_hoc_decisions_20261202.json; frozen Strict register unchanged), SPX-M1
partly resolved (eval_doa_preservation registered before the released-data runs; still post hoc w.r.t. CE1; Strict adoption open),
SPX-M2 unchanged for Strict by user decision (addressed only by this separate protocol); SPX-m3 confirmed and explained (dITD block).

## Outcome 2026-12-02 11:12 KST: SPATEX dITD gap analysis (record evidence/inputs/spatex-ditd-20261202.json)
Tools: tools/spatex_ditd/ditd_diag.py (per-pair GCC-PHAT detail, official model/loader/metric), ditd_summary.py,
recipes/spatex_ditd_20261202_evidence.py; GPU only in one S-lease window 10:58:33-11:08:33 (cap 2.5 GiB, peak 1.19 GiB).
- Metric implementation: on fixed waveforms (CPU fp32 outputs of 7 x 25 scenes + released targets, 4,856 pairs x 2 sides) numpy
  f64/f32, scipy f64 and torch CPU f32 give the official lag on every pair (0 changes); cuFFT vs CPU on the same tensors: 0 of
  6,000 (1_4ch_fixed, 500 scenes) and 0 of 7,798 (3_var_match partial). Exact ties at the maximum: 0 everywhere, so the argmax tie
  rule (first maximum in torch 2.4.1/2.8 and numpy, documented) never acts. No interpolation in code or paper ("125-us lag grid");
  fs 8000 and +-8 lags hard-coded; metric code identical between the authors' archive commit 9f9f2b5 and 9d0cd2d5; aggregation
  (pairs -> scene -> subset) reproduces both our table and the authors' printed 5.00 / 6.00 from per-scene values.
- Execution numerics are the whole gap: on 1_4ch_fixed the GPU fp32 batch-1 execution of the released scenes equals the authors'
  per-scene dITD on 500/500 (mean 5.0000004 = paper 5.00), and so did CUDA AMP batch 2 and CPU fp32 batch 8 on the CE1 scenes
  (2026-11-28 records); the release-default CUDA AMP batch 8 differs on exactly 13 scenes, each by whole lag quanta (+0.2917).
  On 3_var_match the authors are closer to AMP batch 8 (278/290 of the first 290 scenes equal) than to fp32 batch 1 (249/290).
  Over the three subsets with author per-scene data our values are higher in 19 and lower in 15 differing scenes.
- Conclusion: no data, code, FFT, tie-breaking, interpolation, sampling-rate or aggregation difference; no difference of the
  official code or environment that could be fixed. Nothing was changed; the release-default batch 8 AMP result stays (batch 2 or
  fp32 is NOT adopted for 1_4ch_fixed, that would be choosing a setting by its agreement with the paper).

## Amendment 2026-12-02 11:13 KST to "Registered 2026-12-02 10:19 KST: SPATEX fixed-4 INDEPENDENT RETRAIN" (epoch count; no validation value known yet)
With GPU sharing, epoch 0 alone holds the L lease ~77 min (ends ~12:07); three epochs plus evaluation would hold GPU leases ~4.3 h,
well over this stream's ~3 h budget, and the PhaseCoder LLM stream has L priority from ~13:00. The run is therefore fixed now at
2 epochs (0: 3,600 scenes; 1: 2,400 scenes) = 6,000 scenes, 750 optimizer steps (0.61 % of the release's 123,750). Decided on
lease time only, before any validation number exists; selection rule unchanged (best of the 2 validation SI-SNRi values).

## Registered 2026-12-02 12:14 KST: PhaseCoder spatial LLM, substitute system (PLLM) - SUBSTITUTE LLM, NOT PhaseCoder's Gemma system; reduced-scale retrain (before any training step)
User directive 2026-12-02 (10-hour directive): paper-based independent re-implementation and retraining approved, kept apart from
official assets. Track label everywhere: "SUBSTITUTE LLM, reduced-scale retrain". Never a Strict PASS; the official Gemma system
stays BLOCKED. Outputs .artifacts/outputs/phasecoder-llm-20261202/ (scripts/, data/, ckpt/, eval/, logs/, checks/).
1. Official system: google/gemma-3n-E4B-it and gemma-3n-E2B-it config.json HTTP 403 with the user's token at 10:02:47 KST
   (access/hf-access-check.txt; licence not accepted - user action; no mirror, no other account). Projector, LoRA, BSA/ESA ids
   and QA sets unreleased (official-search-20261202.json). -> "PhaseCoder full LLM system (official)" = BLOCKED.
2. Substitute LLM: ibm-granite/granite-speech-3.3-2b @ 4ac2f02f413c (Apache-2.0, not gated; 4 shards 6.02 GB, sha256 = LFS oids,
   model/.../sha256.txt), transformers 4.55.0 GraniteSpeech (env/dixtral-gpu, read only: torch 2.8.0+cu128, peft 0.17.1).
   LLM granite-3.3-2b-instruct, 40 layers, hidden 2048 (= the paper's D); own audio encoder (16-layer conformer + 2-layer Q-former
   projector, ~10 audio tokens/s). Reason: ungated, permissive, audio-capable, D = 2048, bf16 weights 6 GB fit LoRA training in the
   11 GiB L lease and the 7 GB disk cap. Not chosen: Qwen2-Audio-7B, Voxtral-Mini-3B, Phi-4-multimodal (weights 9-16 GB exceed
   the lease/disk), Qwen2.5-Omni-3B (research licence). Its shipped speech LoRA (r=64 on q,v, enabled whenever audio is input) is
   merged into the frozen bf16 weights (W += 0.5 B A in fp64); smoke check: same greedy transcript of a dev-clean utterance, last-logit argmax equal, max |logit difference| 0.13 (bf16).
3. Kept from the paper (Sec. 3.3): frozen official PhaseCoder-6M (released checkpoint, unmodified loader/features/eval_step,
   state digest 43c5b6ac... = Track B), run on the GPU (JAX default matmul precision) for every split
   used by the LLM, on 250 ms (4000-sample) windows at a 160 ms (2560-sample) hop, scene zero-padded to 30 s
   -> 188 spatial tokens; windows inside the padding are the all-zero window (computed once per scene); 256-D embedding (CLS output
   of eval_step); 2-layer MLP projector from scratch (Linear 256->2048, GELU, Linear 2048->2048); sequence
   [system][user: BSA, 188 spatial, ESA, audio tokens, user prompt][assistant], BSA/ESA = <|start_of_plugin|> 49157 /
   <|end_of_plugin|> 49158 (reserved, unused by Granite Speech; their embeddings stay frozen); LoRA r=8, alpha=16, dropout 0.1 on
   q,k,v,o,gate,up,down of all 40 LLM layers (14.0M parameters; projector 4.7M); audio encoder frozen; Appendix D system prompts
   and user-prompt variations verbatim (data/prompts-appendixD.json extracted from the v2 LaTeX source); CE on the answer tokens
   (+ end-of-text); batch 1 x 8 accumulation; AdamW; each stage starts at lr 4e-5, linear decay to 0, no warm-up; the paper's 5
   stage task mixtures (Appendix C). Training mono = original LibriSpeech segments concatenated (dropped speaker = silence);
   evaluation mono = mean of all channels + 10 dB (Sec. 4.2). Platform note (checks/cpu-vs-gpu-encoder.txt): the same official
   encoder on CPU vs GPU differs in speech windows (mean |d| 0.038, azimuth / distance / elevation argmax agreement 95.5 / 82 /
   94 %; GPU 'highest' precision does not change this; GPU reruns repeat to 6e-5), so val and RSL, first embedded on CPU, were
   re-embedded on GPU before training (CPU files kept as *-cpu); the CPU route stays the paper-faithful encoder track.
4. Data (ours where the paper is silent; specs data/specs-*.jsonl, stats data/specs-stats.json): LibriSpeech-PC transcripts
   (OpenSLR 145 manifests, CC BY 4.0, sha256 96d4eae2...), utterances 1-15 s; two utterances of different speakers concatenated
   without overlap (scene <= 30 s); pyroomacoustics 0.10.1 image-source shoebox rooms U(3,10.5) x U(3,10.5) x U(2.5,5.0) m, RT60
   Gamma(4, 0.47/4) clipped 0.08-1.42 s via inverse Sabine; 8 microphones uniform in a ball of diameter U(7,18) cm (spacing >= 1 cm),
   centroid >= 0.5 m from walls; sources >= 0.3 m from walls, 0.3-6.0 m from the centroid; each reverberant source image scaled to
   the dry utterance's RMS (mean over channels; level-preserving, keeps DRR and inter-channel level); no noise; 5 % of scenes drop
   one or both speakers (one/both 50/50). Labels (Appendix B, atan2 about the centroid): azimuth 0-360 (0 = +x = right, 90 = front,
   counter-clockwise), elevation as the polar angle 0-180 (090 = horizontal; Appendix D/I outputs), distance in decimeters; targets
   snapped to the Appendix D lists (10 deg azimuth/elevation, 12 distance values linspace(0.1, 6.0, 12) m); field names as the
   system prompts (distance_meters_k, decimeter values). Task 2: 10 categories uniform, single-speaker categories on 1-speaker
   scenes, exactly balanced yes/no by rejection sampling, thresholds 0.5-5.5 m / 20,30,45,60,90,120 deg, regions left 90<az<270,
   right az<90 or >270, front 0<az<180, back 180<az<360 (Appendix D Task 4 context). Task 4: 10 categories uniform; 'specific'
   questions target an audible speaker, or with p 0.2 an empty location (>= 90 deg / >= 1.5 m away -> 'none'); area questions
   with two matching speakers re-drawn; comparisons need two audible speakers, else 'none'.
   Train: train-clean-100 (251 speakers), 3,000 two-speaker scenes each used for one T1, one T3 and one T4 example (scene sharing
   between tasks: disk cap) + 2,400 Task-2 scenes = 5,400 scenes, 11,400 QA (paper: <= 5,000 per task, unshared). Validation:
   dev-clean 32 per task. TEST (generated 10:15 KST with seed 2026120203, before any training; data/specs-test.jsonl sha256
   2eb26c48...): test-clean, 39 speakers disjoint from train/val (asserted), 512 unseen examples per task, separate scenes per task.
   RSL2019 QA (phase A seeded 10:30, before training; scripts/pllm_rsl.py): 360 recordings (4-channel dev population, 1-5 s,
   6 speakers, 30 phrase indices), 576 two-recording scenes shared by T1/T3/T4 + 576 T2 scenes; truth azimuth = file-name angle
   (recording authors' axes, as the paper-faithful encoder evaluation), elevation 90 (assumed level), distance 1.0/1.5 m;
   encoder input RAW, ReSpeaker MIC1-4 geometry. Transcripts: no Gemini -> DiCoW v3.3 (local copy, Whisper-large-v3-turbo based,
   CPU, greedy, all-target STNO; independent of granite) per recording; the 30 phrases = per-phrase-index consensus (word-level
   medoid of the transcripts; the exact-string mode was replaced before any evaluation because its agreement was 0.15-0.3); recordings matched with difflib.get_close_matches (cutoff 0.6), unmatched recordings and every scene
   containing one discarded; first 512 surviving examples per task in the seeded order. Built 11:38
   (before training): 355/360 recordings matched (23 to a phrase other than their file-name index), 1,024 scenes kept, 512 per
   task (data/specs-rsl.jsonl sha256 cc5b60fa..., rsl-transcripts.json). Reference noise (ASR consensus, no TIMIT text) affects
   baseline and SFT alike and is a stated limitation.
5. Reduced scale (deviation): stage lengths = paper x 0.185 -> 370 / 278 / 278 / 555 / 555 = 2,036 optimizer steps = 16,288 example visits (per task T1 4,667 / T2 3,881 / T3 2,661 / T4
   5,079; unique examples 3,000 / 2,400 / 2,661 / 3,000; paper 11,000 steps = 88,000 visits) with the paper's per-stage task shares; per-task pools consumed in a seeded order. Gradient checkpointing,
   frozen bf16 backbone, PEFT LoRA (fp32 adapter/projector weights, bf16 autocast), grad-norm clip 1.0, AdamW betas (0.9, 0.999),
   eps 1e-8, weight decay 0.01 (paper silent on these). Segments <= 55 min under the L lease capped at 11.0 GiB
   (torch.cuda.set_per_process_memory_fraction); resume checkpoint stores Adam moments in bf16 (disk cap). Measured before
   training (checks/smoke.json, logs/smoke.jsonl): ids 1,440 = system + BSA@992 + 188 spatial + ESA@1181 + 120 audio tokens (11.8 s) + prompt + 118 answer tokens; inputs_embeds (1440, 2048); one forward+backward 0.94 s, peak 6.28 GiB, finite gradients on projector and LoRA; 3 optimizer steps (8 examples, ~10k tokens each; dev-clean stage-1 data, nothing saved) 5.6-6.5 s per step, peak 6.42 GiB, loss 6.16 -> 2.06; mean tokens per example T1 1,369 / T2 657 / T3 1,589 / T4 869 -> 0.570 ms per token. Expected GPU time 2.96 GPU-h in 4 segments (sizing rule fixed before training: the largest stage scale on a 0.005 grid whose expected time <= 3.0 h, chosen below the ~4 h allowance so that evaluation fits under L-lease interleaving; plan.json sha256 f93e8ab6...).
6. Checkpoint rule (fixed now): THE model = the checkpoint at the end of stage 5 (ckpt/resume.pt with state.done). Validation
   loss (dev-clean, teacher forced) is logged after each stage and only reported; nothing is selected on validation or test.
7. Evaluation, never mixed: "baseline" = the released model (speech LoRA merged), same system/user prompts and mono input, NO
   spatial tokens (the paper's "Gemma (Baseline)" row); "SFT" = the registered checkpoint with spatial tokens. Greedy, <= 1024 new
   tokens, batch 16 with left padding (+ 32 examples at batch 1 for single-stream RTF). Metrics (scripts/pllm_score.py docstring):
   T1/T3 localization MAE over slots _1/_2 matched to the chronological sources (PRIMARY; best assignment secondary), azimuth
   circular, elevation |pred - polar|, distance |dm/10 - m|, with coverage, exact source-count accuracy, all-none rate on 0-speaker
   scenes, slot misses/false alarms; T2 accuracy (first word yes/no); T3 WER on the concatenated transcript_1/2 (whole output if
   no transcript_ field) vs the audible references; T4 WER on speaker targets (first [...] content); WER normalisation: lower case,
   hyphens -> space, keep [a-z0-9'], strip edge apostrophes; outputs with WER > 3.0 filtered (counted), mean and median;
   T4 accuracy (ours; the paper does not define it) = attributed outcome (none / audible speaker with the lowest WER) equals the
   target. RTF = LLM-stage wall time / audio duration; spatial-token extraction timed separately; peak VRAM = max allocated.
   Independent re-scoring by scripts/pllm_score_independent.py (own parser, normaliser, edit distance; no shared code), compared
   number by number. Not run: Gemma (2-stage) and Gemini rows (no Gemma licence, paid external service).
8. Reporting: evidence/inputs/phasecoder-llm-20261202.json; research_baseline/paper_faithful/phasecoder_llm_20261202.csv, one
   row per cell of the paper's LLM table (v2 Table 3, Synthetic and RSL2019 x Task 1-4 columns) with paper value, ours, abs
   diff, track label. Reference floor of the answer format (perfect labels scored against the continuous truth, test split):
   azimuth 2.49 deg, elevation 2.56 deg, distance 0.135 m (checks/scorer-selftest-A-test.json; scorers A and B agreed to 7e-15 on
   perfect and perturbed synthetic outputs). Scorer A runs in env/dixtral (jiwer 2.5.2, rapidfuzz 2.13.7), B in plain python3.

## Outcome 2026-12-02 15:22 KST: PhaseCoder-1.5M independent retraining (P15) - registered model did not learn localization
As registered 2026-12-02 10:25 (record evidence/inputs/phasecoder-1p5m-retrain-20261202.json, table
research_baseline/paper_faithful/phasecoder_1p5m_20261202.csv, 12 rows, every row labelled "INDEPENDENT RETRAIN (reduced scale)" and
"registered model; synthetic validation azimuth at chance - training did not learn localization"). Never the authors' checkpoint,
never a working 1.5M PhaseCoder, never a Strict PASS; master_evaluation.csv untouched. Component (2) stays INCOMPLETE.
- Changes after the registration, none after any training step: 10:58 the first GPU bench compiled for > 9 min (XLA Triton GEMM
  autotuning on 2 cores) and was stopped before training; all GPU runs then used XLA_FLAGS="--xla_gpu_enable_triton_gemm=false
  --xla_gpu_autotune_level=0" and cores 3-7 (generator 0-2). 10:2x the queued S-lease bench was withdrawn for the Nemotron block.
  11:1x load_esc copies its clips (identical data, lower RSS). Registered fallback used: Stage 2 started with fresh AdamW moments
  because only the latest optimizer state is kept and the selected Stage-1 checkpoint was not the latest.
- Training (S lease only, 5 segments 11:08-14:59, 3.77 GPU-hours of segment time, ~7.0 steps/s, peak 1.60 GiB of the 2.48 GiB cap):
  plan by the registered rule S1 = 99,000 (cosine horizon 221,642), S2 = 4,433 (warm-up 296), 276 steps per ring shard; 103,433
  steps x 512 = 52.96M snippets from 25,984 rooms / 51,968 RIRs (RT60 target mean 0.4705 s, range 0.08-1.42; 17.5 % of rooms
  image-order-capped; validation rooms: uncapped ones realise the target RT60, median measured/target 0.99). Stage-1 selection
  (lowest clean validation loss): s1-084000 (6.591); evaluated model s2-004433 (params sha256 ae4375ae...).
- Synthetic validation: azimuth at chance in every one of the 57 evaluations after step 0 (clean MAE 88.0-92.1 deg, Acc@10 4.4-6.5 %);
  azimuth CE 3.42 = 0.95 ln 36 throughout (no-source on dropped examples 100 % correct); distance learned (MAE 2.54 -> 1.45 m);
  elevation only its prior (~21 deg); Stage 2 lowered only the noisy loss (9.88 -> 7.09).
- Diagnosis (coordinator 15:0x; synthetic data only, no RSL/LOCATA): the RELEASED 6M checkpoint on the same fixed validation set
  (identical wave SHA-256) localises: clean azimuth MAE 26.7 deg / Acc@10 64.6 %, by microphone count 3: 92.0/7.0, 4: 20.0/66.5,
  5: 13.9/73.2, 6: 13.6/77.6, 7: 10.8/81.1, 8: 9.8/82.4 (the paper's Appendix G trend, 3 mics failing; paper 80.2, 10.3, 5.7, 4.2,
  3.3, 3.0 deg on its own set), elevation MAE 6.3-9.7 deg for >= 4 mics; noisy 34.0 / 48.0 %. SRP-PHAT on rendered training
  examples recovers the labelled azimuth (median 3.3 deg, 78 % <= 10 deg). Per-head CE on training batches (examples with a
  source): ours azimuth 3.66 (final) / 3.60 (s1-084000) vs ln 36 = 3.58, 6M 1.87. So data, labels, frames, channel/coordinate
  order, augmentation and grids agree with the official model's conventions: no pipeline bug -> no amendment, no v2, nothing tuned.
  Best explanation: optimisation failure at reduced scale (103k of the paper's ~700k steps, 2-block/2-head model, the release's
  microphone-embedding layout (jnp.repeat) that the model must untangle), consistent with the paper's own statement that the Small
  model "did not learn to handle the microphone-invariant input correctly".
- Evaluation (registration 01:59 items 2-12 unchanged; A and B bit-identical on all 245,299 frames x 2 conditions; independent
  re-scorer equal to 8.9e-16). Primary reading (speech frames with a direction, mean over recordings), ours vs paper Small row:
  RAW: RSL dev 96.84 deg / 3.10 % (22.12 / 28.03: +74.72, -24.93; coverage 0.17 %), RSL test 100.00 / 0.00 (27.77 / 45.73: +72.23,
  -45.73; coverage 0.01 %), LOCATA T1+2 undefined - no speech frame gets a direction (coverage 0.0 %), Task 3 likewise.
  GAIN (research condition): RSL dev 100.76 / 5.31 (+78.64, -22.72; coverage 0.20 %), RSL test 97.56 / 6.23 (+69.79, -39.50;
  0.60 %), LOCATA T1+2 59.24 / 2.78 (+46.37, -37.22; 8.39 %), Task 3 MAE 28.32 (0.99 %). 37-way argmax on all speech frames
  (no-source ignored): RAW 91.8 / 89.7 / 85.4 deg, GAIN 92.3 / 89.1 / 59.6 deg (RSL dev / test / LOCATA) - chance. False detections
  on non-speech frames 0 % everywhere: the model outputs "no source" on > 99 % of real speech frames. Cost (CPU, 4 threads): model
  RTF 0.005 (RSL) / 0.014 (LOCATA), peak RSS 1.9 GB.

## Outcome 2026-12-02 16:01 KST: SPATEX fixed-4 INDEPENDENT RETRAIN (reduced scale) evaluated (registration 10:19; amendments 10:52, 11:11, 11:13; record evidence/inputs/spatex-fixed4-retrain-20261202.json)
Label on every value: independent reduced retrain (750 steps, ~0.6 % of paper training), not the paper's 97.pt. It is never the
fixed-array paper model, never enters the Strict table or master_evaluation.csv.
Training (official trainer 9d0cd2d5 byte-identical + per-block checkpointing overlay, release spatex_fixed4 config, micro-batch 1 x
accumulation 8, AMP fp16, Adam 5e-4 constant, seed 230): epoch 0 = 3,600 scenes / 450 steps (L lease 10:49:55-12:05:20, 75.4 min,
over the 60-min segment limit because an S-lease job shared the GPU; disclosed in the 11:11 amendment), epoch 1 = 2,400 scenes /
300 steps (L lease 12:40:56-13:36:17, 55.4 min). Total 6,000 scenes, 750 optimizer steps = 0.61 % of the release's 990,000 scenes /
123,750 steps. Validation (1,000 dev-clean scenes, seed 42) SI-SNRi -2.671 -> -2.381 dB, train loss 0.4127 -> 0.3864. Selected by
the registered rule: epoch 1 (run/1.pt, sha256 35e6745b...). Peak VRAM: training step 4.72 GiB (micro-batch 1); segment peak 8.55 GiB
allocated / 9.43 GiB reserved (validation at eval batch 8); cap 11.0 GiB. The unpatched official step needs ~17.3 GiB (OOM at 14.5).
Evaluation, once, same released 1_4ch_fixed set and the same official commands and metric definitions as the variable-array runs
(recipes/spatex_fixed4_eval_20261202.sh: run_testsets --paper_metrics --detailed under EXCLUSIVE 14:44:15-14:46:33; 7
eval_doa_preservation runs under L 15:41:36-16:00:29, all exit 0; tree clean), installation A only. Paper fixed-4 cells (ours /
paper / |diff|): Table 3 SI-SNRi -2.219 / 13.22 / 15.44; dIPD 0.918 / 0.627 / 0.291; dITD 42.63 / 4.75 / 37.88; Figure 2 offset 0
SI-SNRi -2.218 / 13.238 / 15.46, DOA drift 15.07 / 2.070 / 13.00; cue error 5 deg SI-SNRi -2.212 / 11.423 / 13.63, drift 15.15 /
2.507 / 12.64; 10 deg -2.229 / 6.468 / 8.70, 15.58 / 4.241 / 11.34; 15 deg -2.222 / 1.279 / 3.50, 16.16 / 7.142 / 9.01. Per scene
against the authors' archived pact_fixed4 export (same 500 scenes): mean |diff| SI-SNRi 15.64 dB, dITD 40.0 us. The reduced
model is far from the paper, as expected after 0.6 % of the training; nothing about the fixed-4 paper cells is reproduced.
GPU lease minutes of this stream: training 130.8, evaluation 21.2, dITD check 10.0, profiling/probes ~11.7 (total ~174). Remaining
compute for the release scale on this GPU with the overlay: ~123,000 steps (~984,000 scenes) at ~0.79 s/scene unshared ~= 216 h +
99 validations (~9 h), i.e. ~225 GPU-hours (~9.4 days); the authors' archive names a 3090 (24 GB) fixed-4 run.
Outputs: research_baseline/paper_faithful/spatex_fixed4_20261202.csv (11 rows, track INDEPENDENT RETRAIN (reduced scale)),
evidence/inputs/spatex-fixed4-retrain-20261202.json; commands: recipes/spatex_fixed4_retrain_20261202.sh (SPATEX_RETRAIN_EPOCHS=2),
recipes/spatex_fixed4_eval_20261202.sh, recipes/spatex_fixed4_collect_20261202.py.

## Outcome 2026-12-02 18:26 KST: PhaseCoder spatial LLM, substitute system (PLLM) - SUBSTITUTE LLM, reduced-scale retrain (registration 12:14)
Everything below is the SUBSTITUTE system (granite-speech-3.3-2b + frozen PhaseCoder-6M spatial tokens + projector + LoRA), never
PhaseCoder's Gemma system; track "SUBSTITUTE LLM, reduced-scale retrain"; never a Strict PASS. Official Gemma system: BLOCKED
(google/gemma-3n-E4B-it HTTP 403 at 10:02). Record evidence/inputs/phasecoder-llm-20261202.json; table
research_baseline/paper_faithful/phasecoder_llm_20261202.csv (132 rows = every cell of the paper's Table 3, ours only for the
"Gemma SFT (Ours)" and "Gemma (Baseline)" rows); outputs .artifacts/outputs/phasecoder-llm-20261202/.
- Training as registered (plan.json f93e8ab6..., no change): 2,036 optimizer steps = 16,288 example visits (paper 11,000 / 88,000),
  three L-lease segments 13:36:17-14:31:21, 14:46:33-15:41:36, 16:00:29-16:31:09 (2.35 h lease, 2.31 h of step compute), peak
  6.62 GiB allocated (cap 11.0). Validation loss (dev-clean, teacher forced) after stage 0-5: 7.011, 1.372, 1.091, 0.373, 0.242,
  0.247 (reported only). Registered checkpoint = end of stage 5 (ckpt/resume.pt, sha256 9d43a421...). Before training, val and
  RSL spatial tokens were re-embedded on GPU (CPU/GPU encoder platform difference, checks/cpu-vs-gpu-encoder.txt; registered).
- Evaluation: started by the coordinator's chain (scripts/chain_eval_after_train.sh -> scripts/run_eval.sh, order sft:test,
  baseline:test, sft:rsl, baseline:rsl; each one L-lease step with run_eval.sh's 20.5 GB disk check); greedy, <= 1024 new tokens,
  batch 16 (left padding) plus 32 examples at batch 1 for the single-stream RTF. Scored on CPU (cores 4-7) by scorer A
  (scripts/pllm_score.py, jiwer) and independently by scorer B (scripts/pllm_score_independent.py); every compared number agrees
  (max |A - B| below). PRIMARY localization reading: slots matched to the chronological sources.
  max |A - B| per split/condition: {"test": {"baseline": 1.4210854715202004e-14, "sft": 2.842170943040401e-14}, "rsl": {"baseline": 2.842170943040401e-14, "sft": 1.4210854715202004e-14}}.
- Results (Table 3 cells; ours = scorer A = scorer B):
  Synthetic, SFT substitute (fine-tuned) vs paper "Gemma SFT (Ours)" (ours vs paper, signed difference): T1 az 19.54 vs 4.75 (+14.79); el 8.61 vs 3.15 (+5.46); dist 1.075 vs 0.75 (+0.32); T2 acc 55.27 vs 76.76 (-21.49); T3 WER mean 14.27 vs 10.63 (+3.64); median 3.57 vs 0.0 (+3.57); T3 az 13.82 vs 5.25 (+8.57); el 7.15 vs 3.32 (+3.83); dist 1.069 vs 0.73 (+0.34); T4 acc 50.39 vs 44.92 (+5.47); T4 WER mean 73.65 vs 8.77 (+64.88); median 97.10 vs 0.0 (+97.10).
  Synthetic, untuned substitute vs paper "Gemma (Baseline)" (ours vs paper, signed difference): T1 az 111.49 vs 74.28 (+37.21); el 30.86 vs 83.87 (-53.01); dist 2.078 vs 1.45 (+0.63); T2 acc 1.76 vs 48.44 (-46.68); T3 WER mean 14.96 vs 6.4 (+8.56); median 2.94 vs 0.0 (+2.94); T3 az 92.66 vs 89.38 (+3.28); el 85.60 vs 38.25 (+47.35); dist 2.191 vs 1.48 (+0.71); T4 acc 47.66 vs 39.65 (+8.01); T4 WER mean 102.50 vs 23.71 (+78.79); median 100.00 vs 8.33 (+91.67).
  RSL2019, SFT substitute (fine-tuned) vs paper "Gemma SFT (Ours)" (ours vs paper, signed difference): T1 az 52.89 vs 11.92 (+40.97); el 8.22 vs 8.68 (-0.46); dist 1.109 vs 1.28 (-0.17); T2 acc 48.05 vs 73.83 (-25.78); T3 WER mean 56.95 vs 51.8 (+5.15); median 54.55 vs 42.86 (+11.69); T3 az 45.92 vs 20.11 (+25.81); el 6.92 vs 10.05 (-3.13); dist 1.156 vs 1.51 (-0.35); T4 acc 35.35 vs 52.73 (-17.38); T4 WER mean 97.95 vs 48.41 (+49.54); median 100.00 vs 42.86 (+57.14).
  RSL2019, untuned substitute vs paper "Gemma (Baseline)" (ours vs paper, signed difference): T1 az 93.93 vs 91.65 (+2.28); el 57.71 vs 66.18 (-8.47); dist 0.507 vs 1.05 (-0.54); T2 acc 1.37 vs 53.91 (-52.54); T3 WER mean 56.59 vs 30.55 (+26.04); median 53.33 vs 16.67 (+36.66); T3 az 100.56 vs 90.09 (+10.47); el 82.44 vs 13.47 (+68.97); dist 1.333 vs 1.32 (+0.01); T4 acc 40.62 vs 38.09 (+2.53); T4 WER mean 149.78 vs 42.9 (+106.88); median 142.86 vs 35.41 (+107.45).
- Source detection / no-source handling and coverage:
  test/baseline: T1 coverage 0.4 %, exact count 2.5 %, 0-speaker all-none 12/12, slot misses 982, false alarms 0, best-assignment az 85.43; T3 coverage 1.4 %; T2 non-yes/no 499, yes/no recall 0.4/3.1; T4 none-target accuracy 20.2 % (119); WER > 3.0 filtered T3 25/502, T4 55/393
  test/sft: T1 coverage 98.1 %, exact count 95.5 %, 0-speaker all-none 12/12, slot misses 19, false alarms 4, best-assignment az 16.57; T3 coverage 96.2 %; T2 non-yes/no 0, yes/no recall 58.6/52.0; T4 none-target accuracy 95.8 % (119); WER > 3.0 filtered T3 1/502, T4 7/393
  rsl/baseline: T1 coverage 1.4 %, exact count 2.0 %, 0-speaker all-none 10/10, slot misses 975, false alarms 0, best-assignment az 79.64; T3 coverage 3.6 %; T2 non-yes/no 501, yes/no recall 0.0/2.8; T4 none-target accuracy 11.1 % (108); WER > 3.0 filtered T3 50/502, T4 23/404
  rsl/sft: T1 coverage 66.6 %, exact count 40.6 %, 0-speaker all-none 10/10, slot misses 330, false alarms 0, best-assignment az 26.11; T3 coverage 71.0 %; T2 non-yes/no 0, yes/no recall 20.2/76.4; T4 none-target accuracy 97.2 % (108); WER > 3.0 filtered T3 3/502, T4 2/404
- RTF (LLM stage; spatial tokens 0.14 s per 30 s scene on GPU, RTF 0.005, checks/encoder-bench-gpu.json) and peak VRAM:
  baseline:rsl RTF batched 0.2920 (wall 2330 s for 7982 s audio), single-stream 0.2329, peak VRAM 8.58 GiB allocated / 10.32 reserved
  baseline:test RTF batched 0.1095 (wall 2758 s for 25189 s audio), single-stream 0.1413, peak VRAM 8.78 GiB allocated / 10.00 reserved
  sft:rsl RTF batched 0.0856 (wall 683 s for 7982 s audio), single-stream 0.1884, peak VRAM 9.76 GiB allocated / 10.06 reserved
  sft:test RTF batched 0.0300 (wall 757 s for 25189 s audio), single-stream 0.0908, peak VRAM 10.46 GiB allocated / 10.87 reserved
- Reading (synthetic): the fine-tuned substitute learned the answer formats (all T3 outputs formatted, no non-yes/no T2
  answer), source counting (T1 exact count 95.5 %, 0-speaker scenes all 'none') and partial localization: T1 azimuth 19.5 deg
  (best assignment 16.6, Acc@10 60.5 %), elevation 8.6 deg, distance 1.08 m against the paper's 4.75 / 3.15 / 0.75 (format floor
  2.49 / 2.56 / 0.135). Spatial reasoning is near chance (T2 55.3 % vs 76.76 %), transcription is unharmed (T3 WER 14.3 / 3.6 vs
  the untuned substitute's 15.0 / 2.9; paper SFT 10.63 / 0.0), and targeted transcription is not reproduced (T4 accuracy 50.4 % by
  our definition, WER 73.7 / 97.1 vs 8.77 / 0.0: 96 of 393 speaker targets answered 'none', and most other answers name the
  wrong speaker). Only one cell of either row is within 0.10 of the paper: the untuned substitute's RSL T3 distance (1.333 vs
  1.32 m), coincidental (3.6 % localization coverage).
- The untuned substitute (paper row "Gemma (Baseline)") ignores the spatial output instructions: localization fields in 0.4 %
  (T1) / 1.4 % (T3) of the slots, so its MAEs rest on a handful of slots and are not comparable; a yes/no first word in 13 of 512
  T2 answers (accuracy 1.8 % vs Gemma's 48.4 %); for T4 it transcribes the whole scene (WER 102.5 / 100). Its 0-speaker 'all
  none' counts only reflect that it never outputs locations.
- RSL2019 (real recordings, 4-mic ReSpeaker, never seen in training): the SFT substitute often reports one source for the two
  concatenated recordings (330 slot misses, exact count 40.6 %); order-matched azimuth 52.9 deg vs best assignment 26.1 deg;
  elevation 8.2 deg is measured against an assumed level source (90 deg), so it mainly reflects the output prior; T2 48.1 %
  (yes recall 20 %, no recall 76 %); WER is against DiCoW-consensus references (no TIMIT text), so RSL WER values carry reference
  noise for both conditions.
- Why far from the paper (all registered): substitute 2B LLM instead of Gemma 3n E4B; 18.5 % of the paper's steps; scenes shared
  between T1/T3/T4; our room/array/level/question distributions; spatial tokens from the encoder on GPU; Task 4 accuracy and RSL
  references are our definitions/substitutes. Nothing was tuned on validation or test data; the registered end-of-stage-5
  checkpoint is the only model evaluated.
- GPU lease time (wall, KST): S 0.17 h (test-split tokens); L 4.84 h = 0.59 h smoke + train-split tokens, 2.35 h training (3
  segments), 1.90 h evaluation (sft:test 14.2 min, baseline:test 47.8, sft:rsl 12.4, baseline:rsl 39.9); total 5.02 h; training
  peak 6.62 GiB, evaluation peak 10.46 GiB allocated / 10.87 reserved (sft:test, batch 16), all under the 11.0 GiB cap. All four
  evaluation steps ran (run_eval.sh disk check passed each time; 20.6 GB free at 18:25). Stream disk 6.9 GB of its 7 GB cap.
- Status proposal: "PhaseCoder full LLM system (official)" stays BLOCKED (Gemma licence, unreleased projector/LoRA/QA data);
  substitute system = IMPLEMENTATION COMPLETE at reduced scale (end-to-end built, trained as registered, evaluated on both QA sets
  with an independent re-score); paper numbers NOT reproduced.
- Rerun: training bash scripts/run_train.sh (resumes ckpt/resume.pt; complete); evaluation bash scripts/run_eval.sh
  sft:test baseline:test sft:rsl baseline:rsl; scoring env/dixtral/bin/python -I -B scripts/pllm_score.py <test|rsl> baseline sft,
  python3 -I -B scripts/pllm_score_independent.py <test|rsl> baseline sft; record python3 -I -B scripts/pllm_record.py (all
  from .artifacts/outputs/phasecoder-llm-20261202, L lease for GPU steps).

## Registered 2026-12-02 18:58 KST: PLLM spatial-information controls on the existing Granite SFT checkpoint (SUBSTITUTE LLM; before any control run)
User directive 18:49 (via the coordinator). Model: the registered end-of-stage-5 checkpoint (ckpt/resume.pt sha256 9d43a421...),
unchanged; decoding, batching, prompts and mono input exactly as the 18:26 Outcome (scripts/pllm_eval.py code path). The Granite
system stays a separate SUBSTITUTE reference experiment; nothing here concerns or replaces the official Gemma system.
1. Fixed subsets (specs order, no selection by outcome): synthetic test - the first 128 scenes of each task (ids
   test-t{1,2,3,4}-0000..0127, 512 examples); RSL2019 QA - the first 128 T1 and the first 128 T2 examples of specs-rsl.jsonl.
2. Conditions (only the spatial tokens change; the mono input and the prompt are byte-identical across conditions, checked by
   hash): C0 "sft" unmodified (rerun on the subset); C1 "zero" - the 188 projected spatial soft tokens set to zero vectors (BSA/ESA
   kept); C2 "shuffle" - each example receives the PhaseCoder embeddings of the next scene of the same task subset (cyclic shift by
   one in specs order, a derangement); C3 "rotate90" - spatial tokens recomputed by the unmodified PhaseCoder-6M from the same
   multichannel audio with the microphone coordinates rotated by +90 deg about the vertical axis through the centroid (exactly a
   rotation of the whole scene, so every source azimuth becomes az + 90; elevation and distance unchanged); synthetic T1/T2/T3 and
   RSL T1/T2 (T4 excluded: its targets name absolute locations). C3 is scored against the rotated truth (PRIMARY; T2 answers
   recomputed with the registered region rules) and, secondary, against the original truth; an encoder-level check reports the
   share of detected windows whose azimuth class moved by +9 classes (+-1).
3. Two-speaker separation (analysis of C0/C2/C3 outputs, no extra run): T1 scenes of the subset with two audible speakers -
   share of outputs reporting two sources, Pearson r and MAE between predicted and true angular separation, and the share with
   predicted separation < 10 deg when the true separation is > 30 deg.
4. Leak checks (CPU): T1/T3 user prompts are only the fixed Appendix D variations (no number); system prompts identical for every
   example of a task; T2 thresholds and T4 location questions are question parameters by design (paper Appendix D), not answers;
   the evaluation mono input is the channel mean (no spatial tokens), and C1 measures what mono audio + prompt alone yield.
5. Metrics: scorer A and the independent scorer B as registered 12:14; RSL WER is pseudo-reference (not comparable to the paper).
   Interpretation fixed now: if C2 (shuffle) does not lower SFT localization/reasoning performance (T1 azimuth MAE, T2 accuracy),
   the substitute is reported as NOT using spatial information for that metric.
GPU: each step under `flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock` (in this order), <= 30 min per hold,
after checking nvidia-smi --query-compute-apps; LLM capped at 11.0 GiB; outputs .artifacts/outputs/phasecoder-llm-20261202/controls/.

## Registered 2026-12-02 19:03 KST: SPATEX fixed-4 training-path stage gates (user directive 18:49; before any gate run)
Tool: tools/spatex_fixed4_compat/gates.py (official tree unchanged; data in memory; no checkpoint written; one small JSON per run in
.artifacts/outputs/spatex-fixed4-retrain-20261202/gates/). GPU only as flock large-gpu.lock flock dicow-second-gpu.lock, <= 30 min
per hold, after checking nvidia-smi; CPU taskset 12-15, nice 10.
- Gate 2b (overlay, optimizer level): two full official optimizer steps (train.train_epoch_accumulated: GradScaler, unscale,
  clip 0.5, non-finite checks, Adam 5e-4) on 4 in-memory official training items (epoch 0, idx 0-3) cropped to 2,000 samples,
  micro-batch 1 x accumulation 2, same initial weights / optimizer / scaler / seed, runs: unpatched #1, unpatched #2, overlay.
  PASS: overlay vs unpatched #1 parameters, buffers, Adam exp_avg / exp_avg_sq / step and scaler scale bitwise equal, or, where
  not bitwise, no larger than unpatched #2 vs #1. Run on CPU fp32 and on GPU with AMP fp16 (the training setting).
- Gate 3 (tiny set, capacity and conditioning): 16 official training items (epoch 0, idx 0-15, full 2-s scenes, 8 slots, with the
  dataset's own source components), official step function, micro-batch 1 x accumulation 2 (smaller than the release's 8 so that
  enough steps fit one <= 30-min hold; the gate tests the path, not the paper's batch), training from the seed-230 initialisation,
  ~20 min. PASS if all of: (i) mean training loss of the last pass <= 0.7 x the first pass; (ii) reference-channel SI-SNRi on the
  16 training scenes >= +3 dB at the end; (iii) interference leakage (SI-SNR of the output vs the interferer sum, channel 0) lower
  at the end than at the start; (iv) every pre-clip gradient norm finite; (v) target switch: with the target DOA replaced by
  interferer 1's DOA, the output is closer (SI-SNR) to interferer 1 than to the target in >= 75 % of the 16 scenes at the end,
  while the normal-DOA output is closer to the target. If it fails, the first broken point is located before anything else.
- Gate 4 (small-scale validation, only after Gate 3 PASS): criterion fixed now: validation SI-SNRi on unseen dev-clean scenes
  (official validation set, seed 42, the first 200 scenes) rises clearly above 0 dB (>= +1 dB) and increases between the
  checkpoints compared; run, steps and budget registered separately before it starts.
- Gate 5 (full training): not started (disk). Prepared only: GPU-hours from the measured unshared step rate, checkpoint disk,
  command and resume procedure. Validation criteria are not changed for time, and no small-step model is called a reproduction.
- 2026-12-02 18:53 correction: the heading time of the block above should read 18:53 KST (typed 19:03); it was appended before any gate run.

## Registered 2026-12-02 18:54 KST: Nemotron AMI SDM 0.32 s one-LSB dither control (NEM 9.2), before any run
User directive 18:49 (Nemotron priority 7; via the coordinator): the 24 condition results stay as recorded and are not re-run; at
most two controlled GPU experiments, one factor each, registered before running. This is the only one run in this window.
- Question: is the largest DER gap (AMI SDM 0.32 s, A 13.392 / B 13.089 vs card 12.95) inside the model's sensitivity to an
  imperceptible input perturbation (floating-point/input sensitivity), or a systematic difference?
- Run: tools/nemotron_lowlat_dither_20261202.py (sha256 3bdc804b...) with the stored stack-A command of nemo-official-cu13-sdm-0.32
  unchanged (official script, cu13, bf16, batch 32, max_batch_dur=3000 = bitwise equal to the card composition, 0.32 s settings),
  ONE change: seeded TPDF dither {-1,0,+1} PCM16 LSB on every sample (definition of the 2026-11-28 30.4 s control); prediction
  tensors not exported (output option). Seeds 0, 1, 2, fixed now, one attempt each, all reported, none selected.
- Expected under the sensitivity hypothesis: DER spread with sd >= 0.15 pp (the 30.4 s control gave sd 0.30) and a range containing
  12.95. Rejected if sd < 0.05 pp and 12.95 lies outside the range. The registered A/B values stay the results; no status change.
- Resources: one EXCLUSIVE hold (flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock), started only with no
  other compute app on the GPU, <= 30 min (~6 min per seed, ~5.6 GiB); 2 CPU cores (taskset -c 14-15), nice 10; guards
  MemAvailable >= 12 GiB, disk free >= 8 GB; dithered WAVs in /dev/shm only (~1 GB, removed per seed); new disk ~3 MB.
- Second experiment: none run. The NOTSOFAR-1 MHM and AliMeeting Near count gaps depend on a headset mix that no official data prep
  documents (any mix chosen to test them would be tuning toward the card); the remaining gaps are covered by existing A/B/torch 2.8 runs.

## Registered 2026-12-02 19:12 KST: LS-EEND internals test (directive 18:49), one-meeting re-runs of the released model, diagnostic only
Purpose: read what the stored outputs do not contain (the test step saves only heads 1..S; embeddings and attractors are not
written): attractor and embedding evolution in the IB4002 speaker collapse, the behaviour of all S+2 attractors (silence head 0,
speaker heads 1..S, termination head S+1), and the look-ahead. No DER is produced or reported from these runs; the paper-faithful
result (eval 20.993 / dev 21.451, metrics.py 10 ms, sox -R, S = 5) is unchanged whatever they show.
Setup: dev meetings IB4002 (collapse) and IB4001 (same four participants, normal), the paper-faithful 8 kHz WAVs
(A/data-dev), official feature path (datasets/diarization_dataset_on_the_fly.KaldiDiarizationDataset, val, as in the README
program), official model class OnlineConformerRetentionDADiarization built from the release ami_infer.yaml, released ami.ckpt
with the registered key rename only, model.test(feats, ilens, max_nspks = S + 2 = 7) exactly as the test step calls it, eval
mode, no_grad, CPU, 1 thread. Script recipes/lseend_internals_20261202.py; outputs .artifacts/outputs/lseend-errloc-20261202/.
Control: heads 1..5 of this call must equal the stored preds/<uid>.npy of A/run-dev-S5 bit for bit (else the test is void).
Reported: per 30 s window the activity of all 7 heads, the pairwise cosine of the speaker attractors, the cosine of each
reference speaker's mean solo embedding (IB4002 vs IB4001); silence-head agreement with reference silence; termination-head
activity. Look-ahead (paper tex:474: kernel 19, padding 9, latency (1+9) x 0.1 + 7 x 0.01 = 1.07 s): on IB4001's first 300 s,
(i) add Gaussian noise to the model input at 100 ms frame 1500 only and find the first output frame that changes (expected
1491, all earlier frames bit-identical); (ii) add one impulse to the 8 kHz waveform at 150.035 s, recompute the official features
and find the first changed output frame (expected from the stated latency: frame ceil((150035 - 982.5) / 100) = 1491).
Resources: one process, `nice -n 10 taskset -c 12-15`, MemAvailable > 12 GiB, new files < 5 MB, no GPU.
Correction (appended 18:58 KST): the heading time "19:12" of the block above is wrong; that block was appended at 18:57 KST, before
any run of the internals test.

## Outcome 2026-12-02 19:04 KST: LS-EEND error localisation (directive 18:49; internals test registered 18:57): no official-implementation error; result stands
Record: evidence/inputs/lseend-errloc-20261202.json; outputs .artifacts/outputs/lseend-errloc-20261202/ (frames, refine, ib4002_heads,
internals, f0, ib4002_alignment_f0, heads_used; 0.3 MB); scripts recipes/lseend_errloc_20261202.py, recipes/lseend_internals_20261202.py,
recipes/lseend_errloc_20261202_record.py. Frame-level attribution reproduces the stored metrics.py components on 16/16 eval and 18/18
dev meetings; the internals test reproduces the stored heads 1..5 bit for bit (IB4002, IB4001). No DER was computed in a new way and
no scored result changed: paper-faithful S=5 stays eval 20.993 / dev 21.451 (metrics.py 10 ms, sox -R).
1. IB4002 (16.2 % of the dev error, DER 70.3 %): head 0 takes all four speakers from the first 30 s window (not at a 50 s retention
   block boundary, not a later state drift); the encoder embeddings of the four speakers are almost collinear (pairwise cosine of
   mean single-speaker embeddings 0.88-0.99, nearest-centroid accuracy 0.50-0.64) while the same participants in IB4001 give
   0.05-0.29 and 0.95-0.98. Reference timing is right (energy/reference lag -1..0 x 100 ms in every 300 s block, as in IB4001).
   Reference FIO093 (F) regions carry male pitch (~116 Hz) and MIO091 (M) female pitch (~195 Hz) throughout, the only such cases in
   34 meetings: the documented AMI data problem "IB4002: channel mapping for audio is wrong ... A->3; B->2; C->0; D->1"
   (groups.inf.ed.ac.uk/ami/corpus/dataproblems.shtml). It renames speakers consistently; the optimal mapping makes DER invariant to
   it. IB4002 has the lowest Mix-Headset SNR of the 34 meetings (7.5 dB vs >= 12.2 dB). Verdict: model failure on this recording.
2. No retention-block effect (chunkwise = recurrent algebraically; DER by position in the 50 s block 20.0-22.1 / 20.1-22.5 with no
   first-bin peak). Raised error at meeting start (first 100 s 34.8 / 24.4), in the first 5 s after silences of >= 5 s (36.9 /
   42.5) and after 1600 s (pooled 20.56 -> 22.27 / 21.14 -> 22.64): model properties consistent with the recipe.
3. Alignment: audio energy vs reference best lag 0 / -1 x 10 ms; scored hypothesis 40-50 ms late (best lag -4 / -5), caused by the
   official hold of decision i over [100 i, 100 i + 100) ms (metrics.py:69), which the authors' scorer shares; not changed.
4. Checkpoint: S+2 = 7 attractors; termination head never active; silence head agrees with "no speaker head" on 97-99 % of frames;
   5th head active only in 3 meetings (60 frames in total); look-ahead measured exactly 9 frames (input noise at frame 1500 and an
   audio impulse at 150.035 s both first change output frame 1491; earlier frames bit-identical), as paper tex:474 implies.
5. Error concentration: top 10 speakers carry 39 / 42 % of miss+confusion; speaker merges (IS1009b FIO087, TS3003b MTD0010ID, IB4002,
   IS1008d FIE073, IS1008b MIE085), mostly low-SNR Idiap recordings and late-entering speakers; EN2002 overlap; utterances < 0.5 s
   are 62 / 59 % uncovered; only 3.6 / 3.9 % of false alarm lies on vocal sounds that only_words omits.
Conclusion: no official-implementation error, so no fix control is registered and no condition is re-evaluated. Status unchanged
(C COMPLETE, B PAPER-FAITHFUL, A STRICT MISMATCH). Resources: one process at a time on cores 12-15 (nice 10), internals test 75 s
and 3.5 GiB peak, MemAvailable >= 28 GiB, no GPU, disk 17 GB free at the end.

## Outcome 2026-12-02 19:14 KST: Nemotron NEM 9.1 / 9.2 (directive 18:49; registration 18:54)
- 9.1 final diff table: evidence/inputs/nemotron-patch-diff-table-20261202.json and .md (math ops form-only for STFT and abs(X)^2,
  allocation/lifetime changed, STFT values, padding, batch composition, precision, posterior, RTTM, DER/SCA unchanged; file:line for
  both sides). Coverage split: (a) compared directly with the unmodified default path - NOTSOFAR-1 SC 160/160, AMI SDM [12,16),
  AliMeeting Far [17,20), the split loop at max_batch_dur=3000, cu12 whole-condition features; (b) OPEN - first card sub-batches AMI
  [0,12) and AliMeeting [0,17): no unmodified-default reference in cu13 at any level, cu12 features only; needs >= 22 GiB GPU.
- 9.2 CPU analysis (existing outputs; evidence/inputs/nemotron-mismatch-analysis-20261202.json, margins from
  tools/nemotron_mismatch_margins_20261202.py): our SCA equals the official script's own logged Spk. Count Acc. (der.py:221-241,
  588-601, 640, 656) for A and B in all 12 mismatching conditions; counts rebuilt from posteriors (any 10 ms frame p > 0.5,
  vad_utils.py:2139-2146) equal the RTTM counts on every recording. Streaming settings equal the card table (README.md:153-156).
  Channels: AMI Array1-01 (get_ami_data.py:30); AliMeeting Far channel 0 by the official lhotse loader
  (audio_to_diar_label_lhotse.py:63,75); NOTSOFAR-1 sc ch0. No official data prep documents a headset mix (card README.md:481,485
  text only; chime-utils notsofar1.py:181-199 per-speaker lapel devices; lhotse ali_meeting.py:136-173 per-speaker headset
  recordings). Margins: only 0.02-0.06 % of speaker-frames lie within one bf16 step of 0.5, yet A and B disagree on 0.04-0.95 % of
  frame decisions (divergence through the streaming state); AliMeeting Far 0.64 B flip at a 7/19-step count margin; AliMeeting Near
  30.4 miscount at 97 steps in every stack (not floating point); NOTSOFAR-1 MHM flips in identical session pairs at 1.5-29 steps.
- GPU control (as registered; one EXCLUSIVE hold 18:53:45-19:11:54, 3 runs, 17.6 GPU-min, 6.9 GB peak, all exit 0): AMI SDM 0.32 s,
  stack A, 1-LSB TPDF dither, seeds 0/1/2: DER 13.068 / 13.330 / 15.101 (sd 1.106 pp), SCA 87.5 and MAE 0.125 in all three (same
  miscounted EN2002c, ES2004b). Unperturbed A 13.392 and B 13.089 lie inside the range; the card 12.95 lies 0.118 below it.
  Registered rule: sd >= 0.15 met, card inside range not met -> INCONCLUSIVE. Reading: an inaudible 1-LSB perturbation moves this
  condition's DER by up to 2.0 pp, more than any A/B/card gap, while the speaker count stays fixed. Registered values unchanged; no
  status change; no second experiment.

## Outcome 2026-12-02 19:17 KST: SPATEX fixed-4 Gate 2b (overlay over full optimizer steps): PASS
tools/spatex_fixed4_compat/gates.py --mode optstep (official train_epoch_accumulated; 4 in-memory training items cropped to 2,000
samples; micro-batch 1 x accumulation 2 = 2 optimizer steps; same init / Adam / GradScaler / seed): CPU fp32 (torch 2.8 CPU) and
GPU AMP fp16 (EXCLUSIVE lease 19:16:28, 11 s): after the two steps the overlay run equals unpatched run #1 bitwise on all 749
parameters/buffers and all 2,211 Adam state tensors (exp_avg, exp_avg_sq, step), same loss and GradScaler scale (1024); unpatched
#2 also equals #1 bitwise (no non-determinism at this size). Peak 2.78 GiB unpatched vs 0.90 GiB overlay (GPU, 2,000 samples).
Records .artifacts/outputs/spatex-fixed4-retrain-20261202/gates/gate2b_optstep_{cpu_fp32,gpu_amp}.json. Gate 3 is running
(registered 18:53).

## Registered 2026-12-02 19:30 KST: P15 stage gates (user directive 18:49) - Gate 4 small-scale generalisation criterion, fixed before any Gate-4 run (diagnostic, not the final recipe)
Gates so far (synthetic data only; files .artifacts/outputs/phasecoder-1p5m-retrain-20261202/gates/): Gate 1 architecture passed
(gate1.json: 1,533,253 / 6,138,437 parameters, Small and Medium differ only in heads 2/4 and blocks 2/5; shapes for C = 3..8, finite
values, loss reduction and label indices, gradients on all 26 leaves, every leaf changed by one AdamW step) with one finding: the
release layout (pristine phasecoder_model.py:225-226 jnp.repeat, added at :249) gives patch p = f*C + c (features of channel p mod C,
lines 230-237) the embedding of microphone floor(p/33), i.e. the right microphone on only 33/27/20/17/14/15 % of patches for C = 3..8;
the released 6M weights need exactly this layout (on our synthetic validation 27.1 deg / 64.6 % with repeat vs 55.1 / 15.1 % with
tile), so the authors trained with it. Gate 2 data passed (gate2.json). Gate 3 tiny set (one room, one fixed 4-mic circle, 36 x 2
grid positions, the same 16 snippets everywhere, 1,152 examples): the 1.5M with the registered loss reaches 100 % training accuracy
at step 750 (A) and with an azimuth-only loss 99.8 % at 500 (C); 6M-from-scratch, negative and no-source controls are running.
So the 1.5M can learn direction from phase for a fixed geometry; the open question is learning across geometries.
Gate 4 arms (identical except the stated factor; recipe of v1: 1.5M Small, loss 1/1/0.5, optax.adamw defaults, warm-up 2,000 steps to
1e-4 then constant, batch 512 = 4 x 128, C uniform 3..8 per micro-batch, rotation/mirror frame augmentation, clean speech, 5 %
speech dropout):
  G4-tile    microphone embedding jnp.tile (patch f*C + c gets microphone c: the geometrically consistent pairing);
  G4-repeat  the release layout jnp.repeat (as v1), run second as the control.
Data: training rooms = the ring shards still on disk (2,752 rooms of seed 20261202, never validation rooms), 1,500 train-clean-100
utterances; validation = the fixed clean synthetic set (64 unseen rooms seed 20261203, unseen geometries, 40 dev-clean speakers,
C = 3..8, 2,912 examples with a source; wave SHA-256 as in training). 6,000 steps per arm (~15 min GPU, one hold each, both locks),
evaluation every 1,000 steps. No checkpoint is written.
Success criterion, per arm, all at the final step: (1) azimuth Acc@10 Wilson 95 % lower bound > 10 % (chance on this set 5.4-5.6 %,
measured at initialisation and through the whole 103k-step v1 run); (2) improving with steps: final Acc@10 >= the step-2,000 value
+ 5 pp; (3) no single-class collapse: >= 30 of 37 direction classes predicted and the most frequent class < 15 % of predictions;
(4) geometry use: feeding the microphone coordinates in a shuffled order without shuffling the channels lowers Acc@10 by >= 5 pp.
Reason: (1)-(3) exclude chance, majority-class and non-learning outcomes with margin; (4) is the directive's permutation control,
separating geometry-aware localisation from geometry-blind shortcuts. Decision rule: tile passes and repeat fails -> root cause =
the release layout's C-dependent embedding/channel pairing for the small model -> an Amendment before any v2 training (tile,
disclosed as a deviation from the release code); both fail -> not established, next hypothesis tested at gate scale; both pass ->
the layout is not the cause (v1 failure = schedule/scale). Nothing is chosen with RSL2019 or LOCATA.
- Correction 19:31 (wording only, nothing decided by it): "gradients on all 26 leaves" above should read "gradients on all 45 parameter
  leaves" (gate1.json: 45 leaves, none with zero or non-finite gradient, none unchanged after one AdamW step).

## Outcome 2026-12-02 19:42 KST: SPATEX fixed-4 Gate 3 (tiny set): NOT PASS as registered (criteria (iii) and (v))
gates.py --mode tiny, GPU EXCLUSIVE 19:16:39-19:41:00 (24.2 min, peak 4.88 GiB): 16 in-memory training scenes, 110 passes = 880
optimizer steps (micro-batch 1 x accumulation 2), from the seed-230 initialisation. Results (record gates/gate3_tiny_gpu.json):
(i) training loss 0.4915 (first pass) -> 0.2457 (last) = 0.50x: PASS. (ii) reference-channel SI-SNRi on the 16 training scenes
-29.0 (init) -> -7.26 (pass 10) -> +3.98 dB (end), monotone from pass 60: PASS (>= +3). (iii) interference leakage (SI-SNR of output vs
interferer sum): -29.13 dB at the random initialisation, -8.56 at pass 10, -12.39 at the end: NOT met as worded (the start value is a
random-init output; the registered comparison is against it). (iv) 880 pre-clip gradient norms all finite, median 0.20, first 0.76,
<= 4 % clipped: PASS. (v) target switch at the end: with interferer 1's DOA the output loses 8.3 dB SI-SNR to the target (0.54 ->
-7.75) and gains 5.9 dB toward interferer 1 (-16.58 -> -10.74), but is closer to interferer 1 than to the target in only 3/16
scenes (18.8 % < 75 %): NOT met. So the DOA cue acts in the right direction but does not yet select the interferer.
First-broken-point check (registered now, before running it; diagnostic, no criterion changes): the same 16 scenes and the same
switch measurement with (a) the released, fully trained variable-array 85.pt (identical model_params; it handles 4-mic linear
arrays, 12.9 dB on 1_4ch_fixed) and (b) run/1.pt (750 steps on fresh scenes). If 85.pt switches in >= 75 % of the scenes the
measurement is valid and the tiny-set model has not learned DOA selection (memorising 16 scenes); if 85.pt also fails, the
measurement or the scene/DOA construction is the broken point. Gate 4 is not started before this is resolved.

## Outcome 2026-12-02 19:57 KST: SPATEX fixed-4 Gate 3 first-broken-point check (registered 19:42)
gates.py --mode switchref, GPU EXCLUSIVE 19:56:28-19:56:48 (20 s), the same 16 training scenes and the same switch measurement:
- released variable-array 85.pt (fully trained, identical model_params): normal DOA SI-SNRi +14.88 dB (SI-SNR to target 11.44,
  to interferer 1 -29.5); with interferer 1's DOA: SI-SNR to interferer 1 +9.68, to target -28.95, closer to interferer 1 in 15/16
  scenes (93.8 %). => the measurement, the scene/DOA construction and the DOA path of the code are valid.
- run/1.pt (our 750-step reduced retrain on fresh scenes): normal SI-SNRi -1.85; with interferer 1's DOA the output hardly changes
  (SI-SNR to target -5.29 -> -5.71, to interferer 1 -6.52 -> -6.39; 5/16 closer to interferer 1): no DOA selection learned yet.
- the Gate-3 tiny model (880 small-batch steps on 16 scenes): partial DOA sensitivity (-8.3 dB target / +5.9 dB interferer 1).
Conclusion: no defect found in the training path (forward/backward and two full optimizer steps equal to the unpatched official
path; data, target alignment, DOA encoding, losses, optimizer, resume checked); the failing items are training extent: DOA-based
selection has not emerged after <= 880 steps. Gate 3 stays NOT PASS as registered (criteria not changed); Gate 4 not started.
Next step needs either a longer tiny-set run (more than one 30-min hold, i.e. a model+optimizer snapshot between holds: 55.6 MB
per official checkpoint, above the 50-MB allowance) or the user's decision. Gate 5 (full training) prepared, not started.

## Amendment 2026-12-02 20:06 KST to "Registered 2026-12-02 19:03 KST (appended 18:53): SPATEX fixed-4 training-path stage gates" (Gate 3 step budget only; coordinator approval 2026-12-02 ~20:00)
Criteria (i)-(v) of Gate 3 are unchanged, including (iii) as worded (leakage at the end lower than at the start, where the start is
the random-initialisation output at -29.13 dB; this baseline makes (iii) misleading -- a trained model such as 85.pt sits at -27.8 dB
on these scenes -- and it is reported as worded, with that note). Only the step budget changes:
- At most 3 further GPU holds (EXCLUSIVE double flock, <= 30 min each, queued behind PhaseCoder), same 16 scenes, same settings
  (micro-batch 1 x accumulation 2, official step function), each continuing from ONE saved model+Adam+GradScaler state (~55 MB,
  overwritten in place: .artifacts/outputs/spatex-fixed4-retrain-20261202/gates/gate3_state.pt). Disclosure: hold 0 (19:16-19:41)
  did not save its state, so hold 1 restarts from the same seed-230 initialisation and re-covers hold 0's ~880 steps; holds 2-3
  extend the training (~880 steps per hold).
- After every hold: the switch test (fraction of the 16 scenes whose swapped-DOA output is closer to interferer 1 than to the
  target) and the swapped-DOA effect E = [SI-SNR to interferer 1 (swapped) - (normal)] + [SI-SNR to target (normal) - (swapped)],
  scene means; hold-0 values: 3/16 and E0 = 5.84 + 8.29 = 14.13 dB.
- Stop early: after hold 2, if the switch rate is <= 3/16 AND E <= 14.13 dB. Stop also if free disk < 8 GB.
- Pass rule (coordinator): Gate 3 passes when (v) reaches >= 12/16 (with the normal-DOA output closer to the target in >= 12/16);
  (i), (ii), (iv) are re-checked on the same hold, (iii) is reported as worded. Then Gate 4 runs within one more hold: start
  checkpoint run/1.pt (the reduced official run on fresh scenes; the Gate-3 state is a 16-scene model and is not used), official
  resume of model/Adam/scheduler/GradScaler, 2 chunks of 600 fresh epoch-2 training scenes (micro-batch 1 x accumulation 8),
  validation SI-SNRi (official network.metrics, all valid mics) on the first 200 dev-clean validation scenes (seed 42) before and
  after each chunk; PASS if the last value >= +1 dB and the values increase (registered 18:53). Nothing else is saved.
Driver: recipes/spatex_fixed4_gate3cont_20261202.sh.
- 2026-12-02 19:59 correction: the amendment above was appended at 19:59 KST (heading typed 20:06); no hold had started.
- 2026-12-02 20:01 correction (scale, all SPATEX fixed-4 blocks of today: Registered 10:19, Amendments 11:11 / 11:13, Outcome 16:01):
  train.py:740 runs epochs start..epochs inclusive, so the release's fixed-4 run is 100 epochs = 1,000,000 scenes = 125,000 optimizer
  steps (not 99 / 990,000 / 123,750). Our reduced retrain (750 steps, 6,000 scenes) is 0.60 % of it (not 0.61 %); the remaining
  compute is ~124,250 steps (~226 GPU-hours on this GPU with the overlay, Gate 5 record). Corrected files:
  recipes/spatex_fixed4_collect_20261202.py (PAPER_SCALE), evidence/inputs/spatex-fixed4-retrain-20261202.json and
  research_baseline/paper_faithful/spatex_fixed4_20261202.csv (regenerated; values otherwise unchanged).

## Outcome 2026-12-02 20:08 KST: PhaseCoder LLM - directive 18:49 (official Gemma system: spec + architecture without weights; Granite SUBSTITUTE spatial controls; RSL pseudo-reference WER)
The Granite system stays a separate SUBSTITUTE reference experiment; it does not replace the official Gemma system. Files under
.artifacts/outputs/phasecoder-llm-20261202/ (gemma/, controls/, scripts/).
1. Official Gemma system: BLOCKED (licence; 18:49 HTTP 403 for gemma-3n-E4B-it, E2B-it, E4B, gemma-3-4b-it with a valid token).
   (a) Paper specification with file:line citations in gemma/paper-gemma-integration-citations.json: model gemma-3n-e4b-it
   (v2 tex L300, v1 text L394-395), no revision stated anywhere (bib L159-164 cites only the Gemma 3 report); Step 2 trainable =
   LoRA on the Gemma decoder + spatial projector from scratch, frozen = Gemma base, USM audio encoder and its projection, text
   embedding, tokenizer, PhaseCoder (tex L300/L302/L309, architecture figure legend, talk.en.vtt L142); the 5 curriculum stages
   only change data mix and LR (L311, L649-671); token order [BSA][S1..S188][ESA][BoA][A1..A188][EoA], BSA/ESA = unused vocab
   entries (L304, L306); label mask = answer tokens only (L311); attention mask NOT specified (library causal/sliding-window);
   prompts = Appendix D system prompts + user variations (L673-1059), chat-template placement not stated. Unspecified: revision,
   BSA/ESA ids, LoRA target list, EOS in the loss, padding.
   (b) Releases re-checked 18:58 (gemma/release-recheck-20261202.json): repo HEAD 7db2e47c unchanged (0 releases/tags), HF 0
   models/datasets/spaces for phasecoder, arXiv v1/v2 only; one third-party replication repo (Daniellb12/PhaseCoder, encoder
   scripts, not official). Projector, LoRA, BSA/ESA ids and QA data remain unreleased.
   (c) ARCHITECTURE IMPLEMENTED (random tiny Gemma3n, no official weights): scripts/pllm_gemma3n.py builds a tiny random
   Gemma3nForConditionalGeneration from the library config classes (real token-id layout, real audio front end; 6 layers,
   width 64), real PhaseCoder-6M tokens and real mono audio from our test split, projector 256->D->D, BSA/188 spatial/ESA placed
   directly before <boa>, LoRA r8/a16/p0.1 on q,k,v,o,gate,up,down of every decoder layer, answer-only labels. Verified
   (gemma/verify-tiny-gemma3n.json, ok = true): 188 spatial + 188 audio tokens per example, audio tower 188 tokens for 30 s;
   gradients only on LoRA/projector (audio tower, audio embedder, base frozen), no NaN; HF loss = manual answer-only CE
   (12.4801 vs 12.4801), prompt labels ignored, answer label changes the loss; spatial tokens change the answer logits; causal:
   spatial hidden states unchanged when later audio changes (0.0); left padding equivalent with position ids (1.3e-5).
   Findings: transformers 4.55.0 get_placeholder_mask lacks defaults (every audio input raises TypeError; fixed in-process,
   no numerical change); left-padded training batches give NaN gradients (use batch 1 as the paper, or right padding); the
   KV-shared layers' k/v LoRA never trains (30 of 245 modules in E4B); timm missing -> vision tower stubbed. Dry runs: 5 training
   steps (one per curriculum stage) and cached greedy evaluation on the tiny model (gemma/tiny-dryrun/). Licence-day commands:
   scripts/gemma_when_licensed.sh check | download <sha> | smoke | train | eval. Estimate (gemma/gemma3n-resource-estimate.json,
   exact meta-device counts: E4B text 6.87B incl. 2.35B per-layer embeddings, audio 0.68B; E2B text 4.46B): E4B bf16 does NOT fit
   the 11 GiB L lease (~15.8 GiB on GPU; ~11.4 GiB with per-layer embeddings on CPU -> EXCLUSIVE only; 4-bit ~5.9 GiB would be a
   deviation and needs bitsandbytes); E2B bf16 with PLE on CPU ~7.4 GiB fits L but is not the paper's model; download 15.7 GB (E4B)
   impossible today (free disk ~17 GB, falling); training ~5.1 GPU-h (E4B, our reduced plan) / ~28 GPU-h (paper scale),
   evaluation ~2.8 GPU-h.
2. Spatial controls on the Granite SFT checkpoint (registered; header 18:58, the block was appended ~18:53 before any control
   run; SUBSTITUTE reference experiment; controls/controls-summary.json, scored by A and B, max |A-B| <= 7.1e-14; mono input
   and prompt byte-identical across conditions). Encoder-level rotation check: detected windows whose azimuth class moved by
   +9 classes: synthetic 95.8 %, RSL 99.6 %.
   Synthetic (first 128 per task):
     C0 sft: T1 az/el/dist 19.7/8.2/1.06 (best-assignment az 16.7, coverage 98 %), T2 55.5 %, T3 az 15.3 WER 12.9/4.0, T4 acc 51.6 % WER 72.7/96.6; two-speaker separation r 0.65, MAE 25.6 deg, two sources reported 98 %
     C1 zero: T1 az/el/dist 88.3/23.3/1.32 (best-assignment az 76.1, coverage 94 %), T2 50.8 %, T3 az 94.8 WER 55.6/51.4, T4 acc 39.8 % WER 92.5/100.0; two-speaker separation r -0.07, MAE 56.5 deg, two sources reported 94 %
     C2 shuffle: T1 az/el/dist 84.9/33.0/1.36 (best-assignment az 77.6, coverage 96 %), T2 57.8 %, T3 az 90.0 WER 17.0/4.7, T4 acc 50.0 % WER 75.9/100.0; two-speaker separation r 0.03, MAE 54.9 deg, two sources reported 92 %
     C3 rotate90 (vs rotated truth): T1 az/el/dist 21.0/8.1/1.04 (best-assignment az 14.5, coverage 98 %), T2 50.8 %, T3 az 14.5 WER 11.8/4.2; two-speaker separation r 0.69, MAE 22.7 deg, two sources reported 96 %
       same C3 outputs vs ORIGINAL truth: T1 az 91.8 (best 90.0), T2 53.9 %, T3 az 90.0
     T2 items whose answer changes under the rotation (n=28): C0 vs original 64.3 %, C3 vs rotated 42.9 %, C3 vs original 57.1 %
   RSL2019 (first 128 T1 + 128 T2):
     C0 sft: T1 az/el/dist 58.1/9.4/1.10 (best-assignment az 23.4, coverage 65 %), T2 52.3 %; two-speaker separation r 0.31, MAE 44.3 deg, two sources reported 38 %
     C1 zero: T1 az/el/dist 96.1/4.2/1.13 (best-assignment az 80.1, coverage 89 %), T2 50.8 %; two-speaker separation r 0.19, MAE 61.4 deg, two sources reported 88 %
     C2 shuffle: T1 az/el/dist 99.2/8.4/1.15 (best-assignment az 78.5, coverage 66 %), T2 53.1 %; two-speaker separation r 0.08, MAE 61.2 deg, two sources reported 40 %
     C3 rotate90 (vs rotated truth): T1 az/el/dist 59.2/7.6/1.20 (best-assignment az 28.2, coverage 66 %), T2 54.7 %; two-speaker separation r 0.11, MAE 61.9 deg, two sources reported 42 %
       same C3 outputs vs ORIGINAL truth: T1 az 88.4 (best 73.8), T2 53.9 %
     T2 items whose answer changes under the rotation (n=25): C0 vs original 44.0 %, C3 vs rotated 52.0 %, C3 vs original 48.0 %
   Conclusion (rule registered before the runs): LOCALIZATION uses the spatial tokens - shuffling or zeroing them takes the
   synthetic T1 azimuth MAE from 19.7 to 85.0 / 88.3 deg (chance ~90) and the two-speaker separation correlation from 0.65
   to 0.03 / -0.07, and rotating the array geometry by +90 deg moves the answers with the tokens (21.0 deg vs the rotated
   truth, 91.8 vs the original). SPATIAL REASONING (T2) and TARGETED TRANSCRIPTION (T4) do NOT use spatial information:
   shuffling leaves T2 at 57.8 % (C0 55.5 %) and T4 at 50.0 % (C0 51.6 %), and on rotation-changed T2 items the answers do not
   follow the rotated truth; RSL T2 is 50.8-54.7 % in every condition. Zeroing (out-of-distribution input) also degrades
   T3 transcription (WER 12.9 -> 55.6 %), shuffling only mildly (17.0 %). RSL elevation is lowest with zeroed tokens (4.2 deg)
   because the RSL truth is an assumed level source (090), i.e. that metric mainly measures the output prior.
   Leak checks: T1/T3 prompts are the fixed Appendix D variations without digits; T2 thresholds / T4 locations are question
   parameters by design; system prompts fixed per task; mono input = channel mean, identical across conditions.
   bf16 batched generation is not batch-invariant (406/512 C0 outputs equal the full run); controls compare with C0 run alike.
   GPU: 3 holds under large-gpu then dicow-second (19:11:54-19:16:28, 19:41:00-19:56:28, 20:03:24-20:07:22) = 24 min, peak
   10.38 GiB. New files ~23 MB (controls/, gemma/, data/specs-*sub*.jsonl); free disk 14.3 GB at 20:08.
3. RSL2019 WER relabelled as "pseudo-reference WER (reference metric, not comparable to the paper)" in
   research_baseline/paper_faithful/phasecoder_llm_20261202.csv (track and status of the 8 RSL WER cells) and
   evidence/inputs/phasecoder-llm-20261202.json (rsl2019_wer_label, per-score labels); numbers unchanged.
- Records updated: evidence/inputs/phasecoder-llm-20261202.json (spatial_controls, official_gemma_system, rsl2019_wer_label),
  research_baseline/paper_faithful/phasecoder_llm_20261202.csv (RSL WER relabel). Nothing committed.

## Outcome 2026-12-02 20:33 KST: SPATEX fixed-4 Gate 3 continuation, hold 1 (EXCLUSIVE 20:07:22-20:32:44, 25.3 min)
Restarted from the seed-230 initialisation (hold-0 state was not saved); it reproduces hold 0 exactly where they overlap (pass-10
SI-SNRi -7.2632 dB, leakage -8.56, loss 0.4066, identical). After 118 passes = 944 optimizer steps: training loss 0.4915 -> 0.2360
(0.48x); SI-SNRi on the 16 training scenes +4.30 dB; leakage -14.00 dB (as worded vs the random-init -29.13: still not met); 944
gradient norms finite (median 0.199); peak 4.88 GiB. Switch test: normal DOA closer to the target 16/16; swapped DOA closer to
interferer 1 in 3/16 (target 0.86 -> -7.95, interferer 1 -18.02 -> -10.97; E = 15.86 dB > E0 14.13). Verdict by the registered rule:
CONTINUE (hold 2 queued). State saved: gates/gate3_state.pt (55.7 MB, overwritten in place).

## Outcome 2026-12-02 21:09 KST: SPATEX fixed-4 Gate 3 continuation, hold 2 (EXCLUSIVE 20:43:52-21:09:11)
Continued from the saved state (pass 118 -> 237, 1,896 optimizer steps in total): training loss 0.2360 -> 0.1503; SI-SNRi on the
16 training scenes +9.11 dB; leakage -22.04 dB (as worded vs -29.13 at the random init: still not met); gradient norms finite.
Switch test: normal DOA closer to the target 16/16; swapped DOA closer to interferer 1 in 3/16; E = 26.29 dB (> E0 14.13: the
swapped-DOA effect grew, mostly as target suppression). Registered early-stop needs both "switch <= 3/16" and "E <= 14.13", so
the rule says CONTINUE: hold 3 (the last allowed) is queued.

## Outcome 2026-12-02 21:27 KST: SPATEX fixed-4 Gate 3 continuation stopped before hold 3 (disk floor); Gate 3 NOT PASS; Gate 4 not run
Hold 3 was waiting for the EXCLUSIVE lease and was withdrawn before acquiring it: free disk 9.5 GB (21:12) -> 8.7 GB (21:27), falling
~3.2 GB/h because of RECOVER-16, would cross the 8-GB stop floor (~21:40) inside the ~26-min hold, so the hold could not finish under
the registered stop rule; no GPU was used for it (pre-emptive use of the "stop if free disk < 8 GB" rule, disclosed).
Gate 3 result over holds 0-2 (criteria unchanged): (i) PASS (loss 0.4915 -> 0.1503); (ii) PASS (SI-SNRi on the 16 training scenes
+9.11 dB at 1,896 steps); (iii) not met as worded (leakage -22.04 dB vs the random-init -29.13 dB; from the first trained
evaluation -8.56 dB it fell steadily); (iv) PASS (all norms finite); (v) NOT met: swapped DOA closer to interferer 1 in 3/16 at hold
0, 1 and 2 (normal DOA closer to the target 16/16), while the swapped-DOA effect grew from E0 14.13 to 15.86 to 26.29 dB (at hold 2:
target 5.67 -> -7.76 dB, interferer 1 -25.82 -> -12.95 dB when the DOA is swapped). So the DOA cue now suppresses the target strongly
but does not yet hand the output to the interferer. The 85.pt control (19:57) shows the measurement is valid. Gate 3: NOT PASS;
Gate 4: not run (it needs Gate 3 PASS). State kept: gates/gate3_state.pt (55.7 MB, pass 237) for a later hold 3 if the user wants it.

## Interim 2026-12-02 21:37 KST: P15 stage gates - outcome so far (no root cause fixed, no amendment, no new training)
Synthetic data only; files .artifacts/outputs/phasecoder-1p5m-retrain-20261202/gates/ (gate1.json, gate2.json, gate3-summary.json,
gate3c-gpu.json, gate3c-seeds.json, gate3b-controls.json, gate3d.json, gate3d-r2.json, NEXT-COMMANDS.txt). All diagnostic arms are
labelled DIAGNOSTIC and are not a recipe.
- Gate 1 passed (registration 19:30 and its correction). Layout: release jnp.repeat (pristine phasecoder_model.py:225-226, added at
  :249; patch layout :230-237) pairs channel and microphone embedding on 33/27/20/17/14/15 % of patches for C = 3..8; the released 6M
  weights were trained with it (synthetic validation 27.1 deg / 64.6 % repeat vs 55.1 / 15.1 % tile).
- Gate 2 passed: features = official function (magnitude 2e-7 rel., wrapped phase <= 4e-4 rad), RMS median -30 dBFS, no-source labels
  exactly on the 5.2 % dropped examples, no room / speaker / ESC-clip overlap between training and validation.
- Gate 3 passed after correcting a leaky first design: (a) fixed room + the same 16 snippets everywhere: the 1.5M fits 100 % by step
  750, but the identical-channel negative control also fits 100 % by 500 (mono RIR colouration / absolute phase identify the
  position) -> memorisation test only; (b) leak-free (anechoic, random snippet per example, held-out snippets): at 1,500 steps the
  1.5M memorises training with held-out at chance, exactly like the identical-channel and shuffled-channel controls; (c) fixed
  4-mic circle, a fresh snippet per example (no memorisation possible), batch 128: plateau at the label prior, then escape; held-out
  Acc@10 at 8k steps, registered loss 47 / 91 / 90 % (3 seeds), azimuth-only 95 / 40 / 93 %, azimuth-only 3k then registered loss
  93 %; lr 1e-3 collapses, 3e-4 is slower; the 6M architecture from scratch shows the same plateau. The 1.5M can learn azimuth
  from inter-channel phase for one geometry; the loss weights only shift the plateau exit (seed variance dominates).
- Gate 3d (anechoic, C = 4, exact free-field rendering): with a new random array per example, every arm stays at the label prior for
  12k steps (loss 4.30, one predicted class, held-out Acc@10 3-8 %): repeat and tile, registered and azimuth-only loss, the 6M
  architecture from scratch; K = 8 fixed random arrays also fail (training-array accuracy ~5-7 %, both layouts); microphone embedding
  x5 also fails. The released 6M localises the same data (81.6 % random arrays, 97.3 % circle), so the data are consistent.
- Reading: the failure is learning to condition on array geometry from scratch. One geometry is learnt in ~4-8k steps; 8 or
  unlimited geometries are not learnt in 12k steps, independently of the embedding layout (repeat / tile), the loss weights, the
  depth (6M) and the embedding amplitude. The release layout is NOT the cause. Not yet separated: grid vs continuous positions and
  circle vs random-ball arrays (3c and 3d differ in both) - next runs in NEXT-COMMANDS.txt (Gate 3e), then the registered Gate 4.
  Paused by the disk guard (free < 8 GB); v1 recipe and its records unchanged.

## 2026-12-03 00:02 KST · PhaseCoder 1.5M rotation diagnostic

Gate 3e used different random array shapes at K=1 and K=2. Vary only the in-plane orientation of one 4.5 cm circular array. Use nested orientation banks of size 1, 2, 4, 8 and 16, repeat layout, seed 0, same speech/source stream, optimizer and 12,000 updates of 128 examples in each arm. A separate curriculum arm uses orientation 1 for 6,000 updates and the same two-orientation bank for the remaining 6,000. The latter departs from the paper. Report final seen-bank Acc@10 on fresh utterances and the pre-existing unseen random-array evaluation. Record the difference between each arm and K=1. A drop exceeding 20 percentage points at K=2 on the seen bank supports an orientation-only failure at this budget; a smaller drop leaves that explanation unsupported. Novel array accuracy measures transfer to different shapes as well as rotations. No adjustment of paper acceptance criteria or Gate 4 entry. Each arm sees the same total number of examples; per-orientation exposure decreases as K increases.

## Registered 2026-12-03 00:50 KST · PhaseCoder 1.5M expected exposure per rotation

Compare the completed 12,000-update K1 reference to the same K2 bank at 24,000 updates and K4 at 48,000 updates. Use the unchanged 128-example batch, seed, speech pool, layout, nested rotation bank and per-example uniform orientation sampler. Thus expected examples per orientation match K1. Realized counts fluctuate. Use the same held-out utterances, the pre-existing known-bank and novel-shape metrics, and the 12,000-update prefix as a deterministic replay control. Interpret a final known-bank score within 10 percentage points of K1 as recovery at the longer budget. Otherwise report the remaining gap. The 10-point threshold is a diagnostic convention and carries no paper acceptance decision. These comparisons change total optimizer updates together with per-orientation exposure.

## 2026-12-06 18:41 KST · Additional PhaseCoder 1.5M initialization for the existing Gate 4
The two registered seed-zero runs G4-tile and G4-repeat retain their order, training streams, endpoints and decision rule. If neither passes, run G4-repeat-recovered. Its weights and Adam first/second moments and bias-correction count come from channel_order-endpoint.npz at Adam 118656. This endpoint finished the fixed geometry curriculum and improved arbitrary-array training-side development. Its training speakers and free-field scenes are independent of the reverberant Gate 4 development rooms and dev-clean speakers. The learning-rate counter starts at zero for the same 2000-update warm-up and learning rates as G4-repeat. Match the seed-zero G4-repeat room/speech order, batch 512, 6000 new optimizer updates, release repeat layout, and original evaluation every 1000 updates. Apply all four December 2 cutoffs unchanged and report each result. The prior free-field training is extra exposure, so differences do not isolate model weights from optimizer history or prior training. The recovered arm tests transfer under Gate 4 and does not contribute official training steps or confer a paper-metric verdict. Its outcome has no bearing on retrospective benchmark registration.

## 2026-12-06 21:27 KST · Conditional acoustic transfer arm of the existing PhaseCoder Gate 4
If the two original arms and G4-repeat-recovered all fail, run G4-repeat-acoustic from the same Adam 118656 model and moments as G4-repeat-recovered. Keep the same Gate 4 data RNG, 6000 updates of 512, learning rates, evaluation steps and all four existing cutoffs. The earlier diagnostic used four microphones and an anechoic renderer. Introduce these two distribution changes separately. Updates 1–1000 use four microphones and analytic direct propagation on the training rooms. Over updates 1001–2000 introduce the original microphone counts with a linearly rising probability. Updates 2001–3000 use the original counts and direct propagation. Over updates 3001–4500 introduce the original reverberant samples with a linearly rising probability per example. The last 1500 updates use the unchanged native RIR gradient path throughout. Use a separate per-update/per-microbatch random stream for the two switches. Preserve original room/source identities, channel sampling order, split, utterance, speech dropout and world-coordinate source labels. Evaluate the same fixed held-out-room development panel under native reverberation at all registered endpoints. At initialization also compare analytic direct propagation and the stored RIR on the same validation samples by microphone count. This curriculum is diagnostic and confers no official training credit. No new success criterion or final test cohort is introduced.

### 2026-12-07 00:57 KST — PhaseCoder diagnostic transfer into the existing Gate 4

The 1,000-update azimuth-trunk diagnostic retained four-channel direct-sound development accuracy. Continue its full model and Adam moments at 119656, including the advanced room/speech sampler so the prefix is not replayed. Run 6,000 new updates at batch 512 with the same per-stage acoustic schedule, LR warm-up, independent auxiliary RNG, native development rooms and four existing Gate 4 criteria as G4-repeat-acoustic. During updates 1–4500 use the azimuth gradient for shared weights while training the original elevation and distance heads with their full native gradients. Increase the shared auxiliary gradient coefficient linearly from zero at 4500 to one at 5500. Use the native joint gradient for the final 500 updates. Report the extra prefix exposure and sampler offset, and evaluate without changing Gate 4, Gate 5 or any benchmark condition. No official training step is credited.

### 2026-12-07 01:18 KST — matched eight-channel geometry diagnostic

From the same Adam 119656 azimuth-trunk endpoint and advanced sampler, train two 2000-update direct-sound arms, effective batch 512, intact eight-slot released forward, identical room, source, utterance, azimuth, elevations, distances, optimizer, head gradients and exposure. Continue the prefix LR scheduler and the diagnostic shared-azimuth gradient used at that endpoint. The control always uses the eight sampled microphone sites. In split_pairs the first 500 updates co-locate microphone pairs at their midpoints, the next 1000 increase within-pair separation linearly to the actual sampled sites, and the last 500 use the exact original eight sites. Pair midpoint retention fixes the centroid and the ground truth. Compare held-out-room development and a fixed eight-channel direct panel at 0, 250, 500, 1000, 1500 and 2000 updates. This controlled change to training geometry tests the observed failure at constant slot count without changing the model architecture. No new criterion, Gate, official update or independent-test decision.

### 2026-12-07 01:35 KST — PhaseCoder matched exposure and update comparison at global batch 512

Use the original continuous-yaw Adam 98656 checkpoint and native carried optimizer without an LR or moment reset. In the same ordered arbitrary four-microphone geometry and speech stream as the existing 4000-update carry arm, accumulate the native gradient of four consecutive microbatches of 128 evaluated with unchanged weights, then take one AdamW step. Compare at 1000 updates/512000 examples to the stored batch-128 endpoint with exactly the same examples. Verify both terminal sampler states at this exposure. At 4000 updates/2048000 examples compare at the same optimizer-update count and report the different exposures. Record full/minibatch predicted class histograms after each update, optimizer quantities and development scores. Use the registered independent 512 inputs only at the fixed terminal point. This experiment changes batch size and preserves the earlier diagnostic single-target acoustic regime and carried LR. No official training credit or new Gate.

### 2026-12-07 01:44 KST — four-channel source-elevation transition

On fixed four-channel development rooms, placing the source in the training horizontal plane increased directional accuracy at both evaluated range distributions. From Adam 118656 compare two new 1000-update arms to their completed, matched native-elevation arms. In both new arms keep the sampled room, utterance, azimuth, physical source range, microphones, dropout, batch 512, Adam moments and LR unchanged. Fix physical source elevation at zero for 250 updates, then increase it linearly to its sampled value at update 1000. Re-render direct propagation and recompute the elevation label for the actual rendered source. Compare the normal shared gradient against the prior repeat-acoustic+1000, and the azimuth-only shared gradient with fully trainable auxiliary heads against azimuth-trunk+1000. Run the original direct/reverberant development panel with true source elevations at the fixed endpoint. No independent selection, official step or new Gate.
