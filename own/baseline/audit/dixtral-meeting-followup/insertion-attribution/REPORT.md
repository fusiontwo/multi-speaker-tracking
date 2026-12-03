# Dixtral decoder output and scored insertions

## Full AMI and NOTSOFAR-1 archives

The pinned primary evaluation retained normalized hypotheses for 110 AMI chunks (423 target speakers) and 160 NOTSOFAR-1 device recordings (758 targets). All 270 hypothesis/reference digests and per-unit MeetEval cpWER counts matched the preceding audit. The primary output trees contain scoring files, logs and input manifests. They have no retained pre-cleanup ASR sequence arrays. The separate LibriSpeechMix token traces belong to another dataset. Full-corpus decoder-stage totals cannot be reconstructed from these archives. [Unit-level digests, scores and loop locations](units.jsonl) · [Corpus aggregates](corpus.json)

| Corpus and scoring condition | Substitutions | Deletions | Insertions | Errors / reference words |
|---|---:|---:|---:|---:|
| AMI, official | 7,385 | 7,797 | 2,510 | 17,692 / 89,875 |
| AMI, remove terminal marker | 7,382 | 7,800 | 2,510 | 17,692 / 89,875 |
| NSF, official | 20,967 | 28,233 | 11,328 | 60,528 / 235,726 |
| NSF, remove terminal marker | 20,952 | 28,248 | 11,327 | 60,527 / 235,726 |

**Scoring bug.** When its suffix detector fires, the release appends the literal diagnostic marker `_HALUCINATION_` to the lexical output. The official normalizer turns it into the scored word `halucination`. A local correction returns the same truncated prefix without appending a word. A regression check appended a controlled repeated suffix to a real AMI generation and passed it through the native scorer entry point. The correction preserved the original generation and recovered its words after truncation. It also preserved deliberately spoken text containing the marker spelling. The patch applies cleanly to the pinned source. [Patch](marker-fix.patch) · [Executable corrected postprocessor](corrected/src/data/postprocess.py) · [Regression evidence](fix-test.json)

The archive has three AMI and sixteen NSF streams with this terminal spelling, and zero occurrences in the references. The table measures deletion of that terminal token in those streams. Eighteen substitutions became deletions across the two sets and one NSF insertion disappeared. Exact provenance of each individual historical marker would require its original tokens.

**Plaza loop.** On `MTG_32069/sc_plaza_0`, 3,953 of Beth’s 3,994 normalized words form a periodic span starting at word 42. Its 11-word period is “it is a bit worrying that i mean it is just”. There are 359 complete copies plus four more words. Holding the reference and all other speakers fixed, removing 358 copies and retaining the partial ending gives the following rescoring result. [Exact search and scoring method](corpus.py)

| Plaza condition | Substitutions | Deletions | Insertions | Errors / reference words |
|---|---:|---:|---:|---:|
| Archived official output | 361 | 45 | 3,613 | 4,019 / 1,349 |
| Keep one complete copy of Beth’s phrase | 67 | 384 | 14 | 465 / 1,349 |

The 3,599-insertion decrease is a retrospective text edit. Shortening this much output also raises deletions. Across both sets, a scan for at least ten consecutive copies of a period of 1–40 normalized words found four NSF streams and zero AMI streams. The three other hits were short runs of “yeah” or “no”. This edited output supplies no replacement benchmark score.

## Direct decoder measurements

The native CPU replay captured the actual output of greedy generation, verified that each output began with the exact input prompt, and decoded only the generated continuation. It then independently replayed all steps of the pinned release scorer and compared the result with the text at the native scorer entry. Inputs had empty supervision texts. All scores below use the same supplied references and `whisper_nsf` normalization on both sides unless otherwise stated. [Capture code](capture.py) · [Staged scorer](raw_score.py) · [Archive inventory and revisions](inventory.json)

On the shortest full AMI evaluation item, `sdm_ES2004d-7-7` (42.13 s), all four speakers reached EOS. Every normalized CPU transcript equaled its primary archived counterpart. The genuine raw continuation, removal of the prompt, stripping timestamps and release loop cleanup all gave **14 S / 2 D / 5 I over 103 words**. Including the serialized input prompt in the transcript would incorrectly give 17 S / 2 D / 9 I. With a separate surface-word convention that keeps contractions on both sides, raw and final both gave 14 S / 4 D / 3 I over 101 words. This shows how the scoring convention can change insertion counts even when cleanup leaves the genuine transcript intact. [Raw AMI tokens and transcripts](ami-raw.jsonl) · [AMI stage counts](ami-stages.json)

The previously sealed whole-turn NSF plaza crop at 6–20 s gave **2 S / 6 D / 0 I over 28 words** at both the raw-continuation and final stage. It contains none of the long archived insertion sequence. [NSF crop replay](prior_crop-stages.json)

The new full-audio replay used the release ASR dataset and speaker batches, local BF16 evaluation accommodations, two CPU cores, 16 GiB cgroup memory and zero swap. The 18-minute unit finished the AMI item and timed out before the first 192-token plaza batch returned. It retained no full-recording plaza tokens from that attempt. [Service termination and resource samples](resources.log)

**Beth on the full plaza audio.** A single-target CPU replay kept the full 358.50 s waveform and all speakers’ oracle activity, used one target per batch, and captured each greedy token as it arrived. It returned all 96 requested tokens in 8 min 5 s without reaching EOS. The 84 normalized words matched the archive through word 47. A 31-token sequence repeated verbatim in the raw decoder output, representing 27 repeated normalized words. The clause containing “around the grapevine” occurs twice in this prefix and once in Beth’s full reference. The released postprocessor preserved the raw text byte for byte. [Raw prefix](prefix/raw.json) · [Generated-token and text comparisons](prefix/scores.json) · [Service receipt](prefix/resources.log)

The CPU prefix then diverged from the historical hypothesis. Its longest match to a cyclic rotation of the archived 11-word phrase was six words. Against Beth’s full 395-word reference, the capped prefix gave 31 S / 311 D / 0 I before and after cleanup. The full archived Beth stream gave 307 S / 0 D / 3,599 I. Scoring a prefix against the full reference creates a large deletion count. This trace places genuine repeated speech in the decoder output and shows that cleanup preserved it. Establishing the token history of the 359-copy archived loop would require the original raw stream or a matching full-length replay.

Both full-audio attempts used a 16 GiB systemd memory limit. Shared file-backed pages also count toward process RSS. The sampled process high-water marks were 20.73 GiB for the native pair attempt and 14.74 GiB for the successful single-target replay. The recording adapter and baseline score archives were preserved.

## Held UMA-16 recording controls

On the existing N01 A1 16.000 s physical recording, the same Dixtral demo, local checkpoint and bit-identical mono channel 7 produced **13/70 errors with estimated activity and 12/70 with programme activity**. The new decode received only the waveform and a five-participant RTTM made from intersecting programme intervals, including nonlexical activity. The archived DiariZen-conditioned decode had two estimated targets. Changing the target roster also changes the demo’s natural speaker batching. The comparison measures that combined conditioning change. [Control definition](uma/CONTROL.md) · [Oracle transcripts](uma/oracle.json) · [Held references, assignments, counts and input hashes](uma/scores.json)

| ASR and supplied activity | S | D | I | Errors / words | cpWER |
|---|---:|---:|---:|---:|---:|
| Dixtral, estimated DiariZen RTTM | 3 | 9 | 1 | 13 / 70 | 18.57% |
| Dixtral, programme RTTM | 3 | 9 | 0 | 12 / 70 | 17.14% |
| Archived DiCoW, same estimated RTTM | 4 | 8 | 3 | 15 / 70 | 21.43% |

The estimated second stream included “Yeah” before the participant’s ten-word question. The oracle produced the question alone. Under optimal speaker assignment, both systems still missed the separate one-word “yeah” reference for a third participant. The dominant participant accounted for 11 errors in each Dixtral condition. Oracle activity improved this crop by one insertion.

Capture sample 229,830 maps to source time 180.000 s in ICSI Bmr031. The reference comes from the held source transcript and acquired playback timing. Room events lack an independent transcript. The core and plus NXT releases agreed on the 72 selected lexical nodes, speaker links and time bounds. Twelve nodes needed a bound from adjacent XML timing or the segment edge. The scorer retains possessive/contraction and truncated-word nodes and rejoins clitics before applying the release normalizer. A check against the complete source phrases caught an initial reader that omitted those lexical node classes. [Scorer and regression assertions](uma/score.py)

With only words fully contained in the crop, the Dixtral scores were 13/68 and 12/68. Including intersecting words reproduced the midpoint scores. Moving the held reference to the next 16 seconds gave 68/67 and 67/67 errors. Renaming the hypothesis speakers preserved all cpWER counts, and an empty hypothesis deleted all 70 midpoint words.

For the conditioning DiariZen RTTM, continuous-time DER with zero collar and overlap included was 22.86% against lexical turns and 38.09% against all annotated events. The all-event decomposition was 7.743 s missed, 0.000 s false alarm and 0.280 s confusion over 21.063 reference speaker-seconds. An independent pyannote calculation agreed on every component for all five retained diarizers and both event conventions. These results cover a single recording crop. [Independent DER](uma/independent-der.json) · [UMA service receipt](uma/resources.log)
