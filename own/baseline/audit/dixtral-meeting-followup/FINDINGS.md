# Dixtral meeting evaluation

The published summary score can be reconstructed to one decimal place by taking the highest-scoring microphone separately for each speaker. The paper specifies the maximum over five reference summaries. The local primary sources leave microphone selection unspecified. The full saved single-question predictor scores **38.2755** with both microphones included. The per-speaker microphone maximum of **41.3970** is a reference-dependent upper bound. The official Table 4 reproduction remains unverified. [Conference paper, Tables 3–4 and §3.2.2](../../.artifacts/docs/dixtral-isca/paper.txt) · [Released QA evaluation code](../../.artifacts/src/dixtral/src/utils/evaluation.py) · [Measured results](qa-results.json)

## Summarization

We matched all 758 saved summaries to the original evaluation JSONs by meeting, microphone, named speaker and five ordered references. The two microphones share the same five references for each of the 379 meeting–speaker pairs. The local scorer and an independent longest-common-subsequence implementation agreed on all 3,790 prediction/reference F1 scores to within 1e-12. The complete predictor used one prompt per speaker and device. The native batch-four predictor emits separate rows for the five references. [Single-question predictor](../../recipes/dixtral_summary.py) · [Local scoring recipe](../../recipes/dixtral_rouge.py) · [Per-speaker text, scores and assignments](summary-speakers.jsonl)

| Intervention on the saved full-split predictions | ROUGE-L points |
|---|---:|
| Named speaker, both microphones, unstemmed F1, highest of five references | 38.2755 |
| First reference only / mean over five | 32.6143 / 32.3622 |
| Same five-reference maximum with Porter stemming | 40.6512 |
| Cyclically shift reference speaker within each recording | 18.1799 |
| Best one-to-one speaker reassignment within each recording | 38.2821 |
| First / second mic in lexical device-name order for each meeting | 38.0352 / 38.5158 |
| One mic per speaker, chosen by exclusive-target to exclusive-other mean audio power | 38.5304 |
| Best single mic per meeting, using the reference scores | 39.9300 |
| Best mic separately per speaker, using the reference scores | **41.3970** |

The one-to-one assignment improved the total in just one recording, by exchanging Beth and Linda in the rockfall recording of MTG_32027. This puts a 0.0067-point upper bound on improvement from speaker reordering under the tested scorer. Stemming recovered 2.376 points of the 3.125-point gap. The microphone upper bounds use all 80 meetings with equal weight per underlying speaker. In 70 meetings, different speakers strictly favored different microphones. Across speakers the first mic won 182 times, the second won 191 and six tied. The acoustic rule used only timing masks and waveform power on complete 20 ms frames. It had usable power estimates for every speaker. These tests establish which reductions can produce the published number on the available texts. Establishing the authors’ reduction requires their device roster or scorer. [Device and scoring controls](qa.py) · [Results](qa-results.json)

The unpinned native A and B runs agreed byte-for-byte on the answer strings at all 1,220 shared question indices. B contains 160 complete five-repeat summary prompts, and 39 of those produced multiple texts. The corpus mean on those same 160 prompts ranged from 37.422 to 37.876 across fixed repeat positions. Choosing the strongest repeat separately for every prompt gave 38.136. The single-question predictor scored 36.976 on those exact prompts. The pinned A/B control covers only four rows and agrees on all four. Three answers differ between the pinned and earlier native environments on those indices. The available native predictions cannot establish full-split repeat or batch effects. [Coverage, repeat scores and runtime comparisons](qa-results.json)

## ASR and oracle construction

| Saved Table 3 primary run | Meetings / scoring units | Errors / reference words | Rescored cpWER | Paper |
|---|---:|---:|---:|---:|
| AMI SDM | 16 / 110 chunks | 17,692 / 89,875 | 19.6851% | 19.4% |
| NOTSOFAR-1 Small SDM | 80 / 160 recordings | 60,528 / 235,726 | 25.6773% | 24.3% |

MeetEval reproduced every stored insertion, deletion, substitution, error count and denominator. Every saved reference matched the cut’s normalized speaker/text inventory. Disabling segment sorting preserved every cut’s error count. Reversing the hypothesis rows and cyclically renaming speakers preserved every score with the default evaluator. Forcing identity speaker assignments added one AMI error and zero NSF errors. Joining AMI’s chronological chunks and scoring each whole meeting with a single permutation gave 17,626 errors, or 19.6117%. This accounts for 0.0734 points of the 0.2851-point gap. [Released cpWER call](../../.artifacts/src/dixtral/src/utils/wer.py) · [Per-meeting counts, assignments, masks and original file paths](asr-meetings.jsonl)

For each speaker, we executed the pinned release’s STNO mask methods with text and alignments removed, then reversed supervision order and repeated the calculation. All 1,181 target masks were invariant. An independent integer-sample calculation used the 11,589 turns in AMI’s whole-meeting parent manifest and 38,662 device-expanded NSF turns in the publisher’s GT files. All speaker IDs and endpoints agreed at sample resolution. The current loader differed from the integer construction on only **80 / 6,702,000** AMI and **728 / 14,700,000** NSF target frames, all at interval edges. These denominators include frontend window padding. All 758 NSF ASR target masks also matched the archived native QA loader mask hashes. [Release mask implementation](../../.artifacts/src/dixtral/src/data/local_datasets.py) · [Mask reconstruction](asr.py) · [QA mask receipts](../../evidence/inputs/dixtral-speaker-masks.json)

Changing the activity definition has a larger effect on NSF. On the same integer grid, taking the union of annotated word intervals in place of each speaker’s whole turns changed **589,920 NSF target frames (4.01%)** and **252 AMI frames (0.0038%)**. We retained the whole turn for 1,286 device-expanded NSF turns with empty original word timings. All AMI turns had alignments. This measures input sensitivity. A paired decode would be needed to measure its score effect. One earlier paired decode *is* available for a different intervention. On AMI EN2002a chunk 0, rescoring archived outputs from the current and weight-upload-era mask implementations on identical audio and reference gave 359 and 360 errors over 1,122 words. The single-cut change does not establish a corpus effect. [Archived control paths and rescored counts](asr-results.json)

NSF MTG_32069 isolates a real generation failure. Its meetup recording had 321 errors over 1,349 words. Its plaza recording had 4,019 errors over the same 1,349 words, including 3,613 insertions. The saved same-audio earlier-installation control and three completed one-LSB dither controls each still had 3,613 insertions under rescoring. This recording alone contributes 1.533 points of insertions to the complete NSF score. Its contribution is large enough to matter for the 1.377-point difference. The paper supplies no per-recording output that would show how its system handled this case. Both microphones remain in the reported full-split score. [Rescored controls](asr-results.json) · [Per-meeting evidence](asr-meetings.jsonl)

## Content, emotion and gender QA

The paper uses a Gemini 2.5 Flash binary correctness judgment. The released evaluator writes prompt, answer and ground-truth answer and returns an empty metrics dictionary. The pinned NSF-QA file inventory has 27,683 entries and no judge-, rubric- or prompt-named file. The pinned Dixtral Python/YAML tree has no Gemini, judge or ROUGE implementation in the metric search. A prior local history inventory also found no judge in 317 text blobs across 54 reachable code commits. The published reference answers and released generation code are available. [Evaluation function](../../.artifacts/src/dixtral/src/utils/evaluation.py) · [Dataset card](../../.artifacts/docs/nsf-readme.txt) · [Release history inventory](../../evidence/inputs/dixtral-judge-release-history.json)

| QA category | Paper accuracy | Released question–device rows | Unique indices with a saved answer across the audited predictors | Missing |
|---|---:|---:|---:|---:|
| Content | 73.0% | 8,924 | 356 | 8,568 |
| Emotion | 47.6% | 2,304 | 22 | 2,282 |
| Gender | 95.5% | 884 | 125 | 759 |

The union deduplicates by original question index across predictors. It describes asset availability. A comparable accuracy would require a single complete predictor and judging procedure. The public single-meeting question counts also differ from Table 1 by −5 entity, 0 topic, −5 yes/no, −2 detail and +7 emotion before device expansion. The public release has 442 gender questions. Table 1 omits its gender count. The additional 1,805 tone questions are tracked separately. [Published roster](../../.artifacts/docs/dixtral-isca/paper.txt) · [Released roster](../../.artifacts/docs/nsf-readme.txt) · [Per-recording coverage and inclusive missing native-index ranges](qa-meetings.jsonl)

On the 122 native B gender outputs, lowercased alphanumeric exact match gave 86/122, while matching an unambiguous male/female label gave 119/122. On the single-question predictor, yes/no polarity agreed for 34/36, and only 1/22 emotion answers matched the reference wording exactly. On MTG_32000 index 12 the answer expands “Yes” into a complete sentence. At index 7 the answer mentions picnic tables and the reference also mentions benches. The first example changes with the treatment of elaboration. The second requires a criterion for partial credit in a binary decision. These diagnostics use a small, nonrandom subset. No official category accuracy can be assigned. ASR cpWER uses a different output and evaluator. The QA/summary predictors condition directly on audio, target masks and prompts. [Paired answers and references](qa-answers.jsonl) · [Single-question generation path](../../recipes/dixtral_summary.py)

## Missing publication artifacts

- **ASR.** Exact paper-run cut and target-mask inputs or their digests, especially the historical AMI file `ami-sdm_cutset_test_5min.jsonl.gz`, and paper per-session hypotheses, assignments and word counts. The local AMI reconstruction uses the released 300-second silence splitter and the full parent supervision. NSF has publisher GT and its derived QA and ASR masks. A paper-time mask/run receipt would establish which construction produced Table 3. The original unmerged QA fine-tuning adapter and non-PEFT tensor files are also absent from this comparison. [Released splitter](../../.artifacts/src/dixtral/utils/chunk_longform_cutset.py) · [Upstream/run inventory](../../evidence/inputs/dixtral-meeting-first-divergence.json)
- **Summary.** Author-generated text keyed by meeting, mic, speaker and repeated prompt, the exact scored device/occurrence roster, tokenizer/stemming and ROUGE implementation, and aggregation code or per-item scores. The paper documents maximum across five references. No corresponding selection across microphones was found. The local native batch-four full-split output is incomplete. [Conference paper](../../.artifacts/docs/dixtral-isca/paper.txt) · [Released QA decode config](../../.artifacts/src/dixtral/configs/decode_qa/qa_ft.yaml)
- **Judged QA.** Exact Table 4 question/device IDs, complete same-run answers, judge instructions and example formatting, Gemini 2.5 Flash snapshot, generation settings, binary response parser and per-item verdicts or equivalent replay evidence. The model family and accuracy targets alone cannot resolve which paraphrases, omissions and partial answers counted as correct. [Pinned dataset inventory](../../.artifacts/docs/nsf-qa.json) · [Judge asset inventory](../../evidence/inputs/dixtral-judge-assets.json)

## Reproduce

Run from the baseline workspace. The short control uses the two raw evaluation recordings’ annotation rosters, eight saved summaries and one stored ASR hypothesis/reference pair from MTG_32000. It verifies all reference permutations over speakers, reverses supervision order, and checks the cpWER after renaming speakers. The full command reads the pinned local artifacts, runs on CPUs 8 and 9 with CUDA hidden, and writes only inside this directory. All reference text use in these commands is evaluation-only. The scripts perform no model decoding or judge requests.

```bash
audit/dixtral-meeting-followup/run.sh control
audit/dixtral-meeting-followup/run.sh full
(cd audit/dixtral-meeting-followup && sha256sum -c SHA256SUMS)
```

The full output contains one ASR debug record per physical meeting and one QA debug record per NSF meeting. Join the summary and question records on cut and named speaker. Missing question indices are zero-based in released QA cutset order, iterating cuts, speaker maps and then question arrays in file order. Input hashes and evaluator versions are recorded alongside the QA totals. [Single-meeting control result](control-result.json) · [ASR debug records](asr-meetings.jsonl) · [QA debug records](qa-meetings.jsonl) · [Per-speaker summaries](summary-speakers.jsonl) · [QA totals and source hashes](qa-results.json)
