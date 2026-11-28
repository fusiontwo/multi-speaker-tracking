# Independent audit: verification machinery and research integrity

Written by the independent machinery reviewer (fresh context, read-only, CPU only), 2026-11-28 21:55-22:24 KST. The reviewer's
harness refused report files, so this text was saved verbatim by the coordinating session. Scripts and outputs:
`audit/machinery/` (snapshot of the master table: `snapshot_20261128_215428/`). Nothing in the repository was changed, none of
its tools or recipes was run, no GPU was used.

## Verdict: INVALID for the package-level claims

The core arithmetic is sound. The 51 PASS verdicts recompute correctly from the published and measured columns. Every published
target checked matches its paper or card. Every stored score recomputed from the stored outputs matches.

What fails is the machinery around it:
- The package's own acceptance test fails, and the README reports an earlier run that passed.
- Some tools produce wrong verdicts: the readiness flags in the status table, evidence checks that accept failed evidence, and
  RAMC re-score checks that test the wrong numbers.
- 13 of the 34 frozen Strict PASS conditions rest on decisions made after the results were known, or are provisional by the
  project's own rule.

## Critical

**C1. The latest acceptance run fails, but the README reports an earlier passing run.**
- Claim (README.md:73): the 18:28 run passed 98 of 100 checks.
- Found: the latest run, `evidence/inputs/acceptance-test-20261128-1938.json` (after the 19:34 freeze), passed 110 of 115 and
  ended `EXIT 1` (`logs/acceptance-test.log`).
- The three approved-scope failures are DiCoW direct official checks that were never run: LibriSpeechMix-1 DiariZen, AMI
  IHM-mix oracle and AMI IHM-mix DiariZen. Their evidence files were still missing at about 22:10.
- The 18:28 run predates both the DiCoW check and the scope tags (its JSON has no `scope` keys).
- The test was run five times in 80 minutes with code changes between attempts (`logs/acceptance-test-attempt1..4.log`).
- `BASELINES_FROZEN.json` lists the same three conditions in both `strict_pass` and `provisional_until_direct_check`, yet the
  README counts "DiCoW 8" Strict PASS.

## Major

**M1. The acceptance test never re-scores the RAMC PASS values.**
- `acceptance_test.py:148` re-scores RAMC against the publisher reference. It checks 11.516 / 11.474 / 20.633, which are all
  outside tolerance.
- The PASS values (11.039 / 10.996 / 20.850) come from `ramc_two_participant_rescore.py`, and `results.py:146-175` only checks
  hashes of its output.
- Independent DER reproduces both sets: 11.039244752 and 10.996017116 (two-participant), 11.516134958 and 11.474358993
  (publisher). Community gives 20.8494 and 20.6338.
- So the verdict depends entirely on a reference definition fixed after all three candidate scores were known (PROTOCOL.md:79).
  PROTOCOL.md:5 says rescoring cannot establish a benchmark score.
- Affected: Community-1 RAMC and DiariZen RAMC for both checkpoints.

**M2. None of the 2026-11-28 rules is timestamped in git before the results it governs.**
- All 20 PROTOCOL.md sections dated 11-28 first appear in commit eec25f943 at 19:49. There were no commits for the 18.6 h before
  it (since e02fc1c83 at 01:10).
- "Registered before …" claims are therefore unverifiable.
- That one commit moved PASS from 23 to 49 units. 15 of the 26 new PASSes came from MISMATCH (5) or PROTOCOL_UNVERIFIED (10).
  See `status_history.json`.

**M3. DiariZen v2 AISHELL-4 should not count as Strict PASS.**
- The authors' clock-seeded SoX pair gave A 10.011 (inside) and B 9.906 (outside).
- The fixed-seed `sox -R` rule was added after both checkpoints' B runs had failed. `-R` is not the authors' command.
- Under the authors' command, only 3 of 8 further draws are inside tolerance.
- The two checkpoints move in opposite directions with the speaker count of meeting L_R004S02C01:
  - 5 speakers: s80 9.97 (out), v2 10.01 (in).
  - 6 speakers: s80 9.82 (in), v2 9.87 (out).
- No single conversion reproduces both published values (`evidence/inputs/diarizen-aishell4-dither-repetition.json`). The `-R`
  pair passes for v2 only because it lands on 5 speakers.
- The v2 clock-seeded runs are excluded from the single command and from the acceptance re-score.

**M4. All three LS-EEND PASSes depend on a scorer chosen after a mismatch.**
- Status history: MISMATCH on 11-26, PROTOCOL_UNVERIFIED on 11-27, PASS on 11-28.
- The released `metrics.py` gives 21.213 / 21.568 / 17.597, all outside tolerance (`lseend-frame-rescore-*.json`). The authors
  name `metrics.py` as their final scorer for other datasets.
- The oracle-SAD PASS is a re-score composed from official functions; no official program prints it.
- The card says oracle SAD is outside the baseline setting (BASELINE_CARDS.md:27), yet it is frozen and counted as one of
  LS-EEND's 3.

**M5. Both DiariZen NOTSOFAR-1 PASSes rely on an inferred test reference that the card does not flag.**
- The reference is CHiME-normalized and inferred from training RTTMs. The evidence file itself says it "is a reference
  diagnostic. DiariZen does not release test_sc/rttm" (`diarizen-nsf-reference.json`).
- The original reference gives s80 20.480 against a published 17.9 (`outputs/diarizen-nsf/dscore-nsf-original.txt`).
- The switch was made with both scores known (commit 03904f9fa). The card does not flag it as judgment-dependent.

**M6. Failed verification evidence can still be reported as verified.**
- The freeze picks up every fresh-sample and reuse evidence file regardless of content (`reproduce.py:192-194`).
- The acceptance test checks only their SHA-256 (`acceptance_test.py:61-63`).
- The frozen `fresh-sample-check-20261128-1725.json` contains a failed Dixtral check (returncode 1, no rows) and is accepted as
  evidence.
- `final_verification.sh` (line 13) only prints exit codes and freezes regardless of outcomes. `dicow_final_checks.sh`,
  `baseline_completion_queue.sh` and `official_equivalence_queue.sh` use `|| echo FAILED` and continue.

**M7. The freeze does not cover the code that computes the verdicts.**
- Not hashed: `master_evaluation.py` (decides PASS), `publish_protocol_audit.py` (writes the master table),
  `diarization_score_files.py` (selects the NOTSOFAR score file), `dixtral_asr_runs.py`, `dicow_official_checks.py`,
  `acceptance_test.py`.
- Also not hashed: the scored DiCoW inference wrappers `recipes/dicow_batch_checkpoints.py` and `recipes/dicow_cached_eval.py`.
- The fresh-sample evidence was produced by an earlier version of `fresh_sample_check.py` than the one hashed: its JSONs lack
  the `identical` key the current tool always writes, and the 17:25 run used sample group-00001 rather than group-00032.

**M8. The status table gives the wrong readiness for two models.**
- `tools/status_levels.py:16-27` (committed and hashed in the freeze) writes `evidence/status-levels-by-model.csv` with
  Nemotron ready=True and Dixtral ready=False.
- The cards, README and freeze say the opposite.
- Its stated basis for Nemotron, "AliMeeting far … strict at all four latencies", is false: AliMeeting far at 0.64 s is a
  MISMATCH.

**M9. "Official code" equivalence is shown on samples only.**
- DiCoW's modified path (CUDA-CTC and memory edits) is checked on 1 AMI session or 32 recordings per dataset, and three approved
  conditions have no check at all.
- Nemotron's `max_batch_dur` change is checked on 4 meetings; DiariZen batch 4 against 32 on 8 recordings.
- The README says these changes are shown to leave the output unchanged.

**M10. The master table and REPORT count 11 Nemotron Strict PASSes that don't meet the strict definition.**
- All 11 come from runs with a non-card command, whose full-batch equivalence is unshown.
- The 3 AliMeeting Near PASSes use a constructed input mix; the night log calls them judgment-dependent, but the card lists them
  as Strict PASS without a flag.

## Minor

- **Fresh sample** covers installation A only, one sample per model. "Every inference path" (README:46-47) is overstated: for
  example, the DiCoW DiariZen-segment path and the Community AliMeeting channel-1 and AVA-AVD inputs are not covered.
- **Reuse "re-scores"** mostly don't. The DiariZen runner exits without re-scoring, DiCoW found "nothing left", and Community and
  Dixtral only re-validate records. Only LS-EEND and RAMC re-run a scorer.
- **"All 43 metric rows unchanged" (README:55)** is not shown by the cited log, and the freeze it refers to was made later
  (19:34). The 20 AISHELL-4 mono inputs were regenerated inside the 18:06-18:12 reuse window.
- **Stale counts:**
  - status-levels says DiCoW has 13 strict; the master table has 14.
  - The cards (19:40) describe Libri2Mix clean DiariZen as both "passes" and "still decoding".
- **Community RAMC** uses an RTTM-based value where every other Community-1 condition uses the in-memory value. No verdict change.
- **`results.py:571-577`** never hashes the AISHELL-4 mono inputs, so the table stayed PASS while those inputs were deleted
  (night-log line 246).
- **Missing provenance:** the DiariZen AMI SDM s80 run A has no `command.json`, no interpreter record and no log.
- **MAE tolerance:** the 0.01 tolerance for speaker-count MAE is not registered in PROTOCOL.md (MAE is not a unit-interval metric).
  No verdict impact.
- **The acceptance test is not read-only:** it runs `results.py`, which rewrites the master table, REPORT and root_cause_report.

## Checks that passed (independently verified)

- **PASS recomputation:** 51 of 51 match, with no disagreements, boundary cases, duplicate rows or flag mismatches
  (`recompute_pass_snapshot.json`).
- **Tolerances were never relaxed:** the PROTOCOL.md tolerance sentence is unchanged since 6a9204666, and `registered_tolerance`
  only gained new metric names.
- **Published targets match their sources** for every PASS condition: DiariZen Table VIII and its HF cards, DiCoW Table 1,
  LS-EEND Table VII, Dixtral Table 3, the Community-1 card and the Nemotron card. Card files match their locked git blobs, and the
  PDFs match the registered hashes.
- **A and B are physically separate:** no shared inodes or cross-links between run folders, except the 20 hash-verified AISHELL-4
  inputs, which are shared by design. B runs record the independent environments (Nemotron B uses the cu12 stack)
  (`ab_independence.json`).
- **Re-scoring from stored outputs matches:**
  - DiariZen, 25 folders with an own DER: differences ≤ 3e-4.
  - Community-1, 14 RTTM folders: within 0.0011 of the in-memory values. The MSDWild gap of 0.12 is confirmed; that condition
    doesn't pass.
  - DiCoW, 16 runs, and Dixtral, 6 runs, with MeetEval using the other installation's copy: exact.
- **Fresh-sample runs are genuinely new inference.**
- **No samples were excluded** in any PASS condition.

## Implications per model (frozen package)

| Model | PASS claimed | Clean | Judgment-dependent or provisional |
|---|---|---|---|
| Community-1 | 7 | 5 | RAMC (M1); VoxConverse (publisher audio, mild) |
| DiariZen | 13 | 8 | v2 AISHELL-4 (not defensible, M3); RAMC ×2 (M1); NOTSOFAR ×2 (M5) |
| LS-EEND | 3 | 0 | all 3 (M4) |
| DiCoW | 8 | 5 (sample-level equivalence only) | 3 provisional (C1) |
| Dixtral | 3 | 3 | — (marked not ready in status-levels, M8) |

Nemotron is not in the package, but its 11 table PASSes are affected by M10.

## Not checked

- Reference files and input audio against upstream sources.
- Any inference re-run.
- The official dscore and pyannote binaries (an own DER was used instead).
- LS-EEND DER recomputed from logits (only printed log values were matched to the re-score JSONs).
- Any Nemotron re-score.
- Hub revisions online.
- Per-model internals such as the DiCoW CUDA-CTC kernel.

## Files

Everything is in `audit/machinery/`:
- `snapshot_20261128_215428/`
- `recompute_pass.py`, `recompute_pass_snapshot.json`
- `ab_independence.py`, `ab_independence.json`
- `status_history.py`, `status_history.json`
- `independent_der.py`, `independent_ramc.txt`, `independent_diarizen.txt`, `independent_community.txt`
- `meeteval_rescore.py`, `meeteval_rescore.jsonl`
- `frozen_commands.txt`
- `papers/`
