# DiCoW official reproduction: remaining GPU hours (read-only CPU analysis, 2026-11-29 12:43 KST)

Scope: `research_baseline/approved_scope.json` `dicow` = AMI SDM, AMI IHM-mix, LibriSpeechMix 1, LibriSpeechMix 2. Each has an
oracle condition and a DiariZen condition, so there are 8 conditions, each needed in installations a and b. Path: the untouched tree 4f100c0
with torch 2.7.0, one `src/main.py` process per condition (`tools/dicow_official_full.py` -> `tools/dicow_official_tree_check.py --condition`).

Labels: **M** = measured (file named), **E** = scaled estimate (scaling rule named). Every DiCoW GPU step holds both leases and about
13 GB, and a DiariZen batch-32 driver also takes both leases, so the steps below can only run one after another. Adding them up does
not double-count anything. In no number below did I add the wall times of jobs that ran at the same time. Lease-wait time is excluded.

## 0. Measurements used

| id | what | value | source |
|---|---|---|---|
| M1 | Official LSMix-1 oracle, installation a | Trainer `test_..._runtime` 2140.70 s, 1310 batches (2620 speaker inputs, batch 2) = 1.634 s/batch. Record wall 2147.6 s = **0.597 h** | `.artifacts/outputs/dicow-official-tree-condition-a-dicow-lsmix-1-oracle-ctc-native/attempt-001/decode.log` (Metrics line); `evidence/inputs/dicow-official-tree-condition-a-…json` started_unix 1795885308.87, finished_unix 1795887456.45 |
| M2 | Same, installation b | runtime 2122.16 s. Record wall 2940 s, of which about 13.5 min was **lease wait**: b's command was written at 02:41:04, and DiariZen AliMeeting A held the leases until its last RTTM at 02:54:31. AliMeeting B's first RTTM is at 03:31:01, right after b ended at 03:30:03. **b's GPU time is about 0.59 h, not 0.82 h** | condition-b decode.log; RTTM mtimes of `outputs/diarizen{,-independent}-b32-alimeeting` |
| M3 | LSMix-1 a vs b | 2620/2620 per-session [errors, length] identical; 2620/2620 `tcp_wer_hyp.json` byte-identical | the two tree-check records + their `wer/` folders |
| M4 | Official tree on AMI (pilot, torch 2.7.0, both leases): EN2002a, 4 speakers, 2 batches | oracle runtime **395.23 s**; DiariZen-segment runtime 397.33 s. The pilots ran at full speed: the same-day LSMix-1 pilot (group-00032) ran at 2.33 s/batch, and the full run took 2.31 s/batch on the same recordings | `outputs/dicow-official-tree-torch270-ami-sdm-{oracle,diar}/attempt-001/decode.log`; `…-torch270-lsmix-1-oracle` |
| M5 | Modified tree ts-asr-cuda-ctc (torch 2.8), AMI per-group Trainer runtimes | SDM oracle B: EN2002a 98.33 s, EN2002b 85.83 s, other 14 meetings 1077.27 s; total 1261.43 s. Official/cuda-ctc on EN2002a = 4.02x. SDM DiariZen-direct B 1297.1 s (diar/oracle 1.028). IHM/SDM on the same 14-meeting group (A, cuda-ctc) 1181.66/1097.38 = 1.077. IHM DiariZen-direct B 1327.1 s | `outputs/dicow-{independent-,}ami-*/group-*/attempt-*/decode.log`, `decode/runtime.json` (source) |
| M6 | DiariZen s80-md, batch 32, AMI SDM (recipes/ami.py) | a: 01:06:00 to last RTTM 01:25:11 = 19.2 min; b: 01:25:13 to 01:45:14 = 20.0 min | `logs/remediation-gpu-rest.log`; RTTM mtimes in `outputs/diarizen{,-independent}-b32-sdm` |
| M7 | DiariZen batch 32 per-file GPU cost (intervals between RTTM writes) | MSDWild 490 files (mean ≥72 s each): 1.55 s/file; files <60 s: median 0.43 s, minimum 0.18 s. Fit about 0.026 s per audio second (VoxConverse 0.0261, MSDWild 0.0260) | RTTM mtimes in `outputs/diarizen-b32-msdwild`, `diarizen{,-v2}-b32-voxconverse` + wav headers |
| M8 | Condition sizes | see the table below (computed from the manifests) | `data/manifests/...`, `data/manifests-diar/predicted/*.jsonl.gz` |

The modified-tree LSMix mask runs took 3.8–7.4 h. They are **not** a driver estimate, because they ran on CPU
(`tools/repeat_dicow.py:23` `CUDA_VISIBLE_DEVICES=''`, log `dicow-masks-lsmix-2-cpu.log`). The modified-tree LSMix Trainer runtimes
include restored batch checkpoints, so I did not use them either.

## 1. Remaining GPU hours per condition (central value [range])

| Condition | Oracle/Estimated | Audio h; cuts; speaker inputs (speaker-audio h) | A remaining GPU-h | B remaining GPU-h | Additional checks GPU-h (launcher / driver) | Total GPU-h | Research priority |
|---|---|---|---|---|---|---|---|
| AMI SDM | oracle | 9.06 h; 16 meetings; 63 inputs, odd (35.42 h) | **E** 1.55 [1.40–1.75] (1) | **E** 1.55 | launcher **E** 0.37 a + 0.37 b [0.31–0.40 each] (8) | **3.84** | 1 (highest) |
| AMI IHM-mix | oracle | 9.06 h; 16; 63, odd (35.42 h) | **E** 1.60 [1.40–1.85] (2) | **E** 1.60 | launcher **E** 0.38 + 0.38 [0.32–0.42] (8) | **3.96** | 1 |
| AMI SDM | DiariZen segments | 9.06 h; 16; 69 inputs predicted (39.0 h) (9) | **E** 1.60 [1.45–1.85] (3) | **E** 1.60 | driver **E** 0.33 a + 0.33 b [0.25–0.40] (M6) | **3.86** | 1 |
| AMI IHM-mix | DiariZen segments | 9.06 h; 16; 74 predicted (41.37 h) (9) | **E** 1.65 [1.45–1.95] (4) | **E** 1.65 | driver **E** 0.33 + 0.33 [0.25–0.45] (scaled from M6, same durations) | **3.96** | 1 |
| LSMix-1 | oracle | 5.40 h; 2620; 2620 inputs, even (5.40 h) | **0** (M1: Strict PASS, 1.6963) | **0** (M2) | launcher: even count, so it writes a record and exits without decoding (`tools/dicow_launcher_batch.py:59`): 0 | **0** | 3 |
| LSMix-1 | DiariZen segments | 5.40 h; 2620; 2629 predicted (5.42 h) | **E** 0.60 [0.59–0.65] (5) | **E** 0.60 | driver **E** 0.25 + 0.25 [0.15–0.40] (6) | **1.70** | 3 |
| LSMix-2 | oracle | 8.72 h; 2620 MixedCuts; 5240 inputs, even (17.44 h) | **E** 1.20 [0.95–1.25] (7) | **E** 1.20 | launcher: even, 0 | **2.40** | 2 |
| LSMix-2 | DiariZen segments | 8.72 h; 2620; 5207 predicted (17.34 h) | **E** 1.15 [0.95–1.25] (7) | **E** 1.15 | driver **E** 0.30 + 0.30 [0.20–0.50] (6) | **2.90** | 2 |
| **Sum** | | | **9.35** | **9.35** | launcher 1.50 + driver 2.42 | **22.6 [19.4–26.2]** | |

Scaling rules:
1. AMI SDM oracle. Two rules give a range:
   - M4 x M5 ratio: 395.23 s x 1261.43/98.33 = 5,070 s = 1.41 h;
   - M4 per speaker-second: 395.23/(4 x 2143 s) = 0.0461 s, times 127,526 speaker-s = 5,879 s = 1.63 h, plus up to 0.1 h for the
     one-lane batches where a batch straddles two meetings (all 13 boundaries after EN2002c).

   EN2002a is about 19 % denser per speaker-second than the rest (M5), so the low rule is the likelier one.
2. AMI IHM oracle: rule 1 x 1.04 (M5: x1.077 on 14 meetings; x0.83 on EN2002a/b with the default tree).
3. AMI SDM DiariZen: rule 1 x 1.028 (M5); the upper end uses the speaker-audio ratio 39.0/35.4.
4. AMI IHM DiariZen: x1.0 (M5: cuda-ctc diar about equal to oracle) up to x1.17 (speaker-audio 41.4/35.4).
5. LSMix-1 DiariZen: M1 x 2638/2629 (speaker inputs x 30-s windows).
6. LSMix drivers: 2620 files x 0.18–0.43 s (M7) plus model load; LSMix-2 adds a MixedCut render per cut (`utils/diarizen_diar.py`
   process_cut). This GPU path has never run. The 01:42 registration ran only a one-cut CPU smoke test.
7. LSMix-2: M1 x 5342/2629 = 1.21 h (Whisper pads every input to 30 s, so the cost follows speaker x window counts). Low end from
   the pilots' per-batch ratio, 1.87 vs 2.33 s.
8. Launcher mini-decode (AMI only): cut list [EN2002c (3 speakers), TS3003d (4), EN2002a (4)] = 11 inputs, 6 batches, 27,960
   speaker-s = 21.9 % of the condition. EN2002c is the only odd-speaker meeting, so under "unmodified cuts" this construction is
   already minimal.
9. "Predicted" = the speaker counts of the modified-tree DiariZen manifests. The official driver's counts are known only once it
   runs. The driver check found identical speaker counts on 92/92 sampled LSMix/Libri recordings, but it sampled no AMI meeting.

By kind of work (both installations):

| kind | GPU-h | note |
|---|---|---|
| Official whole-condition decode, oracle | 8.7 (E) | AMI SDM 3.1, IHM 3.2, LSMix-2 2.4; LSMix-1 done (M1/M2) |
| Official whole-condition decode, DiariZen segments | 10.0 (E) | needs that installation's passed driver record (`tools/dicow_official_full.py:53-64`) |
| Official segment-driver runs (`tools/dicow_official_diar.py`) | 2.4 (E) | 8 runs, one per condition per installation, none run yet |
| Launcher check (`tools/dicow_launcher_batch.py`) | 1.5 (E) | AMI only; 4 LSMix invocations are CPU no-ops. **Not read by `tools/results.py` / `status_levels.py` / `acceptance_test.py`** (grep): a registered report item (PROTOCOL.md 00:08), not a code gate for PASS |
| Fresh-sample (new-inference) check | 0 queued | DiCoW is not in the priority chain's `fresh_sample_check.py community dixtral diarizen`. Its DiCoW entry (`tools/fresh_sample_check.py:12,121-128` -> `tools/dicow_group_size_pilot.py`) decodes with the **modified** ts-asr-cuda-ctc tree (about 2 min, one lease), i.e. the history path. Re-pointed to the official tree on LSMix-2 recordings 256-511: about 0.15 h per installation (E, from the pilot's 1.87 s/batch) |
| CPU only | 0 | main.py's MeetEval runs inside the GPU step, after the decode loop, while the process still holds both leases: about 13 s for LSMix-1 (M1, log), seconds for EN2002a (M4 file times). CPU only, no lease: the per-session sum check, the launcher `calc_wer` re-score, `tools/results.py` / `status_levels.py` (about 20 s), the acceptance test, the audits |
| Comparison with the modified torch 2.8 trees | 0 | `identical_to_modified_tree` compares bytes of the stored `tcp_wer_hyp.json`/`ref.json` (`tools/dicow_official_tree_check.py:140-152`). It runs after `flock … main.py` has returned, so without a lease, and **nothing queued re-decodes with a modified tree** (PROTOCOL.md:297) |

## 2. 34 h vs the earlier "41–42 h"

`OVERNIGHT_REPORT.md:280-281`: DiariZen batch 32 about 6 h + DiCoW oracle about 17 h + DiCoW segment-driver about 17 h + Nemotron about 2 h =
**42 h**. The 8 h on top of DiCoW's 34 h are DiariZen (6 h) and Nemotron (2 h).
- DiariZen: actually used about 8.2 h of GPU from 03:30:03 to the 11:40:50 power loss, including about 1 h lost on the destroyed
  v2 VoxConverse B attempt (202/232 RTTMs), plus the re-run from 11:51:58. At 12:38 the re-run had 151/232 files (29.5/43.5 h of
  audio), about 21 min left at A's rate (rest log: A took 66.9 min).
- Nemotron's 2 h is spent only if the post-reboot smoke test passes (`recipes/priority_chain_20261129.sh` step 2/4).
- The 42 h left out the chain's new-inference check, about 30 min by the chain's own comment.
- The DiCoW part itself is about 22.6 h, not 34 h. My reading of where the 34 h came from (an inference, not documented in any file):
  - "AMI one installation about 3.5 h" equals 395 s x 32 batches = 3.51 h, i.e. the EN2002a pilot's 395 s (which covers **two**
    batches, see the bar-creation note below) taken as the cost of one batch.
  - 2 x (3.5 + 3.5 + 1.2) = 16.4 h, about 17 h for the oracle half. The segment half adds the same decodes plus drivers.
  - With M4/M5 one AMI decode is about 1.4–1.75 h, so the 8 AMI decodes come to about 12.8 h instead of 28 h.
  - Note: HF's ProgressCallback creates the tqdm bar after the first batch (`env/dicow-official-torch270/.../transformers/trainer_callback.py:658-662`), so the
    pilot bar's "2/2 [02:57]" excludes batch 1. The Trainer `runtime` (395 s) covers both.

## 3. Redundant or risky work still queued

| item | status | GPU at stake | removing or fixing it changes A/B independence? |
|---|---|---|---|
| Re-decode of passed LSMix-1 oracle (rest queue calls it for a and b) | **Skipped, not re-decoded.** `dicow_official_full.py:65` reuses the record: tree-check SHA 0274e3e4… = current file, returncode 0, env matches, sums agree, no diar manifest. It only rewrites `dicow-official-full[-b]-…json` (CPU) | 0 now; 2 x 0.6 h if `tools/dicow_official_tree_check.py` is edited before those steps | No; both records already exist. Dropping the two calls only removes the risk |
| Driver and launcher steps are not restart-safe | `dicow_official_diar.py:49` and `dicow_launcher_batch.py:72` always open a new attempt (no skip-if-passed). After a restart (this machine rebooted today), followup3/4 repeat every driver and AMI launcher mini. DiariZen GPU output is not bitwise repeatable, so a re-run driver can change the manifest SHA, and `dicow_official_full.py` then **re-decodes the already-passed DiariZen condition** | up to 2.4 h drivers + 10 h decodes + 1.5 h launcher | No, if the skip only accepts that installation's own passed record (current tool SHA, same manifest SHA) |
| Duplicate driver runs | None inside the queues: one driver per condition per installation, as registered (01:42). DiariZen's own AMI SDM batch-32 RTTMs (`diarizen{,-independent}-b32-sdm`) come from the same model on the same audio but through `recipes/ami.py`, not the DiCoW release driver. Reusing them saves about 0.66 h but contradicts the registration, so I do not recommend it | (0.66) | It would not mix A and B (a->a, b->b), but it is a protocol change |
| Repeated launcher checks | Not repeated. 4 of the 8 invocations are LSMix CPU no-ops. Each AMI mini is 22 % of a condition, but the construction is the registered minimum | 0 | No |
| Duplicate scoring | None on GPU (all scoring is CPU or seconds inside main.py) | 0 | No |
| Modified-tree comparisons | None queued. Latent: (i) the DiCoW fresh-sample check decodes the modified tree (about 2 min) and would run in `recipes/final_verification.sh` (`reproduce.py --baselines --fresh-sample`) once DiCoW is READY; (ii) `tools/reproduce.py:86-89,130` SETTINGS `dicow` still runs `tools/night_dicow_worker.py` (modified tree). All 16 approved-scope modified-tree folders are complete (score.json), so this is CPU verification, but of the history path; (iii) `--freeze` takes `provisional_until_direct_check` from group-level torch270 pilots (`tools/dicow_official_checks.py`), and none exists for AMI IHM oracle/diar or LSMix-1 DiariZen. That must not be fixed by running new pilots (about 0.1–0.4 h, redundant); point it at the whole-condition records instead (CPU code change) | about 0.03 now; 0.1–0.4 avoidable | No |
| followup3 and followup4 both wait for the same "remaining queue done" line | They start together and race on `flock`, which keeps no order, so the order is uncontrolled. No duplicate work. If the rest queue is replaced by `recipes/dicow_official_queue_20261129.sh` (the priority chain kills it when that file exists), the line is never written, and pids 15479/15504 wait forever. They should be stopped explicitly, so a later resume cannot start them as duplicates | 0 | No |

Open gap (not counted above): the predicted DiariZen counts for AMI SDM (69), LSMix-1 (2629) and LSMix-2 (5207) are odd, so the same
8-process last-batch deviation would apply. The 00:08 registration and `dicow_launcher_batch.py` (`assert '-oracle'`) cover oracle
conditions only. Covering it would cost about 0.35–0.45 h per installation for AMI SDM and about 0.02 h per LSMix condition. That is
the user's decision.

## 4. Options

| | GPU-h | saving vs A | verification strength | research-baseline use | Strict PASS / READY under current rules |
|---|---|---|---|---|---|
| **(A) current scope, A and B full** | 22.6 [19.4–26.2] | – | Every recording decoded twice by independently built installations (LSMix-1: 2620/2620 hypotheses identical, M3) | all 8 conditions at once, after about 22.6 GPU-h | **Yes**, if both are inside 0.10 on each condition, plus the re-audit |
| **(B) A full; B on a representative sample decoded independently, with its own driver on the sample; all A outputs re-scored in B** | about 12.1. A: 11.3 (decodes 9.35 + drivers 1.21 + launcher 0.75). B sample about 0.8: 1 meeting per AMI condition (EN2002a about 0.11 h, M4) and 256 recordings per LSMix condition. Re-scoring is CPU. +0.75 with B launcher; +1.3 for 4 meetings per AMI condition | about 10.5 h (43–46 %); about 9 h with the larger AMI sample | Weaker. It catches systematic installation faults (bad build, kernel) and checks that B's scorer is reproducible. It cannot catch divergence outside the sample: long-form AMI decoding, the odd last batch, late meetings. Re-scoring adds little, because MeetEval on fixed hypotheses is deterministic | A numbers for all 8 conditions about 10 h sooner, but labelled differently (not Strict PASS) | **No.** It breaks the 23:36 registration (PROTOCOL.md:303, "A and B each decoded the whole condition in their own process"). It also fails `tools/results.py` `audit_resolved` (needs `dicow-official-full-b` with whole_condition and recordings = condition count), and the user's 00:15 "no new verification systems or criteria". DiCoW would not become READY without a new rule from the user |
| **(C1) A/B full, meeting conditions first (same work, new order)** | 22.6 | 0 | same as A | the 4 AMI conditions are all done after about 14.1 h (15.6 h with their launcher checks), vs 21.1 h in shortest-first order and about 21.1 h in the current queue order | **Yes**, at the same time as A |
| (C2) meeting conditions only now, LSMix-1 DiariZen and LSMix-2 deferred | 15.6 | 7.0 | same per condition | AMI baselines complete; LSMix-2 oracle/DiariZen and LSMix-1 DiariZen stay PROVISIONAL | **No READY**: the approved scope contains them. A scope change and re-audit would be the user's decision |

## 5. Recommended order (shortest completion first, one serial queue)

Rules followed: A then B for each condition (B only after A, as preferred). A DiariZen decode runs after that installation's passed
driver. An AMI launcher check runs after that installation's whole-condition oracle decode. Tables (CPU, about 1 min) run after each
pair. Conditions whose estimates overlap within uncertainty are ordered by research priority.

| # | step | est. h | cumulative h | dependency |
|---|---|---|---|---|
| 1 | driver a LSMix-1 | 0.25 | 0.25 | none. Also the first GPU run of the driver path, so it de-risks it cheaply |
| 2 | decode a LSMix-1 DiariZen | 0.60 | 0.85 | 1 passed |
| 3 | driver b LSMix-1 | 0.25 | 1.10 | none |
| 4 | decode b LSMix-1 DiariZen -> **condition complete** | 0.60 | 1.70 | 3 passed |
| 5 | decode a LSMix-2 oracle | 1.20 | 2.90 | none (its launcher check is a CPU no-op, any time) |
| 6 | decode b LSMix-2 oracle -> **complete** | 1.20 | 4.10 | none |
| 7 | decode a AMI SDM oracle (new attempt-002; attempt-001 stopped, no record) | 1.55 | 5.65 | none |
| 8 | decode b AMI SDM oracle -> **complete** | 1.55 | 7.20 | none |
| 9–12 | driver a LSMix-2 0.30, decode a 1.15, driver b 0.30, decode b 1.15 -> **complete** | 2.90 | 10.10 | driver before its decode |
| 13–14 | decode a, then b, AMI IHM oracle -> **complete** | 3.20 | 13.30 | none |
| 15–18 | driver a AMI SDM 0.33, decode a 1.60, driver b 0.33, decode b 1.60 -> **complete** | 3.86 | 17.16 | driver before its decode |
| 19–22 | driver a AMI IHM 0.33, decode a 1.65, driver b 0.33, decode b 1.65 -> **complete** | 3.96 | 21.12 | driver before its decode |
| 23–26 | launcher AMI SDM a 0.37, b 0.37; AMI IHM a 0.38, b 0.38 | 1.50 | 22.62 | 7 / 8 / 13 / 14 |

- Mean completion of the 7 remaining conditions:
  - this order: 10.6 h;
  - meeting-first (C1): 12.7 h, but all AMI conditions done 7 h sooner;
  - current queues (all a, then all b, then followup3/4 racing): about 13.6 h. Its first PASS (AMI SDM oracle) comes only at about 5.9 h.

  Total GPU time is the same in all three, so the time to READY does not change.
- If the re-auditor wants the launcher values with the AMI oracle conditions, run steps 23–24 after step 8 and 25–26 after step 14
  (+0.74 / +0.76 h delay to everything later).
- Start: DiariZen v2 VoxConverse B should end about 13:00. The chain then runs tables, the smoke test and the new-inference check
  (about 30 min). DiCoW can therefore start about 13:35 if the Nemotron smoke test fails, or about 2 h later if it passes. With about
  22.6 h it would finish about 12:00–14:30 on 11-30 (estimate).
- Before running: keep `tools/dicow_official_tree_check.py` and `tools/dicow_official_full.py` unchanged. Changing the first forces
  LSMix-1 re-decodes; changing either makes the existing records stale. Add a skip-if-passed for drivers and launcher minis, so a
  reboot does not repeat them.
