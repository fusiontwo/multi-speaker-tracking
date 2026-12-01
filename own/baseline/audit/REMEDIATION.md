# Remediation of the independent audit (started 2026-11-28 22:33 KST)

Sources:
- `audit/diarization/FINDINGS.md` (D), `audit/asr/FINDINGS.md` (A), `audit/notready/FINDINGS.md` (N), `audit/machinery/FINDINGS.md` (M).
- The user's directive "CRITICAL — Independent Audit Remediation" (2026-11-28 22:30).

Rules applied:
- no PASS is kept to preserve a count;
- a decision taken after a result was known is adopted only with score-independent official evidence
  (`research_baseline/post_hoc_decisions.json`);
- partial-sample equivalence never resolves a deviation;
- nothing is final until a re-audit by reviewers who did not take part in these fixes has passed.

Holds in force since 22:33: the final verification and freeze (`strict-final-verification`), the DiCoW sample checks, and the
Nemotron and SPATEX GPU units are stopped. No commit or push has been made. The two DiCoW decode workers keep running.

Status legend: DONE = code or text changed and checked as stated; SCHEDULED = needs GPU time, queued; OPEN = not yet started.

| finding | what was wrong | fix | affected conditions | status |
|---|---|---|---|---|
| D-C1, M-M4 | LS-EEND PASS used the test step's 100 ms DER, adopted after the results | `tools/results.py`: the released `metrics.py` (README step 4) is the measured value in both installations; the 100 ms count is a labelled diagnostic | lseend AMI eval, dev, test oracle SAD | DONE: 21.213 / 21.568 / 17.597 MISMATCH, audit_verdict INVALID |
| M-M1, D-M2 | RAMC PASS used a reference chosen after the scores; the acceptance test re-scored another reference | the publisher RTTM is scored; status PROTOCOL_UNVERIFIED; two-participant values only in notes; author questions prepared | community RAMC; diarizen RAMC ×2 | DONE (status); OPEN (acceptance re-score rule, in M-M6 row) |
| M-M3, D-M3 | v2 AISHELL-4 PASS rested on a fixed seed registered after failures | the clock-seeded README pair is scored, with all 8 draws in the notes | diarizen v2 AISHELL-4 | DONE: A 10.011 / B 9.906 MISMATCH, INVALID |
| M-M5, D-M1 | NOTSOFAR-1 reference reconstructed, not flagged | adopted as the official NOTSOFAR challenge reference (official converter output, 526/526 training RTTMs) and disclosed in the post-hoc register and the master columns | diarizen NOTSOFAR-1 ×2 | DONE (disclosure); conditions PROVISIONAL for M-M9 |
| M-M9 (DiariZen) | every scored run uses batch 4, not the checkpoint's 32; equivalence on 8 recordings | `AUDIT_PROVISIONAL` in `tools/results.py`; resolution = batch-32 runs of each whole condition in both installations | diarizen 10 conditions | DONE (PROVISIONAL); SCHEDULED (batch-32 runs) |
| A-M1, A-M2, A-M3, A-M4, M-M9 (DiCoW) | modified trees under torch 2.8.0 (release pins 2.7.0); sample-only official checks; B shares A's files; DiariZen driver batch 4 | PROVISIONAL; resolution = untouched official tree, pinned torch 2.7.0, whole conditions, two separately built installations, official DiariZen driver | dicow 14 conditions (8 approved) | DONE (PROVISIONAL); SCHEDULED (official runs) |
| A-M6 | Dixtral card claimed an untested torchrun x8 equivalence | claim withdrawn; PROVISIONAL; resolution = controlled experiment reproducing the 8-process batch composition | dixtral LibriSpeechMix 1/2/3 | DONE (withdrawn, PROVISIONAL); SCHEDULED (control) |
| N-N1, M-M10 | 11 Nemotron PASS with max_batch_dur=3000, equivalence on 4 meetings | PROVISIONAL; card-command runs with gates | nemotron 11 conditions | DONE (PROVISIONAL); SCHEDULED |
| N-N2 | AliMeeting near input built locally, unflagged | flagged as judgment in the notes and the post-hoc register (not adopted) | nemotron AliMeeting near ×3 | DONE |
| N-N3, M-M8 | hard-coded readiness flags (Nemotron ready=True, Dixtral False) | `tools/status_levels.py` computes readiness from `research_baseline/approved_scope.json`, the master table and `audit/REAUDIT.json` | all models | DONE: 0 ready |
| M-M5 (D) | protocol/dataset "verified" columns set from the PASS status itself | `tools/publish_protocol_audit.py`: `protocol_verified` = verified_post_hoc_disclosed when an adopted post-hoc decision applies; new columns `audit_verdict`, `status_before_audit`, `post_hoc_decisions` | all | DONE |
| M-M2 | 11-28 rules not timestamped in git before their results | every post-hoc decision is listed with what was known when (`research_baseline/post_hoc_decisions.json`); from now on rules are committed before the runs they govern | all | DONE (register); rule in force |
| M-C1 | README cited an older passing acceptance run; the latest failed | README corrected; no acceptance result counts until the repaired test, its negative tests and the re-audit pass | package | DONE (text); OPEN (repaired test) |
| M-M6, M-M7 | failed evidence accepted (fresh-sample rc=1); scripts freeze and continue on failure; freeze omits verdict code | repair the existing verifiers with negative tests (FAIL on failed or missing evidence, empty or partial outputs, an unexecuted side, a scorer or reference mismatch, stale evidence, disagreement between cards, master and freeze) | package | OPEN |
| D-M4 | card: "our GPU reproduces those CPU RTTMs" false for the scored run | withdrawn on the card | diarizen AISHELL-4 | DONE |
| D-M6 | the single command cannot run from nothing (`--resume`, missing command.json) | to be repaired with the verifiers | package | OPEN |
| A-M5 | DiCoW reuse verification does nothing | to be repaired with the verifiers | dicow | OPEN |
| N-S1 | SPATEX "rebuilds the authors' scenes" untrue for 4_var_unmatch; wrong reason in a draft | corrected (coordinates, not counts) in PROTOCOL.md, BASELINE_CARDS.md and AUTHOR_REQUESTS.md; no 500-scene 4_var_unmatch set is built | spatex 4_var_unmatch | DONE |
| N-P1 | PhaseCoder request omitted the 1.5M checkpoint (and the loader problem) | added to `AUTHOR_REQUESTS.md` (items 8, 9 and in the draft) | phasecoder 3 conditions | DONE |
| N-T1 | Nemotron card tool linked only .wav (AliMeeting is .flac) | `tools/nemo_card_full_runs.py` links every manifest audio file | nemotron AliMeeting runs | DONE (not yet run) |
| N-T2 | feature test did not check recordings seen against the manifest | assertion added | nemotron | DONE (not yet run) |

Minor findings are handled in the same files when they touch a verdict. Their full list is in the four reports, and the re-audit
checks them.

Recount from scratch after the changes above (`python3 tools/results.py`, `python3 tools/status_levels.py`, 2026-11-28 22:45):
- 149 conditions: PASS 6, PROVISIONAL 38, MISMATCH 18, PROTOCOL_UNVERIFIED 11, PARTIAL 17, BLOCKED_ASSET 36, BLOCKED_ACCESS 20,
  NOT_STARTED 3;
- Strict PASS 6/149, all Community-1;
- READY models: 0.

## GPU remediation queue (2026-11-28 23:10; starts when the two running DiCoW decode workers finish, about 03:00-04:00)

GPU time below is estimated from measured runs. Each step holds both GPU leases and stops the queue if it fails.

| order | step | resolves | status | estimated GPU time |
|---|---|---|---|---|
| 1 | Dixtral launcher control (`tools/dixtral_launcher_control.py lsmix-1 lsmix-2 lsmix-3`) | dixtral 3 conditions (approved scope) | queued (`strict-remediation-gpu`) | about 3 h |
| 2 | DiariZen at the release batch 32, both installations (`recipes/remediation_diarizen_batch32.sh`) | diarizen 10 conditions (approved scope) | queued (`strict-remediation-gpu`) | about 23 h |
| 3 | DiCoW official tree, whole oracle conditions, installation a (`tools/dicow_official_full.py`) | dicow AMI SDM / IHM-mix / LSMix-1 / LSMix-2 oracle | queued | about 11 h |
| 4 | DiCoW official installation b, built with copied files from the same lock (`env/dicow-official-torch270-b`, `src/ts-asr-pristine-4f100c039dd1-b`) | the same 4 conditions, second installation | built and verified 23:05 (`evidence/inputs/dicow-official-torch270-b-build.json`): installed set = lock (101 pins, torch 2.7.0+cu128), 0 of 28,049 files share an inode with installation a, 27,996 RECORD hashes equal, the 82-file tree equals the commit's blobs | about 11 h |
| 5 | DiCoW DiariZen-segment conditions: the official driver `utils/diarizen_diar.py` (batch 32), whole conditions, then the official decode on its segments, both installations | dicow 4 DiariZen conditions | tool to write. The official driver swallows per-cut errors, so every cut must be checked for an RTTM | about 25 h |
| 6 | Nemotron gated card-command sequence (smoke test, controls, features, representatives, card runs) | nemotron 11 PROVISIONAL (not in the approved scope) | queued (runs second, after the Dixtral control) | about 7 h |
| 7 | SPATEX official batch-8 runs and the per-scene comparison | independent reproduction only | queued (runs third) | about 2 h |
| 8 | fresh-sample runs over every approved input path (after the verifier re-audit) | real new-inference check of the package | after the re-audit | about 1-2 h |

Total about 80 GPU hours, about 3.5 days of continuous GPU time. No result counts before the independent re-audit of the corrected
state and of the new runs.

The queue is one script, `recipes/remediation_gpu_queue.sh` (unit `strict-remediation-gpu`, log `.artifacts/logs/remediation-gpu-queue.log`).
Its order: Dixtral control, Nemotron, SPATEX, DiariZen batch 32, DiCoW official a, DiCoW official b, then the tables. Every
step's exit code is logged, and a failed step is listed at the end and makes the queue exit non-zero.

## Verifier repair (2026-11-28 23:40-23:58 KST, implementing session; the independent re-audit is still pending)

Measured with the re-auditor's unchanged bypass harness (`audit/reaudit-verifiers/harness.py`): 40 of 41 cases wrong before,
**0 of 41 after**; `python3 tools/acceptance_test.py --negative-tests`: 73/73 (it now also plants every harness bypass). After the
change `tools/results.py` + `tools/status_levels.py` give Strict PASS 6/149 and READY 0, both unchanged.
- M-M6 / M-M7: DONE for every case the harness and the negative tests plant. Every rule fails closed: logs with a failure, reuse
  logs not bound to the current tools (`# tools {...}` header, `EXIT 0`), unbound or stale fresh-sample evidence (stored outputs'
  SHA-256 are now recorded and re-checked), nested exit codes, zero-file comparisons, bare counts or duplicates as coverage, a
  missing start time, exit code or own log output, a self-attested reference hash, NaN scores, an ambiguous condition match
  (now blocks), and READY or "N Strict PASS" claims that disagree with the computed state, whatever the wording. The main flow calls
  every rule: coverage and reference provenance for every re-scored folder, both-sides for the Dixtral launcher control. The
  freeze lists every evidence file of the current tool version, so a failed check stays visible after a passing retry. Readiness
  also needs valid withdrawals and scope prefixes, and a REAUDIT.json entry bound by `tools/status_levels.py --fingerprint`.
- A-M5: superseded, not fixed. DiCoW is now measured only by official whole-condition records (below), and no reuse command
  re-scores those yet. OPEN.
- D-M6 (single command from nothing): not addressed. OPEN.
- New consequences, not resolved here: (1) the acceptance run at 23:56 finds no registered provenance (pinned-repository blob or
  adopted post-hoc decision naming the file's SHA-256) for the Community-1 AISHELL-4, AliMeeting, VoxConverse, MSDWild and RAMC
  references, nor for the DiariZen MSDWild, NOTSOFAR-1, RAMC and VoxConverse references. AMI and the DiariZen in-tree references
  are proven. (2) In `research_baseline/approved_scope.json`, the RAMC withdrawals of Community-1 and DiariZen carry the verdict
  PROVISIONAL, but the master status is PROTOCOL_UNVERIFIED. A PROVISIONAL condition cannot leave the scope, so this now blocks
  their READY until the scope file is corrected; it was not edited here. (3) Resolutions without a producing tool can never be
  met: DiariZen `diarizen-batch32-full[-b]` (the batch-32 queue writes only dscore), Nemotron `nemotron-card-command-cu13/cu12`,
  DiCoW `dicow-official-diarizen-driver`, and Dixtral `dixtral-torchrun-data-path`. The Dixtral rank-by-rank control alone no
  longer resolves Dixtral, because rank emulation is not a real 8-process run. Its LibriSpeechMix-1 record would otherwise have
  made that condition PASS at 23:47.
- DiCoW design change (coordinator, user directive §9 DiCoW): `tools/dicow_official_full.py` now runs the untouched official tree
  ONCE per whole condition (`tools/dicow_official_tree_check.py NAME RUN --condition`). The cut list is the condition's official
  manifest; it was checked equal to the scored groups concatenated in order for AMI SDM, AMI IHM-mix, LSMix-1 and LSMix-2. The
  measurement is main.py's own `Metrics` line, cross-checked against its per-session table. `passed` no longer requires identity
  with the modified tree, which is only reported (`identical_to_modified_tree`). In `tools/results.py`, environment A/B values of
  a DiCoW condition are the official installation a/b records once both are accepted. Modified-tree values are kept in the notes
  as history and cannot make a condition PASS. The single-process decode has not been run yet: memory and time on the 16 GB GPU
  are untested, and an interrupted decode restarts the whole condition.

## Community-1 independent re-audit (2026-11-29 00:18)

- Verdict: VERIFIED on all 6 approved conditions (`audit/reaudit-community/VERDICT.json`, `FINDINGS.md`). No condition has a Critical
  or Major finding.
- Package Major PF1: earlier finding D-M5 was only partly fixed; the two "verified" columns were still read off the status. Fixed
  00:25 in `tools/publish_protocol_audit.py`: `dataset_verified` and `independent_inference_verified` now say
  `verified_independent_audit` only for a condition_id an independent re-audit lists as VERIFIED. A PASS without one says
  `measured_not_independently_verified`. The fix is to be confirmed by the same auditor before it records `audit/REAUDIT.json`.
- The minor findings are disclosed on the card (AISHELL-4 run A input transport, VoxConverse B stitching, the AliMeeting reference
  origin).

## Community-1 BASELINE READY (2026-11-29 01:20)

- Computed by `tools/status_levels.py`: approved scope 6 conditions, 6 PASS; independent re-audit VERIFIED and bound
  (`audit/REAUDIT.json`, re-recorded by the auditor at 01:15 after reviewing every verdict-code change).
- New inference from empty folders on all 6 corpus input paths: RTTMs byte-identical (`evidence/inputs/fresh-sample-check-20261129-0007.json`).
- Reuse verification of the scored folders: `evidence/inputs/reproduce-baselines-reuse-20261129-0115.log` (EXIT 0).
- Frozen: `research_baseline/BASELINES_FROZEN.json`. Only computed-READY models are frozen, since `tools/reproduce.py` no longer
  hard-codes readiness.
- Acceptance test, run by the auditor (`audit/reaudit-community/acceptance_test_run2.log`): exit 0, 160/184 checks, 0
  approved-scope failures. The 24 failures outside the scope are reported, not hidden.
- Reference provenance: `audit/reaudit-community/reference_registry.json`, written by the auditor. It covers 716 truth files and 342
  hashes, each recomputed against its official source (pinned git blob, HF AISHELL/AISHELL-4 @aada727, joonson/voxconverse
  @24bf60be, the exact per-meeting split of DiariZen's pinned RTTM, the exact AVA time shift).

## Dixtral BASELINE READY (2026-11-29 02:40)

- Computed: approved scope 3 conditions (LibriSpeechMix 1/2/3, Table 3 "QA+Summ ft" row), 3 PASS; independent re-audit VERIFIED and
  bound (`audit/reaudit-dixtral/VERDICT.json`; the `dixtral` entry of `audit/REAUDIT.json` was written by that auditor at 02:28).
- Launcher deviation resolved:
  - a real 8-process `torchrun` data path: `evidence/inputs/dixtral-torchrun-datapath-*.json`;
  - an 8-rank GPU control on all three whole splits: `evidence/inputs/dixtral-launcher-control-*.json`;
  - B = A byte for byte.
- New inference: `evidence/inputs/fresh-sample-check-20261129-0201.json`. Reuse: `evidence/inputs/reproduce-baselines-reuse-20261129-0229.log`.
- Frozen: `research_baseline/BASELINES_FROZEN.json` (community, dixtral).
- Acceptance test: 178/202, 0 approved-scope failures. The auditor's sandbox copy is
  `audit/reaudit-dixtral/acceptance-test-20261129-0236-sandbox.json` (copied from its sandbox, which is not committed); the run in the package itself gives the same result.
- Minor findings disclosed on the card.
