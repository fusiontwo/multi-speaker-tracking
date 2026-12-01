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
