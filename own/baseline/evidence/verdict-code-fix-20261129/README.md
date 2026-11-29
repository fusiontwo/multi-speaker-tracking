# Verdict-code fix for the DiCoW AMI pairing conflict (prepared 2026-11-29, not applied)

Approved by the user ("DiCoW Completion & Verdict-Code Conflict Resolution" §1). Prepared and tested on CPU in a separate sandbox
(git clone --shared + rsync of own/baseline, `.artifacts` symlinked read-only), while the GPU queue ran. The real
`tools/publish_protocol_audit.py` and `tools/results.py` are unchanged. The fix is applied only after all eight DiCoW conditions
are done, and an independent auditor then verifies it.

## Defect
- When a DiCoW AMI condition passes on the official tree, `tools/results.py:1111-1117` requires
  `evidence/inputs/dicow-ami-<ch>-<turns>-native-paired.json` to name the modified-tree A/B runs (history). After that,
  `results.py:1209-1221` makes the official records the row's A/B, and `tools/publish_protocol_audit.py:320-324` requires the same
  paired file to name the row's refs. No data satisfies both, so the first official-tree AMI PASS (AMI SDM oracle,
  2026-11-29 19:36) stopped the table build at 20:15.
- `results.py` had already written three of its tables before the failing check, which left an inconsistent set.

## Fix (`verdict-code-fix.patch`, +64/-9 lines in the two files)
1. `publish_protocol_audit.dicow_official_pair(row, ck, hub, commit)`: a DiCoW AMI PASS is backed only by the condition's two
   official whole-condition records (installations a and b) and their tree-condition records, plus, for DiariZen-segment runs,
   the two driver records. The modified-tree paired record stays history in results.py, where it is checked for the history runs
   as before, and it can no longer back a PASS. The check requires:
   - the row's B is `dicow-official-full-b-<run>`;
   - the row's checkpoint is the frozen DiCoW revision, and the decode command used `models/dicow`;
   - both records exist, name the run and their own installation, and passed on the whole condition (16 of 16 recordings);
   - each record was written by the current `tools/dicow_official_full.py` from the pinned source commit;
   - the bound tree records are unchanged, and each tree decode exited 0 with per-session sums that agree with main.py;
   - each score equals the row's;
   - A and B decoded the same cut list in different installations;
   - for DiariZen-segment runs, each driver record passed, belongs to its own installation, and produced the segments the decode
     read.
   The old assertion is replaced by this stricter check for the official pair. It is not removed or loosened.
2. `results.py`: all tables or none. The six outputs written by the table step (evidence/results.csv, model-status.csv,
   master-evaluation.csv, master_evaluation.csv, official_protocol_manifest.json, root_cause_report.md) are snapshotted. If
   anything fails before `publish_protocol` returns, all six are restored byte for byte. REPORT.md is written only after success.

## Tests (sandbox)
- Before the fix (`sandbox-run0-before-fix.log`): the same failure at line 323; three tables partly rewritten.
- With the fix (`sandbox-run1-with-fix.log`): exit 0. Only DiCoW rows change (AMI SDM oracle PASS; manifest evidence = the four
  official records). Strict 23 / 149.
- Negative tests (`test_dicow_official_pair.py`, `negative-tests-result.json`): 23 / 23 behave as expected.
  - The real records are accepted.
  - The following are all rejected: wrong run ID, the modified-tree history B, a record of another run, missing A, missing B,
    swapped installations, another checkpoint revision, another model folder, a record that did not pass, an evaluation that was
    not the whole condition, 15/16 recordings, a tree decode with exit 1, an older tool version, a bound record changed after the
    fact, another source commit, a score other than the row's, and A and B from one installation.
  - Synthetic DiariZen-segment cases: both drivers passed is accepted; a missing driver, a driver that did not pass, other
    segments and the other installation's driver are rejected.
- Rollback (`sandbox-rollback-injected-failure.log`): with a failure injected into publish (decode a recorded with another model
  folder, binding kept valid), `results.py` exits 1 and all seven output files are byte-identical to before.
- READY models (`fingerprint-with-fix-*.json`): for community, dixtral and diarizen the scope rows and scope entries are identical
  to `audit/REAUDIT.json`. Only the verdict-code hashes of the two changed files differ.
- Acceptance dry run (`sandbox-acceptance-with-fix.log`): 193/211. All 6 approved-scope failures are the expected consequences of
  the code change: the frozen scripts of the three packages changed, the reuse log is not bound to the new tools, and there is no
  current READY binding. No other check fails.

## Procedure at the DiCoW approval round (no GPU re-inference)
1. Apply the patch and add `tools/test_dicow_official_pair.py`; rebuild the tables (`tools/results.py`, `tools/status_levels.py`).
2. Independent auditor: review the diff, run the negative tests (also on the real AMI DiariZen-segment records by then), confirm
   that the READY models' scope rows are unchanged, and write the re-confirmed bindings once in `audit/REAUDIT.json`, together
   with the DiCoW verdict.
3. `python3 tools/reproduce.py --baselines` (reuse, CPU), `--freeze`, and acceptance in a sandbox.

## Amendment v2 (2026-11-29 23:05, prepared, not applied): a new concrete defect in v1
- Found by the sandbox dry run of the approval round (`../dicow-approval-prep-20261129/README.md`): in v1, `dicow_official_pair`
  runs only for AMI rows and requires 16 recordings. The four LibriSpeechMix PASS rows of the approved scope therefore became
  PASS without the official-pair check, with only the modified-tree folder (history) in their `evidence_path`.
- v2 (`verdict-code-fix-v2.patch`, replaces v1; the difference: `v2-addendum-publish_protocol_audit.diff`): the check runs for
  every DiCoW PASS row, and the recording count it requires is the scored run's own `score.json` count (as
  `results.audit_resolved` uses), so a LibriSpeechMix condition must cover its 2620 recordings exactly as an AMI one its 16.
  Nothing is loosened; `results.py` is the same as in v1.
- Negative tests v2 (`test_dicow_official_pair-v2.py`, `v2-addendum-test.diff`): 25 cases, adding "count other than the scored
  run" and "scored roster missing"; a DiariZen-segment run is tested on its own real driver records. 25/25 behave on AMI SDM
  oracle and LibriSpeechMix 1/2 oracle and DiariZen (`v2-negative-tests/`).
- Tables with v2 in the sandbox: only the `evidence_path` of the five DiCoW PASS rows changes; no status and no other model's row.

## Amendment v3 (2026-11-30 01:32-02:25, prepared, not applied): the independent re-audit's Major findings and the integrity gate
Registered in PROTOCOL.md 2026-11-30 01:32 (DC-M1..M3) and 02:02 (integrity gate) before the code changed. Files:
`verdict-code-fix-v3.patch` (publish_protocol_audit.py, results.py; replaces v1/v2), `dicow-package-entries-v2.patch`
(reproduce.py, acceptance_test.py, fresh_sample_check.py, dicow_step_done.py, the overlay shim copy; replaces
`../dicow-approval-prep-20261129/dicow-package-entries.patch`), `test_dicow_official_pair-v3.py`.
- `dicow_official_evidence(run, commit)` checks a condition end to end per installation against its expected installation and the
  stored outputs: record, tree record, decode command / log / command.json / attempt folder, all_session_wer.csv (hash, every
  manifest cut once, per-session values, sums, main.py's tcpWER), driver (tool, model, environment, every cut, cut set read by
  the decode), launcher record (tool, items, cut set, run after the decode, odd count: decoded and identical or re-scored). The
  count is the registered condition's, never a modified-tree folder's. results.py: any problem -> that row PROVISIONAL (the
  tables still build); every 8-process value must be inside the tolerance too, else SCORE_MISMATCH. A DiCoW PASS row's evidence
  is the two official attempts and records only; no modified-tree record (folder, EMMA receipt, conditioning trace).
- acceptance: every frozen DiCoW PASS re-verified (frozen SHA-256 of its records and per-session tables, the same end-to-end check,
  frozen values) and every session re-scored with meeteval tcpWER collar 5 from the stored ref.json / tcp_wer_hyp.json in the
  installation's own environment. The freeze binds the official records and tables by SHA-256 and names the run.
- diagnostic-results.csv joins the all-or-nothing table set.

Sandbox results (`v3/`, the real tree unchanged; the four LibriSpeechMix oracle launcher records were re-run on the CPU by the
current tool in the real tree first, older records kept as *-superseded-20261130.json):
- end-to-end cases `v3/adversarial_v3.py` (the re-audit's 21 + launcher L01-L06): 27/27 behave (`v3/adversarial-v3.log`); v2
  let 13 of the 21 through;
- negative tests v3 on five real conditions: 22/22, 22/22, 22/22, 27/27, 27/27 (`v3/negative-tests/`); the case "modified-tree
  scored roster missing" is now expected to be accepted (it is no evidence);
- tables: DiCoW 5 PASS (AMI SDM oracle, LibriSpeechMix 1/2 oracle and DiariZen), AMI IHM-mix oracle PROVISIONAL in the sandbox
  only because its launcher records came after the sandbox's commit; Strict PASS 24; no modified-tree path in any DiCoW PASS row;
  community, diarizen, dixtral: scope rows and scope entry equal to audit/REAUDIT.json, only the verdict-code hashes of
  acceptance_test.py, publish_protocol_audit.py and results.py differ (`v3/ready-bindings-with-v3.json`);
- acceptance with DiCoW READY simulated in the sandbox (never approval evidence): 228/244; the new DiCoW checks pass (5 official
  evidence checks, 10 re-scores equal to the records); the 4 approved failures are the round's own outputs still to come (fresh
  sample, reuse log, card).

## Amendment v4 (2026-11-30 02:5x-03:40, prepared, not applied): the re-audit's phase-2a findings
Registered in PROTOCOL.md 2026-11-30 02:53 before the code changed. Files: `verdict-code-fix-v4.patch` (replaces v1-v3),
`dicow-package-entries-v3.patch` (replaces the earlier package-entry patches; adds research_baseline/post_hoc_decisions.json),
`test_dicow_official_pair-v4.py`.
- P2A-M1: an odd-count launcher check is verified from its own attempt (folder, mini cut list hashes, the batch recomputed from
  the cut set, main.py's Metrics line, the target speaker's hypothesis against the whole decode's, the re-score folder's
  hypothesis and ref.json, the 8-process value recomputed); acceptance re-scores the 8-process session with meeteval.
- P2A-M2: the official decode is DiCoW's implementation in the protocol manifest; a DiCoW PASS row cites only official records.
- P2A-m1: main.py's Metrics line re-read from the decode log; P2A-m3: installation b has no file (device, inode) of a's
  site-packages or tree, and other real paths (both venvs run the one base CPython interpreter, as venvs do; a first version of
  this check compared the interpreter itself and failed every row, fixed before any result was used); P2A-m4: test's other run
  relative to the tested one; P2A-m5: the AMI SDM DiariZen-label decision is attached to the DiariZen condition only.
Sandbox results (`v3/`; sandbox at HEAD a3744324e): end-to-end cases 32/32 (`v3/adversarial-v3.log`, the re-audit's 21 + L01-L11,
L07/L08 = the re-audit's N09/N09b); negative tests 22/22 x3, 27/27 x2; tables: DiCoW 6 PASS, Strict PASS 25, no modified-tree
citation in any DiCoW PASS entry of the manifest; community, diarizen, dixtral scope rows and entries unchanged (only the
verdict-code hashes of acceptance_test.py, publish_protocol_audit.py, results.py); acceptance with READY simulated in the sandbox
(never approval evidence): 235/251, the DiCoW checks all pass (6 official evidence checks, 12 condition re-scores, 4 re-scores of
the 8-process sessions); the 4 approved failures are the round's own outputs still to come (fresh sample, reuse log, card).

## Amendment v5 (2026-11-30 08:16-08:42, prepared, not applied): the re-audit's phase-2b part-1 findings
Registered in PROTOCOL.md 2026-11-30 08:16 before the code changed. Files: `verdict-code-fix-v5.patch` (replaces v1-v4),
`dicow-package-entries-v4.patch` (replaces v1-v3); the test is `test_dicow_official_pair-v4.py`, unchanged.
- P2B-M1: the driver's attempt is opened (cut set = the file inside it, an RTTM written by that run for every cut id, no
  failed-cut line in driver.log). P2B-m1: the launcher's single-process value and session must equal the whole decode's again.
  P2B-m2: the mini decode's own table must agree with its Metrics line; acceptance re-scores the mini decode's last session.
  P2B-m3: A and B decode attempts share no file. P2B-m4: an unreadable DiCoW record demotes its row only. P2B-m5: item 0 / N-1
  over cuts with speakers.
Sandbox results (`v3/`, sandbox at HEAD 7521def19): end-to-end cases 35/35 (L12 = the re-audit's N24c, L13 = N22, L14 a truncated
record); negative tests 22/22 x3, 27/27 x2; tables: DiCoW 7 PASS (IHM-mix DiariZen awaits its B record), Strict PASS 26; no
modified-tree citation in any DiCoW PASS row; community, diarizen, dixtral scope rows and entries unchanged; acceptance with
READY simulated in the sandbox (never approval evidence): 246/262, every DiCoW check passes (7 evidence checks, 14 condition
re-scores, 6 re-scores of the 8-process sessions and 6 of the mini decodes); the 4 approved failures are the round's own outputs.
