# Codebase cleanup (2026-11-30): inventory, entry points, candidates (branch `baseline-codebase-cleanup`)

Done after DiCoW v3.3 became the fourth BASELINE READY (commit eafded192), in a separate git worktree on its own branch, so the
approval package and the running GPU queue were not touched. Integrity comes before brevity: nothing verified was changed only for
style, nothing was deleted or moved.

## Recovery point (before any cleanup step)
- Local tag `baseline-4ready-20261130` = 9e00f307c on `baseline-community-ready` (four READY models; not pushed).
- `research_baseline/BASELINES_FROZEN.json` SHA-256 7f72cfc01572d00d..., `audit/REAUDIT.json` 7c00690387306e53....
- Running at that time: GPU queue `recipes/dicow_official_queue_20261130_zero_cost.sh` (pid 2344431) and the GPU boundary
  `recipes/gpu_boundary_20261129.sh` (pid 2345611, waiting for vm.swappiness=1 for Nemotron). Models, data, outputs and logs live in
  `.artifacts` (not tracked; not present in this worktree, so no cleanup step can reach them).

## Structure
- `tools/` (450 files): runners of the official evaluations, scorers, the verdict code (`results.py`, `master_evaluation.py`,
  `publish_protocol_audit.py`, `status_levels.py`, `acceptance_test.py`), verification and audit helpers.
- `recipes/` (171): model-specific official commands (e.g. `ami.py` for DiariZen, `community_benchmark.py`), queues, boundary scripts.
- `patches/` (17): the documented local patches the acceptance test applies to the commits (modified-tree history included).
- `locks/` (72): environment locks, source commits, checkpoint hashes, dataset locks, the driver overlay shim copy.
- `research_baseline/`: approved scope, post-hoc decisions, cards, frozen manifest, open models, author requests.
- `evidence/`, `audit/`: measurement records, independent re-audits, negative tests, acceptance runs. All kept.
- `PROTOCOL.md`: every registration before a run or code change (hash-logged in `.artifacts/logs/protocol-registrations.log`).

## Entry points (existing commands; no new CLI)
| task | command |
|---|---|
| install the official environments / sources | `python3 tools/bootstrap.py`, then `tools/fetch_hub.py`, `tools/fetch_direct.py`, `tools/fetch_dataset.py` (reproduction_commands.md) |
| checkpoints and their integrity | `locks/hub.json`, `locks/direct.json`; checked by `python3 tools/acceptance_test.py` (section 2) |
| a model's official evaluation (both installations, resumes and skips finished work) | `python3 tools/reproduce.py MODEL [--installation A|B|both]` |
| only the commands and versions | `python3 tools/reproduce.py --show MODEL`, `--dry-run` |
| a dataset / condition | the per-model runner named by `--show` (e.g. `tools/dicow_official_full.py RUN --installation a`, `recipes/ami.py MODEL ...`) |
| resume an interrupted run | the same command (every runner skips finished work and resumes; DiCoW steps via `tools/dicow_step_done.py`) |
| official scorers / re-scoring of stored outputs | `python3 tools/results.py [--model M]` (tables) |
| re-verify stored results of every READY model | `python3 tools/reproduce.py --baselines` (reuse log in evidence/inputs) |
| new-sample inference | `python3 tools/reproduce.py --baselines --fresh-sample` (= `tools/fresh_sample_check.py`) |
| freeze, acceptance | `python3 tools/reproduce.py --freeze`; `python3 tools/acceptance_test.py` (`--negative-tests`) |
| status | `python3 tools/status_levels.py` (`evidence/status-levels-by-model.csv`), `tools/remaining_conditions.py`, `tools/dicow_condition_status.py` |

Per model (from `tools/reproduce.py --show`): Community-1 `recipes/community_benchmark.py` (+ `tools/run_community_benchmark.py`,
`tools/ramc_two_participant_rescore.py`); DiariZen `recipes/ami.py`; DiCoW `tools/dicow_official_diar.py`,
`tools/dicow_official_full.py`, `tools/dicow_launcher_batch.py`, `tools/dicow_step_done.py`; Dixtral `tools/dixtral_torch210_runtime.py`,
`tools/run_dixtral_asr.py`, `tools/night_dixtral_b.py`; Nemotron `tools/night_nemo_official.py`; LS-EEND
`recipes/lseend_official_test_step.py`, `tools/lseend_frame_rescore.py`; SPATEX `recipes/spatex_recovered_table.py`; PhaseCoder
`recipes/phasecoder_release_layout.py`. The authors' implementations differ and are not forced into one abstraction.

## Inventory (`evidence/codebase-inventory-20261130.json`, 615 code files of tools/, recipes/, research_baseline/, locks/)
Method: a read-only scan of every reference to each file (paths and imports in code, docs, the evidence records, audit/, systemd user
units, the run logs); "active" = reachable from the eight models' `reproduce.py --show` commands and the frozen scripts.

| category | files | meaning here |
|---|---:|---|
| ACTIVE | 63 | used by a current official command (incl. the running queue) |
| SHARED | 12 | active and used by several models or many tools |
| VERIFICATION | 272 | verdict code, acceptance, tests, and the one-off verifiers whose output records cite them by SHA-256 |
| RECOVERY | 21 | restore / resume / fetch / bootstrap / page-cache tools |
| EXPERIMENTAL | 73 | controls and probes whose results are evidence |
| LEGACY | 159 | earlier paths (modified-tree DiCoW, night queues, remediation chains), cited in PROTOCOL, logs or records |
| UNKNOWN | 15 | referenced nowhere (listed below) |
| REDUNDANT | 0 | no byte-identical duplicate exists; nothing is proven unnecessary |

35 files are bound into the frozen package (16 ACTIVE, 11 VERIFICATION, 8 SHARED).

## What was changed, and why so little
- No code change. Every active tool's SHA-256 is bound into its measurement records (e.g. `tool_sha256` of each DiCoW record), the
  verdict code into the four READY bindings, and the runner and scripts into the frozen manifest. Editing them for style would
  invalidate verified evidence (or force GPU re-runs) without changing a result; the directive forbids that, so they stay as they
  are. Legacy scripts are not moved either: records and logs name them by path.
- Added: this file and the inventory. Nothing else.

## Candidates for removal (need the user's approval; nothing deleted)
The 15 UNKNOWN files (no reference anywhere): `recipes/alimeeting_tier_reference.py`, `recipes/community_score.py`,
`recipes/diarizen_aishell_crossover.py`, `recipes/lseend_compare.py`, `recipes/nemotron_official_env.sh`,
`recipes/night_trackb_diar.sh`, `recipes/phasecoder_gi_control.py`, `recipes/phasecoder_pcm_probe.py`,
`recipes/phasecoder_rsl_calibration.py`, `recipes/phasecoder_rsl_dev_local.py`, `recipes/phasecoder_rsl_diagnostic.py`,
`recipes/phasecoder_rsl_vad.py`, `recipes/remediation_gpu_followup2.sh`, `research_baseline/lseend_to_rttm.py`,
`research_baseline/make_tables.py`. Impact if removed: none found (no reference, no bound hash); git history keeps them. Caution:
`recipes/nemotron_official_env.sh` may document how a Nemotron environment was built; keep it unless confirmed otherwise.

## Kept on purpose
LEGACY and EXPERIMENTAL code (232 files) stays: PROTOCOL.md registrations, evidence records, audits and logs cite it, and it is
needed to reproduce earlier results and to read the history (e.g. the modified-tree DiCoW path, the roster precondition of the
official DiCoW tools). Patches, locks, evidence, audits, negative tests, acceptance runs, failed runs and author requests: kept.

## Before / after
Only documentation was added, so: the eight models' states, Strict PASS 27/149 (27/81), approved scopes, output hashes, code and
checkpoint hashes, locks, the A/B structure, the READY bindings and the frozen manifest are unchanged (checked: `git diff
baseline-4ready-20261130 -- tools recipes patches locks research_baseline audit` is empty, and every script hash in
BASELINES_FROZEN.json equals the file on this branch). No GPU run was needed.
