# DiCoW approval round: dry run in a sandbox and the changes it showed are needed (prepared 2026-11-29 22:55-23:20, not applied)

Nothing here is applied to the real tree. The GPU queue was not touched and no lease was taken. Purpose: find before the approval
round what would stop or falsify a DiCoW BASELINE READY package, so that the round (once, after the eighth condition) runs without
surprises.

## Sandbox
- `git clone --shared --no-checkout` of the repository plus an rsync of `own/baseline` (HEAD 5298c0d4d). `.artifacts` is the
  same symlink; only tools that write below the package root ran (results.py, status_levels.py, reproduce.py --freeze,
  acceptance_test.py, the negative tests), so `.artifacts` was only read.
- The prepared verdict-code fix (`../verdict-code-fix-20261129/verdict-code-fix.patch`) applied.
- **Simulation only, never written to the real tree:** the DiCoW approved scope narrowed to LibriSpeechMix 1 and 2 (the four
  conditions verified so far), and `audit/REAUDIT.json` entries written by the sandbox with the current fingerprints and the
  auditor field "SANDBOX SIMULATION (not an audit)". This makes status_levels compute DiCoW READY so that freeze and acceptance
  exercise the DiCoW package. It is not an audit and decides nothing.

## What the dry run showed (`acceptance-sim1.log`, before the changes below)
With the current `tools/reproduce.py`, `tools/fresh_sample_check.py` and `tools/acceptance_test.py`, a DiCoW package would pass
acceptance except for the fresh sample (and the reuse log and the card, both expected at this stage). But it would pass for the
wrong reason:
1. The frozen DiCoW package names the modified-tree worker (`tools/night_dicow_worker.py`) as its command and the modified-tree
   environments `dicow-paper` / `dicow-independent`; installation b of the official path (`dicow-official-torch270-b`), the
   official tools (`tools/dicow_official_full.py`, `_diar.py`, `_tree_check.py`, `dicow_launcher_batch.py`), the segment driver's
   DiariZen environments and the DiariZen s80-md and embedding checkpoints are not in it.
2. Acceptance checks the source trees `src/ts-asr`, `src/ts-asr-cuda-ctc`, `src/ts-asr-compact-ctc` (modified trees, history) and
   not the two official exported trees that produced every A/B record (`src/ts-asr-pristine-4f100c039dd1`, `-b`; not git
   repositories, so the existing tree check cannot read them). The segment driver's overlays are not checked at all.
3. The freeze marks a PASS "provisional until direct check" from the old modified-tree identity checks
   (`tools/dicow_official_checks.py`), which no longer apply now that the official tree is the measurement itself
   (LibriSpeechMix 1 DiariZen came out provisional for that reason only).
4. The fresh-sample entry still runs the modified-tree pilot (already known; the user decision on the fresh-sample option is
   pending).
5. **In the prepared verdict-code fix itself** (a new, concrete defect, so the fix is amended, see below): the strict official-pair
   check `dicow_official_pair` runs only for AMI rows, and requires 16 recordings. The four LibriSpeechMix PASS rows of the
   approved scope therefore go through without it, and their master-table `evidence_path` lists only the modified-tree folder
   (history), not the official records that make them PASS.

## Changes prepared (sandbox, files in this folder)
- **Fix v2** (`../verdict-code-fix-20261129/verdict-code-fix-v2.patch`, replaces v1 at the round; addendum diffs
  `v2-addendum-*.diff` there): `dicow_official_pair` is applied to every DiCoW PASS row (AMI and LibriSpeechMix alike), and its
  recording count is the scored run's own `score.json` count, as `results.audit_resolved` already uses, instead of 16. The check
  is not loosened. Negative tests extended to 25 cases (`test_dicow_official_pair-v2.py`): also "count other than the scored
  run" and "scored roster missing"; a DiariZen-segment RUN is now tested on its own real driver records.
- **reproduce.py** (`reproduce.diff`): the DiCoW entry is the official path for the 8 approved conditions, per installation:
  segment driver (DiariZen-segment conditions), whole-condition decode, launcher check, each skipped when its passed record was
  written by the current tool on an unchanged cut set (`tools/dicow_step_done.py`, a new 19-line read-only helper: the same test
  the queue scripts use; the existing tools are not changed, because their SHA-256 is bound into every passed record). The
  modified-tree worker stays first, as the source of the scored rosters the official decode checks against (history, never a
  measurement). Environments: the two official installations; reference environments: the driver's `diarizen-gpu` /
  `diarizen-independent` and the roster's `dicow-paper` / `dicow-independent`. Checkpoints: DiCoW, DiariZen s80-md, embedding.
  Helpers frozen with it: the official tree check, `native_speaker_batches.py`, `run_dicow_primary.py`,
  `dicow_condition_status.py`, and the overlay shim copy. The freeze's DiCoW "provisional" list now means: a PASS whose row does
  not list both official records.
- **acceptance_test.py** (`acceptance_test.diff`): for DiCoW, every file of the pinned commit must equal its blob in both
  exported official trees, with nothing else there but `__pycache__`; each driver overlay must hold exactly lhotse, audioread,
  click, cytoolz, lilcom and toolz at the versions of `locks/environments/dicow-official-torch270.txt`, and its
  `sitecustomize.py` must equal the committed copy `locks/dicow-diarizen-driver-overlay-sitecustomize.py` (copied byte for byte
  from the overlay that made the driver records; SHA-256 00298866...). The existing checks stay.
- **fresh_sample_check.py** (`fresh_sample_check.diff`): the DiCoW entry runs the official tree of installation a exactly as
  the decodes of record ran (one src/main.py process, both leases), on LibriSpeechMix 2 speakers: the first 16 recordings with
  oracle turns, the same recordings with installation a's DiariZen segments (extended to an even item count so every batch equals
  the whole decode's), and the official segment driver on the first 4 recordings. Every per-recording file (ref.json,
  tcp_wer_hyp.json, tc_orc_wer_hyp.json; RTTM for the driver) is compared byte for byte with the stored measurement of record.
  Run only at the round, with the user's choice of fresh-sample option.

## Results in the sandbox
- Tables with fix v2 (`tools/results.py`, `tools/status_levels.py`, exit 0): against fix v1, only the `evidence_path` of the five
  DiCoW PASS rows changes (each now lists its official records a and b, plus both driver records for DiariZen segments); no
  status changes; no row of another model changes. DiCoW 5 PASS (AMI SDM oracle, LibriSpeechMix 1 and 2 oracle and DiariZen).
- Negative tests v2 on five real conditions (AMI SDM oracle, LibriSpeechMix 1/2 oracle, LibriSpeechMix 1/2 DiariZen with their
  own driver records): 25/25 cases behave on each (`../verdict-code-fix-20261129/v2-negative-tests/`).
- Step tests of the drafted reproduce entry, on the records as of 22:55: passed for the five verified conditions; "run" for the
  AMI IHM oracle, the AMI DiariZen conditions and the LibriSpeechMix 2 DiariZen launcher check b (not done yet), and also for the
  four LibriSpeechMix oracle launcher records, which an older tool version wrote (even item counts: at the round's reuse they
  are rewritten by the current tool on the CPU, no GPU).
- Freeze (simulated READY): the DiCoW package lists 6 environments, 3 checkpoints, 26 scripts and helpers, no provisional
  condition, and the official records of each PASS.
- Acceptance (`acceptance-sim2.log`): 213/229. The new checks pass on the real files: both exported official trees 82/82 files
  equal to the commit's blobs and nothing extra; both overlays exactly the six distributions at the DiCoW lock's versions, shim
  equal. Approved-scope failures 4, all expected at this stage: no fresh-sample evidence of the current fresh-sample tool for
  any READY model (2 checks: changing the tool makes the 13:01 evidence of the three READY models stale, as reported before), no
  reuse log bound to the changed tools, and the card does not yet say DiCoW READY. The 12 outside-scope failures are the known
  ones (RAMC and MSDWild references), unchanged.
- CPU plumbing test of the drafted fresh-sample entry (`cpu-plumbing/`, outputs in the scratchpad only, no lease, CUDA hidden,
  one cut per sample; bf16 and flash attention turned off in the harness only because the CPU has neither): all three samples
  ran to the end (exit 0) and every compared file was found and compared (oracle 3/3, DiariZen segments 3/3, driver RTTM 1/1,
  all equal even on the CPU). This shows only that the entry's paths, commands and comparison work; the identity verdict of
  record is the GPU run at the round.

## At the round (in addition to `../verdict-code-fix-20261129/README.md`, procedure)
1. Apply `../verdict-code-fix-20261129/verdict-code-fix-v2.patch` (instead of v1), add `test_dicow_official_pair-v2.py` as
   `tools/test_dicow_official_pair.py`, and apply `dicow-package-entries.patch` (reproduce, acceptance, fresh-sample entries, the
   helper, the shim copy). Both patches apply to HEAD 5298c0d4d (`git apply --check`).
2. Then as planned: tables, independent audit (also of these two patches), the READY bindings re-confirmed once, reuse, the
   fresh sample (needs the user's choice of option), freeze, acceptance, the DiCoW card section.
