# Independent audit: DiCoW v3.3 and Dixtral

Written by the independent ASR reviewer (fresh context, read-only, CPU only, `nice -n 19`), 2026-11-28 21:55-22:27 KST. The
reviewer's harness refused report files, so this text was saved verbatim by the coordinating session. Scripts:
`audit/asr/scripts/`; outputs (JSON evidence): `audit/asr/out/`. Nothing was modified; no locks or units were touched. One early
`git status` did not rewrite any repository index (index timestamps checked).

## Verdicts

| Model | Verdict | Reason |
|---|---|---|
| DiCoW v3.3 | **PROVISIONAL** | Numbers, data, references, scorer, checkpoint and A/B file separation all check out. But the scored outputs come from locally modified code under torch 2.8.0, and equivalence with the official implementation is shown only on small samples (none for 3 approved conditions). |
| Dixtral | **PROVISIONAL** | Official code unmodified, pinned runtime, checkpoint, data and scorer check out, and re-scoring is exact. The card claims a torchrun ×8 equivalence test that does not exist. |

No critical findings: no wrong number and no reproduction error was found.

## Major findings

**M1. Three DiCoW conditions are recorded as Strict PASS without the direct check the card requires.**
- Conditions: AMI IHM-mix oracle (`dicow-2b92bd83ac7be9ff`), AMI IHM-mix DiariZen (`dicow-44fb5097e1d2dfb8`), LSMix-1 DiariZen (`dicow-003ec4adb1616973`).
- `BASELINE_CARDS.md:45` calls them provisional.
- Yet they are `PASS` in `master_evaluation.csv`, `STRICT` in `evidence/status-levels.csv`, and listed under both `strict_pass` and `provisional_until_direct_check` in `research_baseline/BASELINES_FROZEN.json`.
- `research_baseline/README.md` counts "8" Strict PASS as "reproduced with the authors' code".
- The queued IHM oracle check (`recipes/dicow_final_checks.sh`, `group-00000 --first 1`) targets EN2002a. In both A and B that session was decoded by the legacy `ts-asr` tree, so even after the check runs, the CUDA-CTC path behind 14/16 sessions of A stays unchecked.

**M2. The scored DiCoW outputs are not the official implementation, and the card misstates what produced them.**
- The card says the scored path is `ts-asr-cuda-ctc`. Per-group `runtime.json` shows three code paths mixed:

| Condition | A | B |
|---|---|---|
| LSMix-1 oracle | 448 sessions `ts-asr-compact-ctc`, 2172 `ts-asr-cuda-ctc` | 352 compact, 2268 cuda |
| LSMix-2 oracle | 128 compact, 2492 cuda | 2620 cuda |
| AMI SDM oracle | EN2002a, EN2002b legacy `ts-asr` (no source recorded), 14 cuda | 16 cuda |
| AMI IHM-mix oracle | 2 legacy, 14 cuda | 2 legacy, 14 compact |

- All scored runs use torch 2.8.0; `requirements.txt` pins 2.7.0. This was not forced by the hardware: the pinned 2.7.0+cu128 environment ran on this GPU in all 9 official-tree checks. The CUDA-CTC kernel is a speed-up (14.6 s → 6.6 s in `evidence/inputs/dicow-cuda-ctc-raw-pilots.json`).
- The in-run check of the Triton kernel against the official loop is off by default (`recipes/dicow_ctc_recurrence.py`, `DICOW_CHECK_CTC_STATES` defaults to 0). Every production `ctc-recurrence.json` has 0 checks; the kernel was validated on only two short pilots with 5 state checks each.
- Direct official-check coverage of the approved conditions:

| Condition | Coverage | Path compared |
|---|---|---|
| AMI SDM oracle | 1/16 sessions (EN2002a, 8.7% of words) | legacy tree in A; equals B's CUDA-CTC file |
| AMI SDM DiariZen | 1/16 sessions | CUDA-CTC |
| LSMix-1 oracle | 32/2620 recordings | compact-CTC in both A and B; the CUDA path is never directly checked |
| LSMix-2 oracle | 32/2620 | CUDA-CTC |
| LSMix-2 DiariZen | 32/2620 | CUDA-CTC |
| IHM-mix oracle, IHM-mix DiariZen, LSMix-1 DiariZen | none | — |

**M3. The "independent installation B" is physically the same files as A.**
- DiCoW: `env/dicow-independent` shares 29,748 of 30,107 site-packages files (99.96% of bytes) with `env/dicow-paper` as identical inodes (`out/env_inode_overlap.jsonl`).
- Dixtral: the B runtime shares 17,596 of 30,419 files (60% of bytes); only torch, triton and the CUDA libraries are separate.
- A and B also share the source trees, checkpoint files and GPU, so A = B is a determinism check, not an independence check.
- The shared files are pristine: wheel RECORD verification found 0 mismatches in about 30k files per environment (`out/records_*.json`).

**M4. The DiariZen segment driver deviates from the official one, and its equivalence check skips the cases that matter.**
- The repository drives DiariZen at batch 4; the official `utils/diarizen_diar.py` uses the checkpoint's batch 32.
- The 92/92 check (`evidence/inputs/dicow-official-diarization-driver-check.json`) used the first and last 8 recordings of six splits. It includes no LSMix-1 and no AMI recordings.
- 79 of the 92 are ≤16 s, where batch size cannot matter; only one is over 20.8 s. LSMix-2 has 258 recordings over 20.8 s that were never checked.
- A and B both use batch 4, so their agreement does not cover this deviation.
- The card also cites the wrong evidence file for this check (`dicow-official-tree-torch270-*.json`).

**M5. DiCoW "reuse verification" does nothing for DiCoW itself.**
- In `evidence/inputs/reproduce-baselines-reuse-20261128-1812.log`, the DiCoW step prints only "large-gpu nothing left": the worker exits without verifying anything.
- The only checking is in `tools/results.py` → `verify_run`, which re-adds per-session CSV counts. Hypotheses are never re-scored, contrary to the README's "re-scores".
- Independent re-scoring found no discrepancy, so this has no effect on the numbers.

**M6. Dixtral: the card's torchrun claim is unsupported.**
- `BASELINE_CARDS.md:33` says "one process instead of torchrun ×8 is identical on 64 LibriSpeechMix-1 recordings".
- The cited test is a group-size test (`tools/environment_status.py:162`, `dixtral-pinned-lsmix1-group-size.json`).
- The repository's own `evidence/inputs/audit-official-vs-pipeline-dixtral.json` marks the launcher change "NOT tested" and lists "not_covered: the 8-process torchrun launch".
- An 8-rank sampler would pair different inputs per batch. Dixtral outputs are numerically sensitive: 9 of 512 LSMix-1 hypotheses differ between torch 2.8 and 2.10.

## Minor findings
- **Fresh-sample evidence.** The first run's Dixtral check failed (rc=1; a tool bug asked for `group-00001`). It was re-run 22 minutes later with `group-00032`. Neither evidence JSON contains the `identical` verdict that the frozen tool version (sha `fc6eb6c7…`) writes, so the evidence came from an earlier tool version. The DiCoW fresh sample re-runs only the production path, in A, on LSMix-2 oracle (256 recordings). The fresh samples themselves were genuinely new inference.
- **Post-hoc rule change (justified).** An earlier complete AMI SDM DiariZen A/B pair using reference-aligned speaker labels scored 18.1919, outside 18.6 ± 0.1 (11-27 14:25 / 15:31). PROTOCOL.md switched to direct RTTM labels at 16:39 that day, giving 18.5814. The switch matches the official code (`diarize.sh` does no alignment for AMI; `create_emma_submission_dicow.sh` reads the unaligned cutsets) and removes reference leakage, but it was registered after the result was known.
- **Dixtral details.**
  - LSMix-1 B started before A, so the documented "B only after A passes" gating was not followed; this is harmless.
  - The README load path was checked on only 66 recordings.
  - The release's STNO-mask code differs from the checkpoint-era code (`dixtral-lsmix-*-mask-history-full.json`).
- **Verification-code gaps.**
  - `verify_run` accepts groups with no recorded source tree.
  - The CTC trace check only asserts `calls > 0`.
  - `dicow_official_tree_check.py` defaults `DICOW_OFFICIAL_ENV` to the production environment, and `--reuse` skips any log or return-code check.
  - `runtime.json`'s "weights" field is copied from the lock rather than measured.

## Checks that passed
- **Sources.** Upstream HEADs via `git ls-remote` equal the locks: TS-ASR-Whisper 4f100c0, Dixtral 5f5a57f. The pristine tree matches 4f100c0 on 82/82 blobs, and `git fsck` is clean. The Dixtral tree is unmodified in all scored groups.
- **Official-tree checks really ran.** Each is a separate decode: torch 2.7.0+cu128 in the logs, Python 3.11 bytecode in the pristine tree, separate files (0 shared inodes), and byte-identical outputs as claimed. All 9 were re-compared (`out/official_tree_recheck.jsonl`).
- **Checkpoints.** DiCoW_v3_3 @ c34b64d9 (all 20 files) and Dixtral_QA @ 83d1ee56 (weights and tekken sha256) match Hugging Face.
- **Data.**
  - LibriSpeechMix 1/2/3 lists match upstream @ 869aa26, and the manifests match them on 2620/2620 recordings each (IDs, sources, offsets, speakers, texts).
  - The 2620 LibriSpeech flacs match hashes recorded from an archive whose md5 equals OpenSLR's live value.
  - AMI is the standard 16-session test set; all 32 WAVs match their recorded hashes.
  - The EMMA reference files match the `BUT-FIT/EMMA_leaderboard` Space @ 8a0516cc.
- **Protocol.** Production Hydra configs equal the official config except for paths. tcpWER uses a 5 s collar and `whisper_nsf` normalisation. Targets match SE-DiCoW Table 1 and Dixtral Table 3.
- **Re-scoring.** All 16 DiCoW and 6 Dixtral runs re-scored with MeetEval 0.4.2: 0 per-session mismatches, and totals equal `master_evaluation.csv`. Examples: AMI SDM oracle 12,969/89,875 = 14.430041724617524; Dixtral LSMix-3 8,930/159,348 = 5.6040866531114295. Scoring against the authors' EMMA references independently gives the same 8 DiCoW values.
- **A/B are separate runs.** No shared inodes, distinct interpreters and timestamps, B's batch checkpoints come only from B's folders, and each side read its own DiariZen manifest built from its own separate RTTMs.
- **Feature cache.** `--cache-cut-features` is an in-process memo (`recipes/dicow_cached_eval.py`), so B cannot read A's features and no cross-condition reuse is possible.
- **Patches.** Reading them, they are output-neutral.
- **Other.** The 0.10 tolerance was registered 2026-11-25 and never changed. No sample exclusion and no seed selection.

## Could not check
- Anything needing a GPU, which the rules forbid:
  - official-tree equivalence on the unchecked recordings (about 98.8% of LibriSpeechMix, 15/16 AMI meetings, all of IHM-mix);
  - the Triton kernel beyond its pilots;
  - DiariZen batch 32 vs 4 on long recordings;
  - Dixtral under torchrun ×8.
- AMI IHM-mix audio provenance beyond the repository's own hash manifest: AMI publishes no per-file checksums, and a live fetch of the OpenSLR SLR16 md5 list did not return the Array1-01 line.
- Which code version the authors used for the published numbers.
