# Independent audit: Community-1, DiariZen s80-md / s80-md-v2, LS-EEND (AMI)

Written by the independent diarization reviewer (fresh context, read-only, CPU only), 2026-11-28 21:55-22:20 KST. The reviewer's
harness refused report files, so this text was saved verbatim by the coordinating session. Scripts:
`audit/diarization/scripts/`; outputs: `audit/diarization/results/`; forked sub-audits: `audit/diarization/fork-reuse|fork-history|fork-equiv/`.
Nothing that existed was modified, no GPU was used, no commits were made.

## Verdicts

| model | verdict | reason |
|---|---|---|
| pyannote Community-1 | PROVISIONAL | Scores, data, checkpoint and A/B separation check out. RAMC passes only under a reference adopted after both scores were known. AliMeeting and AVA-AVD inputs were redefined after failing results. Inference was not re-run. |
| DiariZen s80-md | PROVISIONAL | NOTSOFAR-1 and RAMC pass only on references the authors did not release or that were changed after the scores were known; the card does not flag either. Equivalence evidence is narrow. |
| DiariZen s80-md-v2 | PROVISIONAL | Same as s80-md. In addition, AISHELL-4 lands inside the tolerance in only 3 of 8 runs of the README conversion. |
| LS-EEND (AMI) | INVALID | All three Strict PASS rows use a scorer the authors call intermediate. Under the scorer their README documents, all three fail. |

No model is VERIFIED, because inference could not be re-run.

## Critical finding

**C1. LS-EEND: all three Strict PASS rows rest on a non-documented scorer** (lseend-ebca33e78dc8f386, lseend-49fd1eb4f46c6c8c, lseend-2f8fb340db162cd2)
- **Claim:** Strict PASS for AMI eval 20.736, dev 21.051 and test oracle SAD 16.654.
- **Found:** these values are the Lightning test-step `preliminary_DER` on 100 ms frames.
  - The release documents a different evaluation: `src/lseend/LS-EEND/README.md:25-35` ("4. Evaluation … python metrics.py …"). Line 35 says "for AMI, DIHARD2 and DIHARD3 data, no collar tolerance and no median filtering are used". This contradicts the master note "nothing documents the scorer of AMI Table VII".
  - The first author says the same in FS-EEND issue #5 (2023-10-25/26): `preliminary_DER` is only for watching convergence, and "the finally reported DER is computed from the saved preds via metrics.py". Issue #14 (2024-12-03) agrees. Copies are in `fork-history/issue5-comments.json` and `issue14-comments.json`.
- **Re-score** (`scripts/rescore_lseend.py`): from the stored logits and the pyannote AMI `only_words` references, an own implementation reproduces every repository number exactly, and A = B.

| condition | 100 ms frames (scored) | metrics.py, 10 ms | exact continuous DER | paper |
|---|---|---|---|---|
| AMI eval | 20.7358 | 21.2126 (+0.45) | 21.2127 | 20.76 |
| AMI dev | 21.0503 | 21.5680 (+0.60) | 21.5680 | 20.97 |
| AMI test oracle SAD | 16.6536 | 17.5974 (+0.94) | – | 16.66 |

- **Only the 100 ms count passes.** It was adopted after the results were known: metrics.py was the scored metric from commit 8d0289d13 to e02fc1c83, and the switch came in eec25f943 (11-28 19:49), justified by agreement with the paper figures (`tools/results.py:445-451, 527-528`). No PROTOCOL.md section registers the switch for the raw entries.
- **Oracle SAD also edits official code:** `src/lseend/LS-EEND/sad_post_process.py:61` (`label = label[::subsampling]`). The card calls this a "load-compatibility patch", but it changes the scoring resolution. `tools/environment_status.py:154` accepts it with a hard-coded `static(True, …)`.

## Major findings

**M1. DiariZen NOTSOFAR-1: the reference was reconstructed, not released** (diarizen-78a4ce8d8481d42e, diarizen-f882feabec301b59)
- DiariZen releases no test reference for NOTSOFAR-1; the repository's own evidence says so (`evidence/inputs/diarizen-nsf-reference.json`).
- The run's own `outputs/diarizen-nsf/dscore.txt` (written 11-26 02:19:59) gives 20.480. The CHiME-normalized reference `data/diarizen-nsf-reference/rttm` was created at 02:25:22, and the counted file `dscore-nsf-chime.txt` gives 17.888.
- Scorer (`scripts/nsf_original_ref.py`) against the original NOTSOFAR reference: s80 20.480 / 20.480, v2 19.314 / 19.316 (paper 17.9 / 16.7, about +2.6). Against the reconstruction: 17.888 / 16.729 / 16.731.
- The reconstruction removes 6 % of reference speech (73,491.6 s against 78,161.3 s).
- Not registered in PROTOCOL.md and not flagged judgment-dependent on the card.

**M2. RAMC: reference changed after both candidates' scores were known** (Community-1, DiariZen s80, DiariZen v2)
- The repository admits the timing at PROTOCOL.md:79.
- Publisher reference: Community 20.634, s80 11.516, v2 11.474, all failing. Two-participant reference: 20.849, 11.039, 10.996, all passing.
- The DiariZen card does not flag it, although `research_baseline/README.md` says judgment-dependent passes are named on the cards.

**M3. DiariZen v2 AISHELL-4 passes by a lucky dither draw** (diarizen-813b06cb41dc1837)
- The README command (`sox in.wav -c 1 out.wav`) uses clock-seeded dither. The first pair gave 10.011 (inside) and 9.906 (outside).
- Dither repetition (`evidence/inputs/diarizen-aishell4-dither-repetition.json`): v2 inside in 3/8 draws, s80 in 5/8. No input puts both checkpoints inside, because the two published values need opposite speaker counts on L_R004S02C01.
- The scored `sox -R` pair cannot re-draw by construction. The A and B mono inputs are one hard-linked inode, regenerated at 11-28 18:08.
- The card flags it, but the count still includes it ("6 + 7").

**M4. DiariZen release-environment equivalence is overstated** (equivalence fork)
- The release environment (torch 2.1.1) ran only s80, on one AISHELL-4 meeting from a non-passing condition plus the README example. It never ran v2.
- The scored GPU RTTM `outputs/diarizen-aishell4-sox/L_R004S02C01.rttm` (4207a4f9) differs from the release-environment RTTM (9679f463) by one turn. So the card's "our GPU reproduces those CPU RTTMs" is false for the scored run.

**M5. The "verified" columns are circular** (history fork)
- `publish_protocol_audit.py:238-239` and `:611` set `protocol_verified`, `dataset_verified` and `independent_inference_verified` to "verified" exactly when status is PASS. Judgment-dependent passes therefore show as "protocol verified".

**M6. The single command cannot reproduce from nothing** (reuse fork, from reading the code, not executed)
- Every DiariZen command passes `--resume` (`tools/reproduce.py:68,70`). On a checkout without `command.json`, `recipes/ami.py:56-58` would fail with FileNotFoundError.
- `tools/results.py` needs logs that `reproduce.py` never writes.
- The LS-EEND oracle-SAD outputs (`recipes/lseend_oracle_sad.py`) are not in any `reproduce.py` command. Its scorer evidence was produced by scratchpad scripts that are not in the repository.

## Minor findings
- **Acceptance test bound widened after failures.** At 18:24, Community RAMC (+0.00106) and AliMeeting (+0.00112) failed a bound of about 0.001. Four minutes later the bound became 2·segments·1 ms/total, which is up to 0.136 for AVA-AVD, wider than the 0.10 PASS tolerance (`tools/acceptance_test.py:184-187`).
- **Fresh-sample coverage is one AMI recording per model, installation A only.** The fresh outputs are genuine new files and byte-identical to the stored ones. None of the corpus-specific input paths was exercised (AliMeeting channel 1, AVA excerpts, `sox -R`, RAMC/MSDWild/NOTSOFAR manifests, oracle SAD).
- **Reuse never re-scores Community-1 or DiariZen.** Both runners return early (`community_benchmark.py:148-162`; `ami.py:189-191, 235-236`), although the README says reuse "re-scores".
- **The s80 AMI SDM A folder has no `command.json`.** Its environment is shown only by `logs/diarizen-gpu-batch4-sdm.log` (env/diarizen-gpu, batch 4). Reuse still wrote `.run.lock` and a verification JSON into it, although PROTOCOL.md:199-201 says it writes nothing there.
- **B runs mix devices.** CPU/GPU counts: s80 MSDWild 318/172, v2 NOTSOFAR 100/60, v2 AliMeeting 10/10, v2 VoxConverse 39/193. Community VoxConverse B is stitched from three interrupted CPU attempts. Every A≠B RTTM difference is on a CPU-run recording.
- **B environments share files with A.** 84–89 % of each B site-packages file is the same inode as A's, hard-linked from the uv cache (`results/env_inode_share.json`), so any in-place edit would hit both. Mitigation: every installed file was checked against its RECORD sha256 in all six environments: 0 mismatches (`results/verify_records.json`).
- **Thin evidence for two equivalence claims.** Community-1 "CLI equals our call" rests on one 28 s MSDWild file, and the unmodified LS-EEND run happened in environment A only; both sets of outputs exist only in a volatile session scratchpad. The Community risk is low, because `community_benchmark.py:247-252` asserts at runtime that the benchmark module equals the official blob.
- **Inputs redefined after failing scores.** Community AISHELL-4 (downmix 11.211 → channel 0 11.691), AliMeeting (channel 0 21.147 → channel 1 20.321) and AVA-AVD (45.263 → 44.611) were each redefined after a failing score. Each change is backed by score-independent author posterior files and disclosed.
- **Self-declared registration times do not hold up.** The dither repetition says "15:10, before any draw", but draw files date from 15:00–15:03. The AliMeeting channel rule came after the decisive pilot meeting's result.
- **The LS-EEND pass also hinges on the resampler.** With SoX instead of the registered ffmpeg-soxr, eval would be 20.659, outside by 0.0007. The resampler was chosen before any result.
- **The freeze omits code that runs.** Not hashed: `recipes/lseend_ami.py`, `community_recovery.py`, `diarizen_vox_score.py`, `tools/diarization_score_files.py`, `master_evaluation.py`, `lseend_oracle_sad.py`.

## Checks that passed
- **Source commits.** Each matches `locks/sources.json` and the upstream ref (`git ls-remote` through the proxy): pyannote-audio a1ed3bb is tag 4.0.0; DiariZen 844f5555, FS-EEND adcdde13 and pyami 67c2d53 are each origin main HEAD.
- **Checkpoints.** Local sha256 equals the locks. The HF API at the locked revisions, which are the current heads, gives the same LFS sha256 for s80, v2, the embedding and PLDA. For gated Community-1, the LFS pointer blobs were rebuilt from local sha256 and size; all 4 weight files match the HF tree blob ids, and config/README blobs match too. LS-EEND `ami.ckpt` (5b1df8f0) equals `locks/direct.json` and both runs loaded it.
- **Independent re-score, own exact DER implementation.**
  - Community-1 (written RTTMs, official refs/UEM), re-score (master): AMI SDM 19.9095 (19.9086), IHM 17.0493 (17.0485), AISHELL-4 11.6916, AliMeeting 20.3219, VoxConverse 11.1417, RAMC 20.8494, AVA-AVD 44.6114. Every PASS row is within 0.0012 of master, for A and B.
  - DiariZen (dscore-equivalent): all 13 PASS rows within 0.00023 of the stored dscore, for A and B.
- **Recording sets and denominators.** Every A and B folder holds exactly the official list, with no ref-only or hyp-only files.

| corpus | recordings | list checked against | reference speech (s) |
|---|---|---|---|
| AMI test | 16 | pyami test list | 30,713.924 |
| AMI dev (LS-EEND) | 18 | pyami dev list | 31,558.655 |
| AliMeeting | 20 | DiariZen wav.scp | 44,840.780 |
| AISHELL-4 | 20 | DiariZen wav.scp | 43,565.359 |
| VoxConverse | 232 | upstream 24bf60be, 232/232 blobs | 144,789.890 |
| MSDWild few.val | 490 | official few.val.rttm (same lines) | 35,934.081 |
| RAMC | 43 | official test.tsv | 61,398.222 (two-participant) |
| AVA-AVD | 54 | – | 8,556.002 |
| NOTSOFAR-1 | 160 | – | 73,491.556 (reconstructed) |

- **Inputs and references.**
  - Streamed the official Edinburgh `IS1009a.Array1-01.wav` and `IS1009a.Mix-Headset.wav` (HTTP 200); both hash equal to the local inputs.
  - DiariZen's AMI reference equals pyami `only_words` (7,493 lines).
  - AISHELL-4 refs equal HF AISHELL/AISHELL-4 (20/20).
  - DiariZen AliMeeting input is exactly channel 0 of the 8-channel originals (20/20).
  - DiariZen VoxConverse FLAC PCM equals the publisher WAV PCM (232/232).
- **A/B are separate runs.** No B system output shares an inode with A (the only shared files are the v2 `sox -R` mono inputs). Timestamps are distinct, and each `command.json` names its own environment.
- **No oracle information** in the non-oracle conditions. Tolerance 0.10 never changed; both installations are required; comparisons are unrounded.

## Not checked
- Inference was not re-run. The GPU was prohibited, and CPU inference was not attempted for lack of time.
- Authenticity of the LS-EEND Google Drive checkpoint (no published checksum).
- Whether the 160 NOTSOFAR-1 sessions (`popcornell/NSF-QA` "eval_small") are the split DiariZen used.
- Community-1's matching against the authors' published posteriors.
- Audio hashes for RAMC, AVA-AVD and MSDWild against their archives.

## Commands
- Re-scores, each run as `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 <env python> -I <script> <out.json>`:
  - `scripts/rescore_diarizen.py`, `scripts/rescore_community.py` and `scripts/nsf_original_ref.py` with `env/community`;
  - `scripts/rescore_lseend.py` with `env/lseend`.
- Separation and environment checks, the same way: `scripts/ab_separation.py`, `scripts/env_inode_share.py`, `scripts/verify_records.py`.
- Network, read-only, through the proxy: `git ls-remote <repo>`; HF `/api/models/<id>/tree/<rev>?recursive=true`; GitHub trees API for voxconverse; raw MSDWild `few.val.rttm`; `curl <Edinburgh wav> | sha256sum`.

## Coordinator's verification of C1 (2026-11-28 22:20)
- `src/lseend/LS-EEND/README.md:25-35` read directly: step "4. Evaluation" runs `gen_h5_output.py` then `metrics.py`, and states the AMI settings (no collar, no median filtering).
- `audit/diarization/fork-history/issue5-comments.json`, first author, 2023-10-26T07:30:54Z: "这一步相当于给出oracle number of speakers的中间结果，可以供自己参考。最终报告的DER根据保存下的preds经由metrics.py计算而来。" ("this step gives an intermediate result ... for your own reference; the finally reported DER is computed from the saved preds via metrics.py").
- `tools/results.py:445-451` itself states that the entry "rests on the four AMI figures matching the 100 ms count" and that metrics.py gives the earlier, failing value; `git log -S preliminary_DER -- own/baseline/tools/results.py` shows the switch first in eec25f943 (11-28 19:49).
- Correction to an inference the coordinator first drew: the AMI run uses `train/oln_tfm_enc_dec_spk_pit_on_the_fly.py` (`train_dia_fintun_real.py:32`), whose test step scores all `max_spks` outputs (line 238). So its logged DER does not select outputs by the reference speaker count, unlike `train/oln_tfm_enc_dec.py:226`. C1 does not depend on this.
