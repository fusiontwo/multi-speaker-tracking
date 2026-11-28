# Independent audit: the NOT READY models (Nemotron 3 Diarization, SPATEX, PhaseCoder)

Written by the independent reviewer of the not-ready models (fresh context, read-only, CPU only), 2026-11-28 21:55-22:38 KST. The
reviewer's harness refused report files, so this text was saved verbatim by the coordinating session. Scripts and raw outputs:
`audit/notready/`. Nothing else was written, nothing ran on the GPU, and no repository tool was executed.

## Verdicts

| Model | Verdict | Why |
|---|---|---|
| Nemotron 3 Diarization | **PROVISIONAL** | Every number reproduces, but the label "Strict PASS" is not established (findings N1–N3). |
| SPATEX | **BLOCKED** | The authors' saved test sets are unpublished. The repository correctly does not claim a PASS, but several statements go too far (S1, S2). |
| PhaseCoder | **BLOCKED** | The evaluation assets and the 1.5M checkpoint are unpublished, and the repository claims nothing reproduced. The author request is incomplete (P1). |

**Verdicts on the 11 Nemotron "Strict PASS" conditions:**
- **All 11 are PROVISIONAL.** The numbers are right; the protocol is not shown to be the card's.
- **AliMeeting Near 1.04, 0.64 and 0.32 s also depend on a judgment** about how the input was built (N2).
- **The 9 confirmed failures are correctly reported as failures.**

## Critical and major findings

**N1 (major) – the 11 PASS labels are premature.**
- Every scored run passes `max_batch_dur=3000`; the card's default is 36000.
- Output-neutrality was shown only on one 4-meeting batch: cu13, AMI SDM, 30.4 s.
  - In that test the card's value does not split the batch, and 3000 splits it into [1, 1, 2].
  - The 4/4 bitwise result was confirmed.
- The full test batches were never tested:
  - the card splits them [12, 4] (AMI) and [17, 3] (AliMeeting);
  - 3000 splits them into 15 and 20 sub-batches.
- The cu12 stack has no equivalence test at all.
- On those same 4 meetings, batch composition alone moves DER by 0.26 points (14.711 vs 14.974, re-derived). That is more than the 0.10 tolerance.
- Even so, `master_evaluation.csv` marks the 11 as `status=PASS, protocol_verified=verified`, and `status-levels.csv` marks them STRICT.
- `BASELINE_CARDS.md:66` says "so the change is output-neutral" and, in the same paragraph, that this "is not used as a claim". `research_baseline/README.md:85-86` admits equivalence is "shown only on a 4-meeting subset".

**N2 (major) – AliMeeting Near passes hinge on an input built locally.**
- Rows `nemotron-173c46a5…`, `-b92ce2c8…` and `-980e9de5…` are marked `dataset_verified=verified` and PASS.
- The input is built by the reproducers. Recomputed on 4 meetings: the stored 24-bit FLAC is exactly the equal-weight mean of the near-field headset channels (`audit/notready/ali_near_mix_check.json`). The card does not publish how its headset mix was made.
- The same input at 30.4 s (MISMATCH) is labelled unverified, with root cause "author mixing … unavailable".
- At the 1033 snapshot all three were PROTOCOL_UNVERIFIED. They became PASS only because the scored stacks changed; there is no new evidence about the input.
- By contrast, NOTSOFAR MHM (also a locally averaged headset input) stays PROTOCOL_UNVERIFIED.
- `missing_assets.md:87` does flag these three as judgment-dependent; the cards and tables do not.

**N3 (major) – a false readiness flag.**
- `evidence/status-levels-by-model.csv` reads: `nemotron,…,baseline_ready=True,"AliMeeting far and AMI MHM strict at all four latencies"`.
- This value is hard-coded in `tools/status_levels.py:19` and was committed in eec25f943.
- It contradicts the "NOT READY" card and the README.
- The stated reason is also false: AliMeeting Far 0.64 s is a MISMATCH (cu12 SCA 90 vs 85).

**S1 (major) – SPATEX "rebuilds the authors' scenes" is not true for 4_var_unmatch.**
- The claim appears in `BASELINE_CARDS.md:69` and `AUTHOR_REQUESTS.md:42`.
- It is contradicted by the repository's own `evidence/inputs/spatex-published-unmatched-geometry.json` ("original_geometry_control"):
  - with the recovered seed 44, microphone coordinates are off by up to 0.140 m;
  - 383,177 of 384,000 mixture samples differ.
- The authors' demo is matched only after their microphone coordinates are substituted by hand.
- So the "4_var_unmatch completes tonight" run cannot be on the authors' random-geometry scenes. Only 1 of 500 recovered scenes exists for that subset so far.
- The new SPATEX issue draft (`AUTHOR_REQUESTS.md:96`) gives the wrong reason: "427 of 500" different microphone counts is the old seed rule. With the recovered seed, the counts match 500/500 (`spatex-unmatched-geometry-roster-500.json`). The real difference is the coordinates.

**P1 (major) – the PhaseCoder request omits the 1.5M "small" checkpoint.**
- `master_evaluation.csv` says that checkpoint is required for 3 of the 7 PhaseCoder conditions.
- Neither `AUTHOR_REQUESTS.md` nor its draft asks for it.
- The statement that Table 1 is "blocked solely by items 1-4 and 7" (line 18) is true only for the 6M rows.

**T1 (major, functional) – a bug in a not-yet-run tool.**
- `tools/nemo_card_full_runs.py:155` links only `.wav` files, but the AliMeeting runs use `.flac` symlinks.
- Every AliMeeting control or card run will therefore fail on missing audio.
- It fails closed (no false pass), but it blocks 8 conditions, including 6 claimed PASS.

## Minor findings

**Nemotron**
- **N4.** The NOTSOFAR MHM A/B values are from the superseded torch 2.8.0 runs. They come from two separate environments with byte-identical RTTMs, and there is no note saying so, contrary to the PROTOCOL's own rule.
- **N5.** AliMeeting Far uses channel 0 of the 8-channel array. The card does not say which channel; this is an unflagged judgment.
- **N6.** "Two installations within one stack are bitwise identical" is shown only for torch 2.8.0. Each pinned stack has a single installation.
- **N7.** The switch to the pinned stacks was registered after one passing result was known. This is disclosed, and it was applied uniformly: AliMeeting Far 0.64 s went from PASS to MISMATCH and is reported as such.

**Not-yet-run tools** (current versions are listed at the end)
- **T2.** In `nemo_full_batch_features.py:235`, `passed` does not include `card_equals_3000`. Recordings seen are not checked against the manifest count (lines 131-133).
- **T3.** The allocator has no `record_stream` support. Inference appears to run on a single stream, so the risk is low.
- **T4.** The smoke test's oversubscription check only sums ones.
- **T5.** Inherent limit: a card run under unified memory equals a run on a larger GPU only by inference, not by test.
- **No silent-success paths found.** Allocator activation is proven by the shim's own counters; a hook failure exits with code 97; missing stats or a resource-guard stop means the step fails; outputs go to a fresh folder, so the prediction cache cannot be reused.

**SPATEX**
- **S2.** Overstatements:
  - `README.md:91` says the results agree "within 0.003 on the means", which hides the dITD gap (6.26 vs 6.00).
  - "Reproduce the per-scene results" is too strong: the largest per-scene SI-SNRi gap is 1.47 dB, and 20 of 500 scenes differ by more than 0.1 dB.
  - The 4ch-fixed figure comes from an eval-batch-2 run, not the default batch-8 path.
  - The GPU environment (torch 2.8.0) is not the release's pinned versions (torch 2.4.1, numpy 1.23.5, scipy 1.10.1).
- **S3.** In `master_evaluation.csv`, the SPATEX A/B columns come from the superseded reconstruction (427/500 microphone-count mismatches). Status is BLOCKED_ASSET, so this is not a false PASS.
- **S4.** Tool weaknesses (none caused an error here):
  - `spatex_golden_compare.py:35,41` aligns rows by position and never checks IDs;
  - `spatex_ditd_flip_check.py:66` likewise;
  - `spatex_ditd_flip_check.py:33` raised the near-tie threshold from 1% to 2% after seeing the data;
  - `spatex_lsb_rounding.py` measures distances in float64 while the writer works in float32.
- **S5.** Wording: one of the 14 dITD scenes (000263) is explained by a near-tie in the target signal, not the model output.

**PhaseCoder**
- **P2.** The official checkout has uncommitted edits to the loader and the model. One edit replaces `jnp.repeat` with `jnp.tile` for the microphone embedding, which changes outputs (33 frames, several mics).
  - The scored diagnostics restore the released code via `recipes/phasecoder_release_layout.py`.
  - Any recipe that imports the working tree directly runs a modified model.
  - The README's own loader cannot read `checkpoints/v1` (missing `_METADATA`); the request does not mention this.

## Checks that passed (the reviewer's own code)

**Nemotron re-scoring**
- DER, SCA and MAE re-implemented in exact integer time following the official path: UEM = manifest [0, duration], hypotheses clipped to the audio end, collar 0, overlap scored, optimal speaker mapping.
- This reproduces every `score.json` and `master_evaluation.csv` value to within 6e-14, for all 38 official runs (`audit/notready/rescore_official.json`).
- All 11 PASS conditions are inside tolerance in both stacks; the largest gap is cu13 AMI MHM 0.64 s, +0.070 DER.
- RTTMs re-derived from `predictions.pt` with an own binarizer: 400 of 400 identical across the 22 PASS runs.
- Recording counts match the official lists: AMI 16, AliMeeting 20, NOTSOFAR 160 (70 + 90). Manifest durations equal the audio frame counts.

**Nemotron runs and settings**
- Every log shows fresh inference, not a cache load.
- Same-stack repeats are bitwise identical (16/16, equal RTTM hashes). cu13 vs cu12 differ on 0/16 bitwise, so the two stacks are not the same file read twice.
- The streaming settings match the card table. `chunk_left_context=0` equals the checkpoint's own default.

**Nemotron environments and checkpoint**
- 157 of 158 packages in each environment equal the `uv.lock` pins for their extra (torch 2.12.0+cu132 with triton 3.7.0; torch 2.11.0+cu129 with triton 3.6.0). The exception is nemo-toolkit itself, which has no pinned version in the lock (local editable source); the installed package equals the clean 9b3fd80 source tree in both environments (787/787 files).
- 9b3fd80 is an ancestor of NeMo main; the 15 later commits do not touch this code path.
- The checkpoint sha256 `867c53f5…` equals the Hugging Face LFS hash at 52a43267, which is also the current main.
- The reference RTTMs are a clean checkout of the forced-alignment repository at its remote HEAD.

**Nemotron memory claim**
- Re-derivation matches the evidence: sub-batches [12, 4] and [17, 3]; the STFT needs 15.76, 15.72 and 15.71 GiB; NOTSOFAR needs 6.78 GiB.

**SPATEX**
- The ID-aligned comparison: identical IDs in the same order, and microphone count, sample_key and scene_id equal on 500/500 scenes. A shift-by-one control gives a 3.4 dB median gap, against 0.014 dB for the real alignment.
- SI-SNRi and SNRi recomputed from the stored waveforms equal the run's own CSV exactly.
- Demo audio, checked from the authors' per-microphone WAVs in git: every differing sample is exactly 1 LSB and lies within 0.0090 LSB of the rounding boundary.
- dITD: a re-implemented scorer matches 500/500. At a 1% threshold all 14 differing scenes are explained (13 by a single flip). Near-ties appear in 13/14 differing scenes against 50/486 agreeing ones.
- No sign of seed tuning against scores: the seed rule reproduces the demo metadata exactly.

**PhaseCoder**
- The repository at 7db2e47 (equal to the remote HEAD) contains only the README, the JAX code, one colab and the 6M checkpoint.

## What could not be checked

- Anything that needs the GPU, so it could not be tested whether cuFFT and cuBLAS give the same features for different sub-batch sizes. That is exactly the unresolved question in N1.
- AMI audio identity is checked by size only against the official Edinburgh mirror: 16/16 headset files and 8/16 SDM files match; the other 8 SDM requests got HTTP 503 (throttled). Nothing mismatched.
- Not checked: the AliMeeting Far archive bytes, the NOTSOFAR inputs, the PhaseCoder JAX loader equivalence, 4_var_unmatch, or the running `table-cpu/3_var_match` job.
- Disclosure: early `git status` calls may have created transient lock files. Index mtimes are unchanged and no new bytecode files were found in the environments; later calls used `GIT_OPTIONAL_LOCKS=0`.

## Tool versions read (sha256 prefix)

Re-hashed at 22:17, 22:28 and 22:34, unchanged:

| Tool | sha256 prefix |
|---|---|
| `nemo_managed.py` | a0aaadee |
| `nemo_managed_alloc.c` | feb95f41 |
| `nemo_full_batch_features.py` | 782000d0 |
| `nemo_card_full_runs.py` | 3e9c34b5 |
| `nemo_compare_runs.py` | c55aba4e |
| `nemo_card_stft_memory.py` | 602ec0d6 |
| `spatex_ditd_flip_check.py` | 5b695cf8 |

The 21:55 versions (d82269c7, 2cdacdd2, 27caa239, a2eb8c70) were superseded before review.
