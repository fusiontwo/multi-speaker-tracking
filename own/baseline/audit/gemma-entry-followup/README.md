# Gemma E4B licence-day entry

The executable copies live in `.artifacts/outputs/phasecoder-llm-20261202/scripts/`. The canonical source is `recipes/phasecoder_llm_20261202/`. This audit exercised local random Gemma3n inference and fabricated scoring rows on CPU. Official E4B access, tokenizer compatibility, hardware fit, run time and task scores remain unmeasured.

## Future use

After account access and the existing training registration, invoke the shell entry with Bash. `check` checks account access. `download FULL_40_CHARACTER_REVISION` prints the snapshot directory when the pinned download is complete. Pass that directory as the second argument to `smoke`, `train`, `eval` or `controls`. Set `GEMMA_RUN_ID` before training to select a named run. Its default is `main`. Repeat `train` with the same ID for the next segment. Both evaluation modes require the completed checkpoint from that run.

All paths below are relative to `.artifacts/outputs/phasecoder-llm-20261202/`.

- The downloader records the full revision, per-file SHA-256, size and modification time in `model/gemma-3n-E4B-it@REVISION/licensed-snapshot.json`. It checks Hub LFS hashes on download. Local admission checks the receipt, location, sizes and timestamps. This assumes a trusted local snapshot.
- The run root is `gemma-runs/REVISION/RUN_ID/`. Training binds `train/resume.pt` to `train/run.json`, including plan, code, prompt, training specs, embeddings and speech-file digests. Receipt or plan mismatches, orphan training logs and missing committed log bytes stop the entry.
- Download admission requires 53 decimal GB plus the selected file sizes and the largest selected file. Training, smoke, evaluation and publication each require 54 GB free on the destination volume. The common allowance includes 31 GB for the next capture, the existing 20 GB reserve, 1 GB for a checkpoint and 1 GB temporary space. Training and evaluation add 1 GB for stage output. Download budgets one simultaneous transfer. These are free-space checks at stage entry. Concurrent writers can still consume space afterwards.
- Actual model execution takes the two existing exclusive leases. Training requests a 50-minute segment inside a 3,500-second hold. Smoke and each evaluation chunk have a 1,800-second execution limit. Licensed execution uses CPU per-layer embeddings and the exclusive card's allocator capacity. The older 11 GiB shared allocator ceiling was below the recorded 11.44 GiB training estimate.
- Within `eval/` and `controls/`, `run.json` pins the run, inputs, code, checkpoint and generation settings. Each atomic chunk binds its rows to that manifest, condition, split and numeric offset. Interrupted inference retries the unfinished chunk. A conflicting committed chunk or changed manifest stops the run. Completed chunks are reused.
- `results/CONDITION/eval/CONDITION-SPLIT.jsonl` is in original scene/QA order. The same directory holds the original scorers' `score-A`, `score-B` and `score-AB` JSONs for that split. Both scorers read condition-specific truth in a private directory after all expected chunks pass validation. A single directory rename publishes the suite. `results/publication.json` records the file hashes. A successful rerun verifies the published files.

## Conditioning and denominators

The standard evaluation compares the audio-only untuned model with ordinary conditioned SFT. The opt-in `controls` entry runs conditioned SFT plus the five interventions below with the same adapter and greedy Gemma generator. Per-row fields record the original scene and QA index, audio and spatial donor IDs, and hashes of the prompt IDs, mono samples and projected spatial embeddings.

| Input to Gemma | Synthetic test | RSL | Reference used by both scorers |
|---|---:|---:|---|
| Baseline, SFT, projected-token zero, spatial shuffle, different mono audio | 512 per task, T1–T4 | 512 per task, T1–T4 | Original scene and query |
| Existing +90° embeddings | 128 each on T1–T3 | 128 each on T1–T2 | Existing rotated scene and recomputed answers |
| Changed target query | 493 eligible T4 | 500 eligible T4 | Same scene with changed query, target index and transcript |

Zero keeps both delimiter tokens and sets the projected features to zero. Shuffle replaces only the spatial embeddings. Different-audio replaces only the mono waveform and measures degradation against the original reference. Both donors are cyclic same-task derangements. One adjacent RSL donor pair shared the same audio recipe, so the audio intervention chooses the first cyclic offset within each task that gives every row a different recipe. Generation also checks the donor waveform differs.

Rotation uses the existing encoder artifacts on their registered subset. The separate opt-in `rotation` mode adds matched synthetic T4 and hash-verified RSL T3/T4 pairs. Its coverage and input checks are recorded in the [rotation follow-up](rotation/README.md). The query intervention deterministically selects a different audible target at an unambiguous snapped position, or an empty location at least 90° from all audible speakers. It excludes original T4 queries without an eligible changed target. Compare controls with ordinary SFT on matching scene/QA IDs. The counts above describe eligible inputs.

## CPU validation

Run `bash audit/gemma-entry-followup/run.sh` from the baseline directory. The runner uses CPUs 8–9, hides CUDA, isolates the model cache and disables Hub access. It uses a random six-layer Gemma3n with reduced vocabulary, the real audio feature extractor, 188 audio and 188 spatial slots, LoRA, projector and cached generation. It checks the actual conditioning hashes for 24 generations capped at two new tokens each. The normal Granite loader is replaced with a test failure.

The publication fixture stages 12 fabricated IDs with offsets arriving in the order 10, 4, 0, 8, 2, 6. It exercises missing, duplicate, swapped, truncated, foreign and extra chunks, retry conflicts, an incomplete second split and an injected failure between scorers. The successful path invokes both existing scorers and verifies an idempotent rerun. Disk tests exercise exact-fit and one-byte-short admission with simulated capacities. The rotation checks inspect the existing array headers, index bounds and matching QA IDs. Machine-readable results are in [validation.json](validation.json).
