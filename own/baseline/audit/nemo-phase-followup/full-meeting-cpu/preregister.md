# TS3003c whole-meeting official/lean comparison

Registered 2026-12-03 KST before the CPU preflight or either full inference. Select TS3003c prospectively because its historical cu13/cu12 difference contributed +66.554 error speaker-seconds at 0.32 s. It is position 3 of 12 (zero-based row 2) in the original duration-sorted AMI SDM first card feature sub-batch [0,12). The historical outer batch has 16 rows. This experiment estimates the frontend effect on one whole meeting at batch size one.

Use the original cu13 0.32 s manifest and its unedited TS3003c row, Array1-01 mono 16 kHz WAV, offset 0, duration 2570.0 s, 41,120,000 samples and original reference RTTM. Select the target cut in the official Lhotse dataset before collation. Match the input against the original file. Use its own full length. Do not concatenate predictions from crops, reset state, pad to a different meeting, read cached predictions, or rerun the 30.4 s frontend experiments.

| Fixed input | SHA-256 |
|---|---|
| Original 16-row manifest | e0ddd2733e8f630de73f37846b3d5c02399231acf8a37ca4f441d4df0c5ae484 |
| TS3003c WAV | b2957066c100051d7835ac50231ec55ad5f35fafb2e2a9340670a0acaefb4173 |
| Reference RTTM | bebc0ab9335677bb4af468bf41274c041747eac1f6a38816a6fefe9e5cb2cf85 |
| Checkpoint | 867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d |
| Lean implementation | 9483387f36d7bc1b901faa83d47cd003483841dec1c68e51082c9d36732c4fa0 |

Run official then lean in fresh processes on the same cu13 installation with CPU tensors, seed 42, eval mode, native output rate, no encoder compilation, synchronous streaming, chunk 3, left context 0, right context 1, FIFO 264, speaker cache 264, update period 222. The 80 ms native encoder tick gives a 240 ms advance and 320 ms lookahead-inclusive latency. Use the historical feature budget of 3000 s, which admits this singleton unchanged. Retain the default bypass postprocessing, zero collar and overlap-included scoring.

Preflight a short prefix at these settings solely to determine CPU dtype support and check instrumentation. Try the native BF16 weights and CPU BF16 autocast first. A verified downstream dtype error selects unmodified FP32 weights and FP32 operators for **both** full runs. Require multiple consecutive streaming steps and the official RTTM converter in a supported preflight. Full runs feed a single intact waveform to model.forward. Check separate frontend execution counters, feature length, full input and output hashes, uninterrupted iteration and the final cumulative frame endpoint.

For every consecutive streaming step, digest the actual feature chunk and offsets, FastConformer output and lengths, the updated state (including speaker cache, FIFO, predictions and any auxiliary tensors), and newly emitted posterior frames. Keep raw final posteriors for numerical comparison. Report the first unequal step for each stage if any, byte equality and max absolute difference of final posteriors, final RTTM hashes, and observed reference/predicted counts, DER components and SCA via the official scorer. Equality is an empirical outcome. Hardware, dtype, singleton composition and one-meeting scope limit generalization to the original CUDA cohort.

Use a single bounded systemd service with two affined logical CPUs, 200% quota, nice 15, memory maximum 6 GiB, zero swap, GPU hidden, offline execution. Run one heavy worker at a time. Bound each full arm at six hours and the service at 13 hours. Save durable progress and failures under this directory. A partial stream or failed attempt is not a whole-meeting score.
