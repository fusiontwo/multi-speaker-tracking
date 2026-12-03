# §2.3 — P15 full-width CPU crash and replay

The room generator also requires a reproducible renderer when a missing shard must be rebuilt. On the first four actual training-room seeds, changing pyroomacoustics 0.10.1 from one to two threads changed 932 stored float16 RIR entries, with maximum absolute change 0.0000076294. All other shard arrays matched. The independent generator now pins the effective renderer to one thread and compares any rebuilt shard against its recorded digest before publishing it. Repeating with either inherited setting produced identical shard bytes; a deliberately wrong historical digest was rejected with the prior file intact. All 43 resident historical shards currently match their recorded digests. [Prior renderer comparison](renderer-before.json) · [After correction](renderer-results.json) · [Historical data check](retained-shards.json)

On both existing installations, the interrupted 1,533,253-parameter SMALL model reproduced its continuous reference exactly through five clean and three noisy updates. All 45 model arrays and all 98 AdamW state arrays matched by name, shape, dtype and bytes at each of seven scheduled checkpoints. The two installations also agreed with each other. [Installation A](result-A.json) · [Installation B](result-B.json) · [Cross-install comparison](cross-install.json)

| Comparison per installation | Observed |
|---|---|
| Gradient accumulation | 2 microbatches × 2 examples per optimizer update |
| Consumed inputs and training loss | 16 reference microbatches, 25 visits with replay. All 25 losses, 25 whole-batch digests and 50 individual example digests matched their reference positions. |
| Validation and trainer state | All scheduled clean/noisy validation values matched, including individual head losses. Both trajectories selected `s1-000005`, had the same sampler and finished at `s2-000003`, data step 8. |
| Final parameter tree SHA-256 | `25f1f8740aa5fbc66089ba3c54af3d661aa2c328247b095a6a8cbf3b08031351` |
| Final optimizer tree SHA-256 | `cbcfb2d5f1c68ce4d742b90864f05ce97cf1c0ac8b4393d430232d8e9003bc89` |

The key interruption occurred after the checkpoint at step 2. The trainer completed one uncommitted update, then computed and received the first gradient of the following update. On entry to its second microbatch, the audit delivered SIGKILL. The committed cursor was still 2. The new process replayed those three microbatches and matched the uninterrupted path through completion. The audit also delivered SIGKILL before each checkpoint payload rename, on both sides of manifest replacement, at the stage handoff, after the final numbered checkpoint and after completion publication. There were eight injected kills on the main replay path and one more in the separate cutoff test per install. [Fault schedule and criteria](plan.md)

Each installation also recovered a cutoff committed before the plan update, refused to resume a legacy checkpoint with its committed optimizer missing, and reproduced the legacy sampler's next two full-width batches after that optimizer was restored. The original ring-recovery test checked the gap, partial shard and truncated log tail. Each result file records worker exits, committed cursors, the reference losses and sample digests, and the sequence of replay visits. The harness checked each actual visit before storing its reference position.

## Architecture and data

The workers used the P15 `train --init` and `train` entry points, the production `build(SMALL)` and `make_fns`, the SHA-checked official model, and the production optimizer, sampler, checkpoint and stage-transition code. The local CPU factory replaces the production factory's GPU requirement and observes tensors at the real gradient call. The model has two transformer blocks, two heads, and 256-wide embeddings and feed-forward layers. Both clean and noisy training probes rendered `[2, 4000, 7]` audio, produced `[2, 33, 129, 14]` magnitude/phase features with the native 256-sample STFT and 128-sample hop, and used `[2, 7, 256]` microphone embeddings. The renderer kept its production 28,672-sample RIR cap and 32,768-point FFT. [Harness](replay.py)

The previous fixture supplied 12 three-tap synthetic room shards, eight speech fixtures and two distractor folds. Speech and distractor arrays were lengthened to 8,192 seeded samples to serve full 4,000-sample windows. Validation used four examples at four microphones. The reference ran continuously within each stage and used the trainer's normal process return at the stage handoff. The audit retained a temporary hard link to each scheduled optimizer payload so it could compare every array after production checkpoint cleanup. These measurements cover deterministic restart on this reduced workload.

## Resources and reproduction

| Installation | Wall time | Cgroup memory peak | Disk free before launch |
|---|---:|---:|---:|
| A, `phasecoder-gpu` using CPU JAX | 77.47 s | 837.54 MiB | 105.67 GB |
| B, `phasecoder-resume-b` using `phasecoder-independent` libraries | 73.54 s | 679.49 MiB | 105.63 GB |

The services ran sequentially on logical CPUs 0 and 1, nice 15, CPU quota 200%, memory maximum 6 GiB and swap maximum zero. Both had zero OOM events. Each disk preflight required 26.45 GB including the 20 GB reserve and an hour of concurrent recording. Temporary fixtures, caches and checkpoint payloads were removed after comparison. [A preflight](disk-A.json) · [B preflight](disk-B.json)

From the baseline root, run both installations and check their saved evidence with the following commands.

```sh
bash audit/phasecoder-fullwidth-resume/run.sh
python3 -IB audit/phasecoder-fullwidth-resume/compare.py
```

Passing `A` or `B` to the launcher repeats one installation. The comparison command can also run directly against the saved results.
