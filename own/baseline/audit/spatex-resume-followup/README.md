# SPATEX fixed-4 mid-epoch recovery on CPU

All three fixes passed the real CPU kill/resume tests with `mid_epoch.py` SHA-256 `89d01f3d8302de7f1b583344d161e294aee0589468f30fdd343966bb7b7585b7`.

| Check | Final observation |
|---|---|
| Forked worker and directory lock | While trainer 3198156 held the lock, worker 3198162 had zero experiment-directory descriptors. After SIGKILL the reparented worker was alive, an immediate exclusive lock probe succeeded, and the first restart exited 0 with an exact checkpoint. |
| TensorBoard replay | All 10 Train/Val children had one scalar for each of epochs 0, 1 and 2. Each of the 10 epoch-1 files was replaced at the same path on replay. All 30 tags, steps and values matched the uninterrupted run. |
| Renderer protocol | The same-directory two-thread restart was refused before forward execution. The one-thread retry reproduced the uninterrupted checkpoint and CSV exactly. |

The recovery and renderer probes used fresh checkpoints created by this revision and ran sequentially on logical CPUs 0 and 1. [Recovery evidence](result.json) · [Renderer evidence](renderer.json)

With the execution settings held fixed, mid-epoch continuation reproduced all three official numbered checkpoints. Each comparison covered 749 model tensors and 2,211 Adam tensors byte for byte, the scheduler and scaler state dictionaries, and both metric histories. The sampler delivered the same scene indices and input bytes, including the one-example tail. The prefetched restart also reproduced its reference epoch. [Checkpoint and trace comparisons](result.json)

| Committed epoch | Adam step on every updated parameter | Scheduler last_epoch | Learning rate |
|---:|---:|---:|---:|
| 0 | 3 | 1 | 0.0005 |
| 1 | 6 | 2 | 0.00005 |
| 2 | 9 | 3 | 0.000005 |

The epoch-1 mid-epoch checkpoint recorded two consumed microbatches, four lifetime Adam steps and zero pending microbatches. Its saved permutation was `[8, 3, 7, 5, 6, 4, 1, 0, 2]`. The restart consumed the suffix beginning at index 6 and reproduced every subsequent forward. The final pre-validation checkpoint recorded five microbatches and six Adam steps. Restarting there replayed validation, applied the epoch-1 learning-rate reduction once in the committed state, and completed epoch 2. Changing the validation limit caused a configuration error with the recovery file byte-identical afterward. [Boundary records and process exits](result.json)

## Renderer refusal and retry

The interrupted process saved pyroomacoustics 0.9.0 and one effective renderer thread at microbatch 2 of 5. A fresh process attempted to resume the same experiment with two effective threads. It exited 1 with the configuration-mismatch error before any forward call. The 55,718,413-byte recovery file kept the same SHA-256, inode and nanosecond modification time. The trace was identical and the experiment had neither a numbered checkpoint nor a pending temporary file. [Rejection and before/after file measurements](renderer.json)

Restoring the one-thread setting in that directory resumed from microbatch 2. Both that retry and a direct one-thread continuation from the same checkpoint matched a fresh uninterrupted epoch across the remaining three training and two validation batches, all checkpoint fields, and the results CSV. The full driver explicitly exports `PRA_NUM_THREADS=1`. Querying the installed library with PRA unset and OMP/MKL both set to 1 still returned 16 on this host. The audit used explicit settings and only queried the larger fallback. The version field was checked against the installed library. The controlled change was its effective thread count. [Renderer controls](renderer.json) · [Full driver](../../recipes/spatex_fixed4_full_20261202.sh)

## Original observations

The original recovery run used `mid_epoch.py` with SHA-256 beginning `f3bf1323`. Its worker retained the trainer's directory lock after SIGKILL. One fresh trainer received `BlockingIOError`. In the recorded repeat, the orphan still held fd 7 when probed, then exited in time for restart. Validation replay produced two identical epoch-1 entries in the raw Train/loss stream, giving steps `[0, 1, 1, 2]`. The original result is preserved byte for byte with SHA-256 `ba7d5be47d44c4f1fc9b97e626021d1264b1d02149540d9c967d0112ec84fad2`. [Original recovery result](before.json)

The original renderer probe accepted a 1-to-2 thread change from the same recovery file. All five resumed batch inputs changed despite identical sample seeds, and 744 of 749 model-state tensors differed at epoch end. The original renderer result is preserved byte for byte with SHA-256 `c68c599c2cc60117768402f8a6982677e0506232b52d94c7a66eab9e4c55c0f9`. [Original renderer result](before_renderer.json)

## Test design

The uninterrupted reference used the pinned official accumulated trainer with mid-epoch recovery disabled. The candidate used the same trainer through the recovery overlay. Both ran the full six-block fixed-4 TAC-DeFTAN2 model, dropout, block activation checkpointing, the released loss terms, Adam, room simulation, and the official validation metrics. Input speech came from the existing train-clean-100 and dev-clean installations. The official dataset rendered each example in memory.

The reductions were 64 ms mixtures and 128 ms enrollment at 8 kHz, nine training scenes and three validation scenes per epoch. Training used five microbatches of sizes 2, 2, 2, 2 and 1, with two microbatches per optimizer step. The fifth microbatch exercised both a short batch and a short accumulation group. Three epochs exercised two real ReduceLROnPlateau reductions by setting the fixed-LR period and patience to zero and the absolute improvement threshold to 100,000. These settings test continuation mechanics. The losses do not measure extraction quality at the released training scale.

Each process was confined to two logical CPUs, with one PyTorch compute thread. CPU FP32 uses a disabled GradScaler in the official CLI. The primary run used its native zero-worker loader. A separate comparison enabled one CPU loader worker to exercise prefetch against the same reference.

## Failure injection and comparisons

1. Complete epoch 0 using the segmented launcher. Start epoch 1 in a fresh process. Send SIGKILL after the fourth training forward, with the third microbatch's gradients pending. The last committed boundary is microbatch 2.
2. Attempt to resume with a different validation limit. Check the return code and digest of the recovery checkpoint. Restart with the original arguments and compare the replayed batches with the uninterrupted run.
3. Send SIGKILL immediately before the atomic replacement that publishes epoch 1. Validation, the scheduler step, TensorBoard writes and the CSV/graph save have already run. Restart from the final training boundary. Compare replayed validation and the next entire training epoch.
4. Repeat the mid-accumulation kill in epoch 0 with a prefetched CPU loader. Inspect the worker's open experiment-directory descriptors and probe the lock immediately after the trainer exits. Start a fresh trainer and, if it gets a lock error, retry after the lock becomes available. Compare the delivered samples and the completed numbered checkpoint against the zero-worker uninterrupted reference.

The observer records only batches delivered to the model, including their sample seeds, a digest covering mixture, target, enrollment and cues, the pre-forward PyTorch RNG digest, output digest and loss. It invokes the official forward and returns its outputs. The checkpoint comparison visits every key, validates types, tensor shapes and dtypes, and compares raw tensor bytes. It also checks Adam step counters, scheduler state, metric histories and the final CSV. The TensorBoard reader verifies the TFRecord checksums and compares each Train and Val child stream's tags, steps and scalar values. It checks whether replay replaced each epoch-1 file at the same path with a different inode. A separate lock probe checks exclusion while the trainer is alive and availability immediately after its death. [Runner](verify.py)

## Reproduce

From the baseline workspace, use the local training interpreter. The two commands run sequentially. The second command creates a fresh one-thread renderer checkpoint by killing the real trainer. It attempts a two-thread restart in the original experiment directory, checks the checkpoint and trace immediately, then retries at one thread. A separate one-thread continuation and an uninterrupted epoch provide controls. The script places its temporary checkpoints and caches under this audit directory and removes them when the run ends.

During harness development, a child environment override allowed a segmented trial to run extra epochs, and a long temporary path exceeded the Linux Unix-domain socket limit for worker IPC. The recorded launcher preserves the requested segment count and uses a short alias for the same audit-local temporary directory.

```bash
nice -n 10 .artifacts/env/spatex-train-gpu/bin/python -IB audit/spatex-resume-followup/verify.py
nice -n 10 .artifacts/env/spatex-train-gpu/bin/python -IB audit/spatex-resume-followup/verify.py --rir-probe
```
