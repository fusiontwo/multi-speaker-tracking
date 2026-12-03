# §5 matched LS-EEND device check

The enabled local user service `lseend-section5-matched-device.service` has one GPU dispatch reserved after DiCoW and the four prior P1 jobs. At submission all five predecessors were active. The waiting supervisor had CUDA hidden, no GPU or lease file descriptors, and no Torch or CUDA libraries mapped. The service persists across logouts and reboots through the user default target and user lingering. [Enqueue receipt](enqueued.json) · [Current status](status.json) · [Unit](lseend-section5-matched-device.service)

## Fixed measurement

Both sides use the released AMI checkpoint with SHA-256 `5b1df8f050faabda0432a650567c0e4db9826e54ba7d709677bfe3e62db5a73e`, the registered decoder-key mapping, native evaluation mode, FP32, and the same PyTorch 2.8.0+cu128 interpreter and source files. The local official installations use PyTorch 1.13.0+cpu with CUDA disabled at build time. The original attribution retained hashes and scalar results after removing temporary arrays. One CPU preparation recovered the exact tensors from the official path, then one CPU pass in the paired interpreter cached the numerical reference. The queued worker reads that cache. [Original receipt](../runs/cpu-if_p9mgv/A.json) · [Input hashes and shapes](inputs.json) · [Reference](cpu-reference.json) · [Frozen registration](registration.json)

| AMI meeting | Valid / padded frames at block 3 input | CPU fold confusion matrices and adjusted scores reproduced | Changed decisions against archived first 980 frames | Max absolute archived logit difference |
|---|---:|---:|---:|---:|
| IB4001 | 17,806 / 18,000 | 5 of 5 sublayers | 0 / 4,900 | 2.8610e-6 |
| IB4002 | 18,823 / 19,000 | 5 of 5 sublayers | 0 / 4,900 | 4.8876e-6 |

The full-meeting sublayer pass starts at the frozen block 2 output with the original padding. It compares the two feed-forward residuals, retention, convolution and final normalization in execution order, over valid frames. Reference labels enter the existing alternating 300-frame fold scorer. The short native `model.test` decoder uses the first 1,000 acoustic feature frames per meeting and all five speaker logits. It counts decision flips in both directions at the existing zero-logit boundary. For every sublayer and decoder output the worker records maximum absolute difference and RMS difference. The decoder also checks the archived whole-run logits on the first 980 frames. Across runtime builds, CPU activation bytes differed while the held-out scores and decisions above agreed. [Measurement code](worker.py)

## Admission and outcome

The supervisor polls the named units and terminal receipts. It binds DiCoW invocation `651c6876a2f045e99dd02c224ff6dbbd` and its 12-stage ledger, plus any later DiCoW batch. Its four predecessors are the SPATEX full pair, SPATEX corrected enrolled-activity Gate3, NeMo clean AMI repeat, and PhaseCoder rotation exposure successor. Each must have ended and published terminal evidence. Between-stage releases preserve their reservations. Missing evidence leaves the supervisor waiting with the reason in its status. It rechecks priority under both exclusive GPU leases, verifies the frozen files and CPU arrays, checks device 0 occupancy, and rechecks eligibility immediately before publishing its exclusive dispatch claim. [Supervisor](queue_job.py) · [Admission controls](admission-checks.json)

The service has one CPU of quota, CPU affinity 9, 4 GiB host memory, zero swap, and nice 15. The single GPU worker has a 300-second wall limit and a 27% per-process device memory fraction. Upon completion, `result.json` holds per-meeting numerical differences and `outcome.json` records termination. A worker error retains its local diagnostic. A restart after the claim validates an already published result or records interruption. It cannot dispatch a second worker. The service status is available with the command below.

```sh
systemctl --user status lseend-section5-matched-device.service
```
