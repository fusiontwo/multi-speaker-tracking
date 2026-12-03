# Nemotron whole-meeting CPU comparison

The two arms use the original 2,570-second TS3003c AMI SDM recording. In the original duration-sorted 16-meeting batch, TS3003c was row 2 (zero-based), inside the first card sub-batch of 12 that exceeded GPU memory. Its historical cu13/cu12 DERs were 13.72334% and 8.79182% respectively. Those earlier scores describe the recording selection. [Original per-recording scores](../clean-repeat/baseline-recordings.csv) · [Preregistration and input hashes](preregister.md)

The CPU preflight reproduced a mixed-dtype error in the native BF16 downstream layer normalization. FP32 completed all ten 240 ms advances on the 2.4-second prefix and exercised the official RTTM converter. That selected FP32 for both whole-meeting arms. [BF16 traceback](attempt-pgny3d06/preflight-bf16/result.json) · [FP32 preflight](attempt-pgny3d06/preflight-fp32/result.json)

The full worker validates the original manifest and model hashes, selects the original cut via NeMo's sorted Lhotse sampler, and checks the decoded samples against the WAV. It calls the model once with the intact waveform. Both arms use the same cu13 environment on CPU, synchronous streaming and seed 42. At each step it records the feature chunk and offsets, FastConformer encoder outputs, speaker cache, FIFO and auxiliary state, and newly emitted posteriors. These records include shapes, dtypes and SHA-256 digests. Final predictions are retained at native 10 ms resolution. [Worker](worker.py) · [Comparison](compare.py)

The independently managed service runs the official arm and then the lean arm. On completion it compares every step, hashes both RTTMs, scores both against the original reference, and publishes the attempt report. The status file identifies the active arm, records failures, and links the completed comparison. Each arm's `progress.json` updates every 64 steps. The timeout is six hours per arm. [Service status](status.json) · [Attempt report](attempt-pgny3d06/REPORT.md) · [Disk budget](attempt-pgny3d06/disk.json)

For a fresh pair, run the command below from the baseline root. Each invocation retains a new attempt directory. The service confines its workers to two CPUs and 6 GiB memory with zero swap, hides CUDA devices, and uses one worker at a time.

```sh
bash audit/nemo-phase-followup/full-meeting-cpu/run.sh
```
