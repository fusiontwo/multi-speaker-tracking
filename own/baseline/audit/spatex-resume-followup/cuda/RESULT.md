# SPATEX CUDA fixed-4 mid-epoch verification

**Passed** at 2026-12-02T18:55:26.976472+00:00.

Device cuda. Elapsed 54.4 seconds. The fixed-4 trainer used FP16 autocast and its own CUDA GradScaler.

| Arm | Processed forwards | Replayed uncommitted microbatches | State comparison |
|---|---:|---:|---|
| reference | 14 | 0 | exact |
| boundary | 14 | 0 | exact |
| mid | 15 | 1 | exact |

The fixture covers two reduced epochs with one prefetch worker, 5 training and 2 validation batches per epoch and 6 optimizer updates per completed arm. The comparison includes numbered model, Adam, scheduler, scaler and metric states, boundary RNG and loader generator state, validation and batch order.

[Full comparisons](gpu-k2cYDc6U/result.json)

[Attempt records](gpu-k2cYDc6U/) · [Preregistration](PREREG.md) · [CPU preflight](cpu-001/result.json)
