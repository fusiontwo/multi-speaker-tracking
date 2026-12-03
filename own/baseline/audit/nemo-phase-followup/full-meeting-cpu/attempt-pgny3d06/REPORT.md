# TS3003c whole-meeting CPU result

Both FP32 arms finished all 10,709 consecutive 0.32 s-latency steps over 2,570 seconds of AMI SDM audio. TS3003c was the third of 12 recordings in the original first OOM cohort.

| Arm | DER | Miss | False alarm | Confusion | Ref / hyp speakers | SCA | Inference time | RTF | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| official | 8.71060% | 4.84772% | 3.06774% | 0.79515% | 4 / 4 | 100% | 7194.2 s | 2.799 | 3.00 GiB |
| lean | 8.71060% | 4.84772% | 3.06774% | 0.79515% | 4 / 4 | 100% | 6603.8 s | 2.570 | 2.94 GiB |

| Stage | Unequal steps | First unequal step (zero-based) |
|---|---:|---:|
| chunk | 0 | none |
| encoder | 0 | none |
| cache | 0 | none |
| posterior | 0 | none |

Whole-frontend equality — yes. Final posterior byte equality — yes. Changed posterior values — 0 of 2,056,000. Maximum absolute difference — 0. Final RTTM byte equality — yes.

The score uses this meeting's original reference RTTM, zero collar and includes overlapping speech. SCA is the speaker-count outcome for one recording. The singleton CPU comparison measures the frontend effect under this dtype and batch composition. Attribution of the historical cu13/cu12 difference remains open.

[Official RTTM](official/rttm/TS3003c.rttm) · [Lean RTTM](lean/rttm/TS3003c.rttm) · [Hashes and numerical comparison](comparison.json)
