# §6 Nemotron independent rescore and GPU trace commands

## Full TS3003c at 0.32 s

On the original 2,570 s AMI SDM meeting, both singleton CPU FP32 runs scored **8.710604% DER and 4/4 speakers**. This meeting was third of the 12 recordings in the first feature sub-batch that exceeded GPU memory. I checked both original WAV and reference hashes, read all 10,709 consecutive trace entries in each arm, replayed both final posterior arrays through the pinned NeMo converter, and independently scored the regenerated RTTMs against the original reference. [Preregistration](../full-meeting-cpu/preregister.md) · [Source run](../full-meeting-cpu/attempt-pgny3d06/REPORT.md) · [Independent receipt](rescore.json)

| Quantity | Official and lean, each |
|---|---:|
| Reference speaker-seconds | 1,349.562 |
| Miss / false alarm / confusion, speaker-seconds | 65.423 / 41.401 / 10.731 |
| Total error, speaker-seconds | 117.555 |
| Exact-count recordings / evaluated | 1 / 1 |
| Final posterior | 257,000 frames × 8 slots, byte-identical |
| Hypothesis RTTM SHA-256 | `d754ff3c6d51f1a82216d0921de5e0fb05534d2ee432b709630e75226b0de841` |

All recorded chunk, encoder, cache/FIFO and emitted-posterior digests matched at every step. The FIFO became nonempty at zero-based step 0. At step 88 the first 222 of its frames moved to speaker memory. At step 162 the next transfer exceeded the 264-frame cache capacity and triggered compression for the first time. The pinned synchronous update appends embeddings and predictions, moves frames on FIFO overflow and compresses overflowing speaker memory. The cache threshold controls retained history. The speaker count comes from emitted activity in the scored region. [First compression trace](../full-meeting-cpu/attempt-pgny3d06/official-first-compression.json) · [Pinned update](../../../.artifacts/src/nemotron/nemo/collections/asr/modules/sortformer_modules.py)

The official and lean inference RTFs were 2.799 and 2.570. Native BF16 CPU inference had stopped in the encoder's layer normalization, so both whole-meeting runs used FP32. The historical BF16 GPU runs had the original 16-row outer batch and scored 13.72334% (A) and 8.79182% (B) on TS3003c, with four speakers in each. Singleton CPU equality isolates the frontend under the tested CPU conditions. The cause of the GPU gap remains open. [BF16 preflight](../full-meeting-cpu/attempt-pgny3d06/preflight-bf16/result.json) · [Historical recording scores](../clean-repeat/baseline-recordings.csv)

## Seven conditions with passing DER and a speaker-count mismatch

Both historical installations are within 0.10 percentage points of the card DER in each row. At least one installation misses the 0.10-point SCA tolerance. A is cu13, B is cu12. Each hit means that one recording has the exact reference count. The card-hit integer is uniquely determined by the printed percentage and roster size. Absolute error sums are the published count MAE times the roster size, rounded to the nearest integer. [Pinned card](../../../.artifacts/models/nemotron/README.md) · [Registered results](../nemotron.json)

| Channel / latency | Recordings | DER % card / A / B | Count hits card / A / B | Sum of absolute count errors card / A / B | Recordings correct only in A / only in B |
|---|---:|---|---|---|---|
| AliMeeting Far / 0.64 s | 20 | 11.03 / 11.0197 / 11.0386 | 17 / 17 / 18 | 3 / 3 / 2 | 0 / 1 |
| AliMeeting Near / 30.4 s | 20 | 6.40 / 6.4101 / 6.4198 | 18 / 19 / 19 | 2 / 1 / 1 | 0 / 0 |
| NOTSOFAR SC / 30.4 s | 160 | 11.00 / 10.9943 / 10.9563 | 125 / 129 / 127 | 35 / 31 / 33 | 5 / 3 |
| NOTSOFAR SC / 0.64 s | 160 | 13.35 / 13.3204 / 13.2936 | 88 / 90 / 88 | 74 / 73 / 74 | 8 / 6 |
| NOTSOFAR MHM / 1.04 s | 160 | 7.70 / 7.7896 / 7.7571 | 127 / 124 / 126 | 33 / 36 / 34 | 0 / 2 |
| NOTSOFAR MHM / 0.64 s | 160 | 7.99 / 8.0268 / 7.9866 | 127 / 128 / 128 | 33 / 32 / 32 | 2 / 2 |
| NOTSOFAR MHM / 0.32 s | 160 | 8.65 / 8.5746 / 8.6846 | 119 / 122 / 124 | 43 / 40 / 38 | 2 / 4 |

- **AliMeeting.** At Far 0.64 s, R8008_M8014 has three reference speakers. The fourth slot peaks at 0.527344 for A and passes 0.5 for just 15 frames. B's strongest unused slot peaks at 0.425781. B gains one correct recording and moves five SCA points above the published value. At Near 30.4 s, both runs' only error is R8009_M8028 (two reference speakers, three predicted). The weakest counted slot exceeds threshold for 347 frames in each. Identifying the publisher's two missed counts would require per-recording outputs. [Recording counts, slot peaks and frame counts](recordings.csv)
- **NOTSOFAR SC.** At 30.4 s, eight recordings switch between correct and incorrect across installations, producing a net difference of two hits. At 0.64 s, 17 recording counts differ. Fourteen switch correctness, and three change the magnitude of an existing error. B reproduces the aggregate hit count and absolute error sum at that latency. Card aggregates alone cannot identify the recordings the publisher counted correctly. [Changed recording IDs and signed error histograms](rescore.json)
- **NOTSOFAR MHM.** The roster has 160 IDs for 80 headset mixes. Each pair resolves to the same local audio and has equal reference and predicted counts within both installations at all three latencies. Pairing therefore forces even local hit and absolute-error totals. The card implies odd totals in all three conditions. At 0.64 s, the equal local totals of 128 conceal four changes in recording correctness. The parity result is conditional on the observed pairing and outputs. The publisher's per-recording inputs and predictions would distinguish a different mix or pairing from different predictions within a pair. [Recording ledger](recordings.csv) · [Headset source and pairing audit](../../../evidence/inputs/nemo-nsf-headset-pair-counts.json)

The CPU replay covered **1,680 recording-arm observations** across 14 historical caches. For each cache, NeMo validated metadata reconstructed from the source manifest, actual checkpoint configuration and stored command, including duration-sorted recording IDs, precision and streaming settings. Its bypass converter regenerated every RTTM byte for byte. The official counter counts distinct labels with a segment overlapping the manifest interval. The valid-frame strict-0.5 slot count agreed on every row. I independently calculated DER with optimal recording-level assignment, zero collar and overlap included. DER aggregates weight reference speaker-time. SCA and count MAE weight each recording once. All three DER components and all three headline metrics agree with the saved score exports within 1e-7. Historical caches establish what the saved predictions score. The new GPU comparison requires fresh inference on each arm. [CPU rescorer](rescore.py) · [Official region counter](../../../.artifacts/src/nemotron/nemo/collections/asr/metrics/der.py) · [Cache validation](../../../.artifacts/src/nemotron/nemo/collections/asr/parts/utils/sortformer_utils.py)

I also exercised NeMo's synchronous `streaming_update` on CPU with the checkpoint's module configuration and constant input tensors to measure when a later chunk can first use compressed speaker memory. On the emitted-audio timeline this starts at 27.20, 39.60, 39.36 and 39.12 s for the 30.4, 1.04, 0.64 and 0.32 s operating points, respectively. In SC at 0.64 s, four recordings in **each** stack had already emitted four distinct speakers against three references before 39.36 s. The first excess appeared at 29.16 s (S32063201), 29.28 s (S32063301), 29.60 s (S32071101) and 26.03 s (S32071301). Compressed-cache feedback cannot explain the initial overcounts on those four recordings. Every other observed overcount in the seven conditions first appeared after its feedback boundary, including R8008_M8014 at 486.83 s and R8009_M8028 at 1,363.17 s. Timing alone leaves their cause open. [Per-recording first excess times](recordings.csv) · [Per-stack timing totals and pinned source digest](rescore.json)

## Paired full-batch GPU commands

The previous paired observer recorded frontend hashes, final tensors and RTTMs on feasible cases. The prior operation tracer compared two software stacks on a shortened recording. The new command runs the original and lean frontend sequentially on the **same complete manifest** within one locked installation. It traces a selected recording in its actual sorted outer batch and compares final posteriors, RTTMs and scores for **every** recording. It preserves seed 42, BF16, native batch size 32 and the 36,000 s frontend budget. Each arm has a new prediction-cache path. For every consecutive step of the selected batch it records the chunk, encoder output, streaming state and newly emitted frames, including the padded tail. The comparison identifies the first unequal step and number of unequal steps at each stage. [Paired launcher](gpu_pair.py) · [Trace observer](trace_worker.py) · [Prior paired observer](../../../tools/nemotron_equivalence_20261202.py)

Run from the baseline root with the locked archive exposed at `.artifacts`. The first two commands reproduce the CPU rescore and dry verification. The next three run the TS3003c comparison on qualifying hardware and compare the two original GPU traces across installations. Each `run` requires a fresh output directory, both local GPU leases and the card launcher's per-stage capacity, free-VRAM, host and capture-disk checks. `--capture-volume` selects a separate capture filesystem. The default timeout is 7,200 s per inference. Instrumented timing includes host copies and hashing. [Admission thresholds](../card-gpu/README.md)

```sh
s=audit/nemo-phase-followup/section6
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  .artifacts/env/nemotron-official-cu13/bin/python -IB "$s/rescore.py"
python3 -IB "$s/gpu_pair.py" dry --out "$s/gpu-dry.json"

python3 -IB "$s/gpu_pair.py" run --stack cu13 --case sdm/0.32 --out "$s/ts3003c-cu13"
python3 -IB "$s/gpu_pair.py" run --stack cu12 --case sdm/0.32 --out "$s/ts3003c-cu12"
python3 -IB "$s/gpu_pair.py" compare "$s/ts3003c-cu13/official" "$s/ts3003c-cu12/official" --out "$s/ts3003c-cross-stack.json"
```

For the seven count conditions, the selected IDs are fixed in the dry receipt. The following commands produce 14 within-installation pairs, each with its own comparison. S32022101 at SC 0.64 s, for example, changes from six to seven predicted speakers against five reference speakers. It illustrates a count change that SCA alone cannot see. [All selected IDs and resolved-config checks](gpu-dry.json)

```sh
s=audit/nemo-phase-followup/section6
for stack in cu13 cu12; do
  for c in ali-far/0.64 ali-near/30.4 nsf-sc/30.4 nsf-sc/0.64 nsf-mhm/1.04 nsf-mhm/0.64 nsf-mhm/0.32; do
    python3 -IB "$s/gpu_pair.py" run --stack "$stack" --case "$c" --out "$s/$stack-${c%/*}-${c#*/}" || exit 1
  done
done
```

Dry verification composed all **32 native arm configurations** and checked scorer arguments in both locked installations for the eight planned comparisons per stack. A separate real-model CPU FP32 smoke test ran the paired entry point on two short, unequal-length inputs, verified the selected row's PCM, compared every one of 20 steps and matched both final tensors and RTTMs. Changing the saved FIFO digest at step 7 in a temporary copy made the comparator report exactly that one cache difference with identical endpoints. CUDA execution of the new observer and native-BF16 GPU parity remain unmeasured. [Dry receipt](gpu-dry.json) · [Positive and negative observer controls](observer-smoke.json)
