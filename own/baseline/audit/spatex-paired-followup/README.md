# SPATEX fixed-4 direction supervision audit

**The starting model responded to the supervised direction. Whether paired training improves source handoff remains unmeasured.** On all four known mixtures, the official loss sent a nonzero gradient to the azimuth embedding for each of the two correctly cued sources. The gradient directions sometimes opposed each other locally. The bounded training comparison exceeded the registered timing projection, so neither experimental arm took an update. The registered tiny gate has its own 16-scene, full-duration criteria. This audit contributes no gate verdict. [Objective and controls](objective.md) · [Preregistration](PREREG.md)

## Known and held-out evidence

| Set | Sampling | Completed measurements |
|---|---|---|
| Known | Hold-2 training scene IDs 0–3, train-clean-100, seed 230, epoch 0 | Label reconstruction, four crossed cue/GT losses and gradients per scene at the frozen starting weights |
| Held out | Dev-clean IDs 0–3, seed 42, epoch 0, speaker pool disjoint from train-clean-100 | Label reconstruction and split integrity only. Transfer and handoff were unmeasured. |

Each window contains 2,048 samples (256 ms at 8 kHz). The window selection favors simultaneous energy in the two requested references. Both experimental arms would have used the same windows, scene order, number of views, dropout seeds and optimizer updates. The gate's ordinary objective supervises component 0 on each mixture. The paired objective devotes one of two visits to component 1 with its corresponding cue. This reallocates half the source-0 exposures at fixed compute. [Scene identities, crop hashes and powers](scenes.json) · [Arm design](PREREG.md)

All eight mixtures equaled the sum of the three dataset components on the active microphones. Component 0 and cue 0 matched the original target and cue exactly. At fixed cue, substituting GT changed the loss but produced zero waveform difference on every known crop. For GT 0, the mean loss fell from 0.4682 with cue 1 to 0.3177 with cue 0. For GT 1, it fell from 0.5489 with cue 0 to 0.4867 with cue 1. The two correctly cued gradients had negative cosine on 1/4 scenes over all parameters and 2/4 in the azimuth embedding. Their respective mean cosines were +0.207 and +0.034. This supports a working gradient path and shows mixed local alignment. The loss differences do not establish which source won an SI-SNR comparison. [Per-scene data and crossed-label gradients](gradients.json)

## Why the paired endpoint is missing

The original timing rule used the slowest known-scene forward/backward control, 11.66 s, and projected 34.75 min for 12 updates per arm or 48.74 min for 24. It selected the gradient-only fallback. Before training or producing an endpoint score, a separately recorded timing addendum retained the original scenes, arms and scientific thresholds and fixed the smaller dose of 12 updates per arm. It measured the two operation types separately, using only known data and disposable weights. [Original timing result](result.json) · [Timing addendum](TIMING_ADDENDUM.md)

| Direct timing measurement | Observed seconds | Planned calls |
|---|---:|---:|
| Single-cue inference | 2.55, 8.45, 1.32, 3.42 | 96 across start and both endpoints |
| Two-view Adam update | 9.26, 5.85 | 24 across both arms |

At 265.6 s elapsed from the first launch, the registered calculation gave 265.6 + 1.3 × (96 × 8.451 + 24 × 9.258) + 60 = **1,669.1 s (27.82 min)**. The admission ceiling was 1,140 s within the user's 20-minute limit. This is a conservative projection based on observed maxima. It does not establish a minimum possible runtime. The two source-0 timing updates were discarded. The actual combined experiment clock stopped at **4 min 26 s**, with CPUs 0–2 and CUDA uninitialized. No known or held-out trained endpoint exists, and none of the directional success criteria can be scored. [Calibration, device state and empty arm logs](mini_result.json)

## Verification

From the baseline directory, verify the recorded source hashes, label controls, runtime decision and missing endpoints using the standard library.

```sh
taskset -c 0-2 python3 -IB audit/spatex-paired-followup/verify.py
```

The numerical runner uses the pinned SPATEX training interpreter, official model and official accumulated trainer. The checkpoint, configuration, upstream revision, registration and code hashes are recorded in the JSON evidence. [Main experiment](run.py) · [Direct timing experiment](mini.py) · [Evidence verifier](verify.py)
