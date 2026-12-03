# Frozen continuous 1.5M checkpoint on paired geometry changes

The completed 48,000-step checkpoint emitted azimuth class 23 (+50°) on every one of 2,816 forward examples. The 22 conditions share the first 128 registered held-out speech contexts, drawn from 108 utterances. The unchanged circle and arbitrary-array conditions each scored 7/128 within 10° with 85.67° circular MAE. There were zero abstentions. The full original endpoint archive also contains just class 23 across all 512 examples in each of its four conditions. [Registered design](CONTINUOUS_PROTOCOL.md) · [Completed training run](../phasecoder-continuous-rotation/RESULTS.md)

The delay-based observer recovered the world bearing within 10° on all 128 original circles and all 128 original arbitrary arrays, with mean errors of 0.33° and 0.63°. It used the PCM samples, microphone coordinates, horizontal-source assumption and candidate ranges of 1, 2 and 3 m. It estimated interchannel time delays with GCC-PHAT and fit spherical delays on a 1° bearing grid. The actual ranges varied continuously from 1 to 3 m and were withheld from the estimator. The observer measures information available under this clean direct-path setup.

| Paired condition | Model hits / 128 | Model MAE | Observer hits / 128 | Observer MAE | Delay-ambiguous / 128 |
|---|---:|---:|---:|---:|---:|
| Held-out circle, radius 4.5 cm | 7 | 85.67° | 128 | 0.33° | 0 |
| Same circle, fixed yaw 0.3 rad | 7 | 85.67° | 128 | 0.37° | 0 |
| Radius 3.5 cm | 7 | 85.67° | 128 | 0.45° | 0 |
| Radius 9 cm | 7 | 85.67° | 128 | 0.27° | 0 |
| 2:1 ellipse, same major diameter | 7 | 85.67° | 128 | 0.37° | 0 |
| In-plane microphone jitter, ±3 mm before centering | 7 | 85.67° | 128 | 0.36° | 0 |
| Rigid tilt, 30° | 7 | 85.67° | 128 | 0.44° | 0 |
| Alternating heights, ±1.5 cm | 7 | 85.67° | 128 | 0.33° | 0 |
| Four collinear microphones | 7 | 85.67° | 75 | 35.40° | 121 |
| Three-mic ring | 7 | 85.67° | 128 | 0.49° | 0 |
| Six-mic ring | 7 | 85.67° | 128 | 0.30° | 0 |
| Original arbitrary 3-D | 7 | 85.67° | 128 | 0.63° | 2 |
| Same arbitrary XY, flattened | 7 | 85.67° | 128 | 0.56° | 2 |
| Same XY, scaled to 9 cm diameter | 7 | 85.67° | 128 | 0.43° | 1 |
| Same XY scale, restored heights | 7 | 85.67° | 128 | 0.52° | 1 |
| Normalized XY, cyclic polar order | 7 | 85.67° | 128 | 0.43° | 1 |
| Array alone turned +90°, fresh render | 7 | 85.67° | 128 | 0.33° | 0 |
| Circle coordinates deranged, PCM fixed | 7 | 85.67° | 0 | 114.54° | 0 |
| Circle with zero geometry embedding | 7 | 85.67° | — | — | — |
| Joint channel and coordinate permutation | 7 | 85.67° | 128 | 0.33° | 0 |
| Array and source turned +90° | 8 | 96.35° | 128 | 0.33° | 0 |
| Array and source reflected in Y | 7 | 96.39° | 128 | 0.33° | 0 |

The model and observer emitted a bearing for every applicable row. The zero-embedding condition has no coordinate input for a delay fit. Each ambiguity count measures whether an alternative bearing at least 20° away matches the exact interchannel delays within 0.1 sample RMS at the actual range. Two original arbitrary arrays met that tolerance even though the waveform observer found the correct bearing.

## Physical and model checks

- On the line, the waveform observer still measured pair delays with median RMS error 0.039 sample, essentially the same as on the circle. Reflecting the source through the line left all microphone distances unchanged to 1.8 × 10⁻¹⁵ m. The exact reflection was at least 20° away in 112/128 cases. The tolerance-based grid test flagged 121/128. The observer got 68/121 flagged and 7/7 unflagged examples within 10°.
- Deranging only the circle coordinates dropped the observer to 0/128 against the world bearing and gave 128/128 against the bearing implied by the cyclic coordinate shift. Jointly permuting coordinates and audio restored all 128 hits. Turning the entire scene moved the observer by +90° on every example, with maximum circular deviation below 2 × 10⁻¹⁴°. The model continued to emit +50°. The change to eight model hits in the turned frame follows from the changed references.
- The measured circle delays had median RMS error 0.039 sample against true spherical delays. All 128 waveforms were nonzero. The observer recovered all 13 below −80 dBFS RMS and all 115 above that threshold. The gate renderer placed four impulse peaks at exactly the expected 73, 77, 79 and 75 sample delays. Maximum amplitude error against the spherical gain law was 3.73 × 10⁻⁹. A joint turn or reflection preserved the rendered samples bit-for-bit. A channel permutation reproduced the appropriately reordered samples bit-for-bit.
- The checkpoint responds weakly at the logit level. With correct circle geometry, mean top-class probability was 2.900%, the mean gap to second place was 0.0466 percentage points, and mean entropy was 3.602 nats. Deranging coordinates changed mean posterior total variation by 6.97 × 10⁻⁷ and changed zero winning classes. Reconstructing the azimuth logits from the saved 256-dimensional embeddings and checkpoint head weights reproduced them exactly. These measurements locate a failure to express the observable bearing at the trained output. They do not establish a training cause.
- The generator replay matched the registered hashes of all 512 dry contexts, microphone distances, position embeddings, labels and source azimuths. Independent Cartesian and angle calculations agreed with the three generated label columns. The CPU first-128 predictions matched the archived GPU forced and full predictions on all three corresponding conditions (circle, deranged circle and arbitrary). The checks found no physical-generation or label defect requiring repair. The checkpoint retains its original repeat embedding layout.

This is a single-seed diagnostic on held-out utterances from the continuous run's pool. The source stays horizontal, and microphone count changes use the same circumradius. The first-128 rate and the earlier all-512 rate have different denominators. No training, new gate decision or upstream change was made.

## Reproduce

From the baseline directory, run the two commands below. The first uses the existing environment with the audio decoder and sets JAX to CPU. The worker used logical CPUs 14–15 with one BLAS/OpenMP thread, measured 22.4 seconds from initialization through archive creation, and peaked at 0.71 GiB in a 6 GiB scope. The execution timeout is 15 minutes.

```bash
bash audit/phasecoder-geometry-followup/continuous_axes.sh
taskset -c 14,15 env OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder/bin/python -IB audit/phasecoder-geometry-followup/continuous_verify.py
```

[Per-condition metrics, speech offsets and hashes](continuous-paired.json) · [Per-example logits, embeddings, observer estimates and geometry](continuous-paired.npz) · [Independent rescore](continuous-rescore.json)
