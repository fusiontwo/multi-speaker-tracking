# SPATEX fixed-4 paired supervision, 12 updates per arm

Paired supervision produced correct two-direction handoffs on **4/4 known crops**, up from **1/4** with standard supervision. The paired output also ranked the requested source first among all three sources on every known crop for either trained cue. On four speaker-disjoint held-out crops, joint handoffs fell from **1/4 to 0/4**. The registered diagnostic criteria were met on the known split only. The held-out sample is small, and these 256 ms co-active windows support conclusions only about this diagnostic. [Preregistration](../spatex-paired-followup/PREREG.md) · [Joined scene scores](scene_join.csv)

## Measured endpoints

A joint handoff requires cue 0 to prefer source 0 over source 1 and cue 1 to reverse that preference on the same mixture. Interaction is the change in the source-1 versus source-0 SI-SNR margin when switching from cue 0 to cue 1. Gain is mean channel-0 SI-SNRi in dB over the mixture for the requested source. All three model states were scored with cues 0, 1, 2 and zero, giving 96 inference calls. [Complete scores, training steps and contrasts](result.json)

| Split | Model | Normal hits | Switched hits | Joint handoffs | Interaction (dB) | Source 0 gain (dB) | Source 1 gain (dB) | Source 2 gain (dB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Known | Shared start | 4/4 | 1/4 | 1/4 | 20.78 | 5.21 | −3.85 | −6.61 |
| Known | Standard | 4/4 | 1/4 | 1/4 | 23.29 | 7.63 | −5.11 | −7.93 |
| Known | Paired | 4/4 | 4/4 | 4/4 | 42.92 | 7.00 | 6.97 | −5.98 |
| Held out | Shared start | 3/4 | 2/4 | 1/4 | 0.42 | −7.93 | −7.99 | −1.14 |
| Held out | Standard | 3/4 | 2/4 | 1/4 | 1.29 | −4.33 | −4.74 | −2.66 |
| Held out | Paired | 2/4 | 1/4 | 0/4 | −1.47 | −6.25 | −6.99 | −1.76 |

| Preregistered criterion | Known | Held out |
|---|---:|---:|
| Paired minus standard interaction ≥ 3 dB | +19.63 | −2.77 |
| Gain in joint handoffs ≥ 1 scene | +3 | −1 |
| Paired normal hits ≥ 3/4 | 4/4 | 2/4 |
| Gain in switched source-1 SI-SNRi ≥ 1 dB | +12.08 | −2.25 |
| Change in normal source-0 SI-SNRi ≥ −3 dB | −0.63 | −1.92 |

On known crops, the source-1 gain accompanied near-retention of the normal source-0 gain. For the unsupervised source-2 cue, paired training ranked source 2 first on only 1/4 known crops. The zero-cue control uses the same output for both requests and therefore gives zero joint handoffs throughout.

## Matching, verification and resources

Both arms started from the same frozen pass-237 weights and fresh Adam states. Each made 12 verified updates on 24 microbatches with zero skips. Standard had 24 source-0 labels. Paired had 12 each for sources 0 and 1. The arms ran sequentially with the same per-update dropout seeds, scene order, enrollment, optimizer settings and crops. The known IDs were 0–3 from train-clean-100 and the held-out IDs were 0–3 from dev-clean. All eight manifests matched, and the four original crossed-label gradient controls reproduced exactly. The earlier 20-minute decision files were checked by hash. [Scene manifest](scenes.json) · [Gradient controls](gradients.json) · [Earlier file hashes](prior_hashes.json)

The first worker completed the controls and shared starting evaluation. Its first training forward reached the tighter 5 GiB cgroup limit before it committed an update. The kernel recorded 5.30 GiB of worker RSS at termination. The successful worker reused the saved baseline and applied the same RNG-preserving DeFTAN block activation checkpointing to both arms. Prior CPU equivalence evidence compares every parameter, buffer and Adam state tensor after two updates. The successful worker peaked at **2.02 GiB RSS** and exited with code 0. Both services used CPUs 0–2 with CUDA hidden, a 5 GiB cgroup limit, swap disabled and an external RSS guard below 6 GiB. First launch to final exit was **29 min 27 s** including the retry. [First worker kernel record](attempt1/kernel-memory.log) · [CPU equivalence evidence](../../.artifacts/outputs/spatex-fixed4-retrain-20261202/gates/gate2b_optstep_cpu_fp32.json) · [Worker resources](resources.json) · [Final exit record](service.log)

The joined table can be regenerated with the standard library. The verifier checks the actual Adam counters, target sequences, original file hashes, resource record, per-scene scores and all five diagnostic criteria.

```sh
taskset -c 0-2 python3 -IB audit/spatex-paired-12step-cpu/join.py
```
