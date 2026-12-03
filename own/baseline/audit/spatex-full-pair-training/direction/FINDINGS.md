# Fixed-4 direction loss, source levels and Gate 3 follow-up

**Hold3 responds to the angle throughout the network and usually fails to hand off the quieter source.** On the archived 16 independent dev-clean mixtures, it selected the quieter member of the requested pair on 4/16 trials and completed both directions on 2/16 mixtures. Release85 scored 15/16 on each measure. The historical Gate 3 result is 16/16 original and 2/16 switched, below the 12/16 switch requirement. [Joined receipts and CPU measurements](summary.json) · [Gate 3 record](../../../.artifacts/outputs/spatex-fixed4-retrain-20261202/gates/gate3_hold3.json)

| Original paired roster, full two-second mixtures | Original hits /16 | Switched hits /16 | Joint /16 | Quieter request /16 | Original / switched target SI-SNRi (dB) |
|---|---:|---:|---:|---:|---:|
| Gate, release85 | 16 | 15 | 15 | 15 | +14.88 / +13.98 |
| Gate, hold3 | 16 | 2 | 2 | 5 | +14.20 / −9.70 |
| Independent dev, release85 | 15 | 16 | 15 | 15 | +13.49 / +14.05 |
| Independent dev, hold3 | 8 | 8 | 2 | 4 | −10.20 / −5.02 |

A hit ranks the requested source above the other member of the 0/1 pair. Each scene has one quieter request and one louder request. The dev shuffled-cue joint counts were 3/16 for release85 and 2/16 for hold3. A shared zero cue gives 0/16 joint. The separately controlled whole-mixture level intervention forced ±9 dB conflicts and recorded 27/32 requested wins for release85 and 0/32 for hold3. [Original receipt joins](levels.json) · [Controlled level results](../../spatex-level-followup/full-duration/README.md)

## Where the cue changes the output

On gate and dev IDs 0 and 1, the full-waveform encoder, static geometry, encoder TAC and activity logits were bitwise equal across cue 0 and cue 1. Every one of the six direction embeddings, multiplicative gates, coattention outputs and TAC outputs changed. The table gives the mean L2 distance between the two cue activations divided by the mean of their L2 norms, using valid microphones. All 16 CPU pair rankings across these four scenes, two cues and two checkpoints agreed with the archived CUDA AMP rankings. The largest individual SI-SNR difference was 0.116 dB. [All layer measurements and archived score pairs](stages.json)

| Checkpoint | First direction embedding | First multiplied gate | First coattention | Final TAC | Decoder | Waveform |
|---|---:|---:|---:|---:|---:|---:|
| Release85 | 0.47 | 0.08 | 0.53 | 0.75 | 1.19 | 1.37 |
| Hold3 | 0.98 | 0.93 | 0.54 | 1.10 | 1.12 | 1.13 |

The magnitude of the hidden change alone does not identify the selected source. On the four full scenes, release85 reversed the source-1 versus source-0 SI-SNR margin on all four. Hold3 reversed it on zero. On the registered 256 ms dev ID 0 crop, substituting cue 1 into the first or last three gates gave average early/late contributions of **+11.53 / +2.22 dB** for release85 and **+1.26 / +2.72 dB** for hold3. Each contribution averages the change with the other half set to cue 0 and cue 1. All-six substitution reproduced native cue-1 audio bitwise. Release85's all-cue-0 margin on this crop was +0.05 dB, so even its +13.75 dB full switch favored source 1 at both ends of this short crop. This intervention localizes a difference on one waveform. [Substitution design](stage-intervention.md) · [Four assignments per checkpoint](stage-intervention.json)

## What the native loss trains

The fixed-4 configuration applies masked phase-constrained magnitude (PCM), 0.10 × enrolled-speaker activity BCE, 0.15 × interchannel phase difference (IPD), and 0.03 × coherence. Its direct SI-SNR loss weight is zero. The angle embeddings multiply extraction features at six blocks. The activity branch reads mixture features and the enrollment upstream of all six gates. [Official configuration](../../../.artifacts/outputs/spatex-fixed4-retrain-20261202/run/config.json) · [Official forward and loss](../../../.artifacts/src/spatex/src/training/network_TACDeFTAN2.py)

In train mode on the existing co-active crops from gate ID 0 and dev ID 0, both checkpoints produced finite nonzero gradients for the cue and all six embeddings. The four cue/GT combinations per checkpoint per scene used the same dropout seed and a restored starting state. Swapping GT at fixed cue preserved waveform bytes in all eight comparisons. Correct cue/GT pairing reduced the native total loss for 4/4 reference comparisons on release85 and 3/4 on hold3. The hold3 exception was the dev original target, with loss 0.4655 at cue 0 and 0.4447 at cue 1. [All native losses, gradients and waveform hashes](gradients.json)

| Mean azimuth-parameter gradient norm, four correctly cued cases per checkpoint | Total | PCM | Weighted IPD | Weighted coherence | Weighted activity |
|---|---:|---:|---:|---:|---:|
| Release85 | 0.765 | 0.825 | 0.187 | 0.013 | 0 |
| Hold3 | 0.797 | 0.692 | 0.262 | 0.038 | 0 |

The native waveform gradient reproduced the native total azimuth gradient exactly when propagated in one backward call. Independently backpropagating and summing the three waveform terms gave relative parameter differences up to 1.39%, with waveform-gradient sums agreeing within 1.41 × 10⁻⁷. Term norms are descriptive and combine as vectors. The mean cosine between negative total waveform-loss gradient and the increasing requested SI-SNR margin was +0.009 for release85 and +0.017 for hold3. The gradient of the loss can be sizeable while its local direction differs from that of the pair-ranking metric. [Per-term checks](gradients.json) · [Numerical and resource notes](CPU-NOTES.md)

Both existing full-duration arms used identical initial model/Adam/scaler, waveforms and pre-forward RNG, with 24 presentations, 12 Adam increments and zero skips each. The paired four-update mean losses were 0.386, 0.291 and 0.258. Standard gave 0.105, 0.110 and 0.107 against its source-0 objective. Pre-clip norms exceeded 0.5 on 6/12 paired and 1/12 standard steps. The L2 changes in azimuth parameters were 0.291 paired and 0.080 standard. At the CPU audit snapshot the four starting-state evaluation receipts and both training receipts were complete, and the original service was waiting to evaluate the trained endpoints. [Verified receipt summary](summary.json) · [Parent service status](../status.json)

## Target level and the two confirmed defects

The reverberant generator scales each interferer independently relative to source 0 using a uniform −5 to +5 dB SIR draw over the entire waveform and all active microphones before padding. This construction gives source 0 a 1/2 chance of being louder than either particular interferer and a 1/4 chance of being louder than both, apart from the power floor. The legacy scalar SIR stores the last interferer's draw. It agreed with measured source 0 versus source 2 on all 32 scenes to 0.000002 dB. The mean SIR to the summed interference was −3.46 dB on Gate 3 and −3.37 dB on dev. [Native gain computation](../../../.artifacts/src/spatex/src/training/dataset.py) · [Per-source and summed SIR](levels.json)

| Source 0 louder than source 1 on mic 0 | Gate /16 | Dev /16 |
|---|---:|---:|
| Entire waveform | 11 | 9 |
| Each speaker's own active frames | 12 | 9 |
| Frames where both speakers are active | 11 | 9 |
| Source 0 loudest among all three, entire waveform | 4 | 3 |

The activity-only power check uses nonoverlapping 20 ms frames above −30 dB of each source's own peak frame power. All 32 scenes had a shared active interval. These counts give little support for a target-always-louder rendering bug. The four repeated training IDs did skew the **requested** labels. Standard presented the louder member of the pair on 18/24 visits, paired on 12/24. The acoustic mixtures were identical. [Frame counts and powers](summary.json)

1. **Reverberant angle labels.** Cartesian wall clipping displaced one of 96 actual source positions, source 2 on dev ID 5, by 0.940°. All 96 encoded integer-degree labels matched the nearest rendered degree. Both requested sources and every Gate 3 source had the intended bearing. The patch shortens the ray at the first wall. On the affected scene it restored the angle and preserved the other two source images bitwise. Whole interior control mixtures were bitwise identical, and a 7.84° adversarial error fell to numerical zero. This defect cannot account for the original Gate 3 failure. [Geometry patch](preserve-rendered-azimuth.patch) · [Renderer regression](geometry-regression.json)
2. **Paired activity supervision.** The original paired batch keeps source-0 enrollment while switching the extraction GT to source 1. Native activity BCE derives its label from extraction GT even though the head has identical inputs for both requests. The two labels disagreed on **660/2,080 gate frames** and **435/2,080 dev frames**, including 143/520 frames on the four training IDs. The opt-in patch supplies the enrolled image only to the activity oracle. The switched regression changed the activity-head gradient by L2 0.150. The source-0 loss and gradients, both predicted waveforms, direction gradients and unlabeled inference matched bitwise. The historical source-0-only Gate 3 training never presented this contradictory pair. The experimental question is whether consistent auxiliary gradients improve subsequent shared features. [Activity patch](enrolled-activity.patch) · [Native regression](activity-regression.json)

## Corrected diagnostic

The private patched dataset reproduced all 16 original Gate 3 scenes bitwise. A geometry-only replay on the four training IDs would repeat the original inputs. The registered continuation instead varies just the paired activity reference. A disposable CPU step through the private dataset, private model and official accumulated trainer advanced Adam from 2,840 to 2,841. The fresh dev-clean roster uses IDs 16–31 with eight quieter source-0 requests and eight quieter source-1 requests. The full comparison includes the archived paired endpoint, the corrected endpoint, release85, zero and shuffled cues. Quiet and switched success criteria are frozen in the registration. [Corrected entry and commands](corrected/README.md) · [CPU trainer receipt](corrected/readiness.json) · [Registration](corrected/PREREG.md)

At submission the durable Gate 3 service was queued behind DiCoW P0 and the original paired test, with zero GPU seconds charged. It rechecks both dependencies before GPU use, serializes five stages under both GPU locks, yields after each stage and caps total lease time at ten minutes. Its terminal report is written under `corrected/`. The historical Gate 3 verdict remains NOT PASS. [Live queue status](corrected/status.json)

The numerical CPU checks can be replayed from the repository root. The two full-waveform checkpoint probes took 615 s combined. The successful native gradient probe took 378 s. All CPU receipts report CUDA uninitialized.

```sh
d=audit/spatex-full-pair-training/direction
for check in stages gradients levels geometry_test activity_test intervene verify; do
    "$d/cpu.sh" "$check" || break
done
cat "$d/corrected/status.json"
```
