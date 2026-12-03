# Where the +50° collapse comes from

The completed continuous-yaw checkpoint chose +50° on all 512 held-out circles and all 512 arbitrary arrays. Both evaluations used the same 512 world sources and speech contexts from 250 held-out utterances. All four aligned and deranged prediction pairs matched the original archive. The independent waveform observer recovered the bearing within 10° on all 128 tested circles and all 128 arbitrary arrays. The source, label and physical checks are in the earlier geometry audit. [Geometry results](../CONTINUOUS_RESULTS.md) · [Feature provenance](features.json)

## Label frequencies and optimizer order

Replaying the original 48,000 minibatches accounted for all 6,144,000 training examples. The modal class was −170° with 171,789 examples (2.80%). +50° ranked 33rd of 37 bearing classes with 170,059 examples (2.77%). The rounding grid assigns half-width bins to −180° and +180°, with 85,248 and 85,410 examples respectively. No training label was no-source. The +50° bin ranked third in the last 1,000 batches, fourth in the last 100, and 34th in the last ten. [Counts, trailing ranks and exact minibatch histograms](counts.json)

| AdamW counterfactual | Original batch order | Reversed batch order |
|---|---:|---:|
| Bias only, zero initialization | −130° | +30° |
| Seed-zero affine head, body fixed at the final training-sample mean | +50° | −40° |

The second replay uses the original initial head and all original class counts, with the mean taken from the first 4,096 training contexts passed through the final backbone. Its effective-logit update agreed with explicit kernel and bias updates to 4.2 × 10⁻¹⁶ on the first 64 batches. These controls show that a constant representation, the original head parameterization and chronological optimizer updates suffice to reproduce the winning angle. The checkpoint does not preserve the intermediate backbone states needed to establish when the representation collapsed. [Counterfactuals and native head checks](verification.json)

## Input dependence at the final checkpoint

The literal bias alone picks −150°. Projecting the mean embedding through the azimuth kernel picks +50°. Adding the bias preserves +50° and leaves it 0.016194 logits above the runner-up, −90°. The bias contributes 0.010257 to that pairwise margin and the mean embedding contributes 0.005937. The per-example contribution to that margin ranged from −0.0000063 to +0.0000061. The output distribution is close to the empirical class distribution (total variation 0.00780). Held-out azimuth NLL is 3.59728002 with actual inputs and 3.59727998 with the mean embedding. Elevation and distance also always chose their training modes. [Head decomposition and posterior measurements](readout.json)

Moving the waveform alone to the next example changed the circle azimuth posterior by 0.00000327 mean total variation. Exchanging coordinates alone changed it by 0.000000605. Neither intervention changed any of the 512 winners. Cyclic coordinate derangement, joint channel relabeling and repeated mono also changed zero winners. The network's logits respond to the inputs, but their variation is too small to change its direction decision on these rosters. [Fixed-input controls](readout.json)

## Isolated correction

The mean embedding had norm 1.1000 and the RMS per-example deviation was 0.000148. Across 32 actual training minibatches, the median norm of the common kernel gradient component was 0.09131 and that of the input-dependent component was 0.00001305. Per-feature scaling raised the latter to 0.838. We tested the optimization issue with matched 640-update refits of the existing affine head using the same 4,096 training contexts and a frozen backbone. Centering and scaling statistics came from training only. [Preregistered criteria](PROTOCOL.md)

| Head | Circle hits/512 | Circle MAE | Circle NLL | Arbitrary hits/512 | Arbitrary MAE |
|---|---:|---:|---:|---:|---:|
| Frozen checkpoint | 39 | 85.71° | 3.59728 | 39 | 85.71° |
| Raw refit | 35 | 89.41° | 3.60140 | 35 | 89.41° |
| Centered refit | 35 | 89.41° | 3.59890 | 35 | 89.41° |
| Standardized refit | 28 | 93.53° | 3.59732 | 35 | 90.92° |
| Standardized, shuffled training labels | 31 | 91.52° | 3.61600 | 27 | 90.23° |

Hits use full-head Acc@10 and MAE uses forced circular bearings. Every row emitted 512/512 on each geometry. The standardized head emitted eight distinct classes on each geometry. Relative to the raw refit, it gained 24 circle hits and lost 31, a difference of −1.37 percentage points (utterance-cluster 95% bootstrap interval −4.13 to +1.41). On arbitrary arrays it gained and lost 27 each (0.00 points, −2.64 to +2.62). The primary correction criterion failed. The standardized head reduced training NLL from 3.59703 to 3.59116 relative to raw and improved circle NLL modestly, while bearing accuracy and angular error furnished no evidence of recovered localization. No variant was selected for promotion. [Full metrics and all four fitted heads](readout.json) · [Isolated parameters](folded-heads.npz)

All reported variant winners use the folded float32 heads. The native dense layer agreed with the independent folded calculation on every aligned winner for all four heads and both cohorts. Folding the standardized head changed one circle winner relative to the high-precision centered expression. This experiment covers one endpoint, one seed and a fixed-head repair. It does not identify a training-time causal defect in the renderer or establish what a backbone retrain would learn. [Native verification](verification.json)
