# What the fixed-4 objective supervises

The registered tiny run calls the official accumulated trainer on the original dataset item every time a mixture is visited. The reference is component 0 and its encoded azimuth is the cue. The switch evaluation changes the cue to component 1's azimuth, predicts with GT omitted and scores against the components. The repeated training input therefore has one supervised direction. Counterfactual queries on that same mixture appear only at evaluation. Across different mixtures, component 0 represents many speakers and directions. A system can learn direction dependence from those ordinary examples. A fit on a repeatedly seen finite set can also use mixture identity to predict the usual target. See `mode_tiny`, in particular `batches = [collate([items[i]]) ...]` and `evaluate(switch=True)`. [Tiny trainer and switch probe](../../tools/spatex_fixed4_compat/gates.py)

The dataset generates separate scaled, reverberant source images. With the fixed-4 configuration, image 0 equals the waveform target. Images 1 and 2 are the scaled interferers that entered the mixture. The paired intervention sets both the target tensor and the azimuth vector from image 1 on one of each two visits. Fixed inputs include the mixture, geometry, mask and source-0 enrollment. Source components and directions are stripped from the model's auxiliary inputs. [Dataset construction](../../.artifacts/src/spatex/src/training/dataset.py)

The model applies a learned azimuth embedding as a multiplicative feature gate in each extraction block. In DOA-only mode the waveform path uses the direction gate. The activity head still sees source-0 enrollment and supplies an auxiliary loss against activity derived from the requested GT. Thus changing the requested source also changes that auxiliary label while enrollment stays fixed. This experiment estimates the effect of switching the cue/GT pair under the configured total loss. It cannot attribute an effect to any one loss term. The GT is read for the loss after waveform prediction. [Extraction and total loss](../../.artifacts/src/spatex/src/training/network_TACDeFTAN2.py) · [Run configuration](../../.artifacts/outputs/spatex-fixed4-retrain-20261202/run/config.json)

For this configuration the loss is masked phase-constrained magnitude + 0.10 × activity BCE + 0.15 × interchannel phase-difference loss + 0.03 × coherence loss. The magnitude term weights target reconstruction and reconstruction of the residual mixture equally. SI-SNR has zero direct loss weight. The direction probe uses a channel-0 SI-SNR ranking, which can change independently of mean training loss. [Phase-constrained magnitude](../../.artifacts/src/spatex/src/helpers/utils.py)

## Label and gradient controls at the hold-2 starting weights

All eight full mixtures reconstructed exactly from their three components in the active channels. The original GT matched component 0 exactly, and its encoded cue matched the metadata azimuth on every scene. The minimum mic-0 mean-square energy across both requested references and all selected windows was 0.001566. Holding the cue fixed and changing GT left the predicted waveform exactly equal at both cues on all four known scenes. The 251 train and 40 dev speaker IDs had zero overlap. [Scene manifest](scenes.json) · [Gradient evidence](gradients.json)

| GT | Mean loss with cue 0 | Mean loss with cue 1 |
|---|---:|---:|
| 0 | 0.3177 | 0.4682 |
| 1 | 0.5489 | 0.4867 |

The correct cue reduced the mean configured loss for each reference even before the intervention. The following cosines compare the two correctly cued supervision gradients on exactly the same mixture and starting model. A negative value means the two first-order descent directions oppose each other locally. [Four-way gradients and crossed-label controls](gradients.json)

| Known index | All parameters | Azimuth embedding |
|---|---:|---:|
| 0 | −0.027 | −0.048 |
| 1 | +0.158 | −0.115 |
| 2 | +0.156 | +0.215 |
| 3 | +0.541 | +0.082 |
| Mean | +0.207 | +0.034 |

Every correctly cued example produced a nonzero azimuth-embedding gradient. The signs vary by scene, and the near-zero mean for the embedding combines both signs. These measurements concern local gradients at one checkpoint. They do not determine whether a trained model will select the requested source.
