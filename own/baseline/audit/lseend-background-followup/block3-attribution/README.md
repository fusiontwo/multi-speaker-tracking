# LS-EEND block 3 attribution

On the two preselected whole AMI dev meetings, the adjusted speaker-separability gap first exceeded 0.20 **inside the convolution residual of encoder block 3**. Both meetings improved at that step. IB4001 improved by 0.1031 and IB4002 by 0.0731. The gap remained above 0.20 through block 3 output. These observations localize the measured difference in this pair. The authors’ intermediate activations on these recordings are unavailable.

| Native activation | IB4001 | IB4002 | Gap |
|---|---:|---:|---:|
| Block 3 input from block 2 | 0.7879 | 0.5971 | 0.1909 |
| First feed-forward residual | 0.7805 | 0.6022 | 0.1783 |
| Retention residual | 0.7620 | 0.5781 | 0.1839 |
| Convolution residual | 0.8651 | 0.6512 | 0.2139 |
| Second feed-forward residual | 0.8530 | 0.6285 | 0.2245 |
| Final normalization | 0.8465 | 0.6259 | 0.2206 |

Each score uses both alternating 30-second temporal folds, 4 eligible speakers, and chance adjustment from 0.25. The independent prior scores and native activation bytes were verified on all 17,806 and 18,823 valid frames. The sublayer criterion here is the paired margin. The prior peer-median test covers the nine original stage endpoints. [Protocol](PROTOCOL.md) · [Paired measurements](runs/cpu-if_p9mgv/summary.json)

## Matched input, mask, position and context controls

The table gives IB4001 minus IB4002 after the modified third block and after propagation through the native fourth block. Every arm preserves frame order, the checkpoint, valid lengths and scoring folds. The mean exchange uses the other recording’s whole-meeting channel means at block 3 input, then restores each frame’s original deviation around its own meeting mean. This is an offline test of sensitivity to the average activation.

| Intervention | Block 3 gap | Block 4 gap |
|---|---:|---:|
| Native | 0.2206 | 0.5149 |
| Exchange input channel means | 0.1737 | 0.4449 |
| Supply all-true optional mask | 0.2206 | 0.5149 |
| Replace temporal position tensors with identity rotation | 0.2206 | 0.5149 |
| Diagonal-only within-chunk retention mask | 0.2822 | 0.4545 |
| Reset retention history every 500 frames | 0.2665 | 0.4566 |
| Reset retention and use diagonal-only mask | 0.2988 | 0.4869 |
| Reset convolution history every 500 frames | 0.2200 | 0.5178 |
| Replace all right-padding activations with 9 | 0.2206 | 0.5149 |

The input-mean exchange raised IB4002 from 0.6259 to 0.6599 and lowered IB4001 from 0.8465 to 0.8336. The active mask was identical between meetings, with four 500 × 500 causal matrices, zero future entries, 499,000 nonzero past entries and unit cross-chunk decay. Restricting it to the diagonal also affects the last row used to build the next chunk's state. At fixed zero carry, the diagonal restriction raised the gap from 0.2665 to 0.2988. Retention resets preserved the first chunk within floating-point rounding. The optional-mask, temporal-position and right-padding interventions each preserved every valid block 3 and 4 activation bitwise.

In the 1,000-frame native decode control, zeroing **decoder speaker-slot positions** changed 1,140 of 5,000 IB4001 decisions and 1,092 of 5,000 IB4002 decisions. The largest between-head logit range fell from about 2.0 to below 3.0 × 10⁻⁷ in both meetings. The encoder’s generated temporal sinusoids and the decoder’s speaker-slot positions have different measured effects. [Full measurements and tensor hashes](runs/cpu-if_p9mgv/A.json)

## Short convolution history

After observing the native crossing, a separate CPU replay isolated the 16-tap depthwise kernel in block 3. It reproduced the original inputs and native activation digests before applying the controls.

| Depthwise convolution control | IB4001 at block 3 | IB4002 at block 3 | Block 3 gap | Block 4 gap |
|---|---:|---:|---:|---:|
| Native | 0.8465 | 0.6259 | 0.2206 | 0.5149 |
| Keep only the current-frame tap | 0.7505 | 0.5620 | 0.1886 | 0.2737 |
| Apply all tap weights to the current frame | 0.7236 | 0.5021 | 0.2215 | 0.4666 |
| Bypass the convolution branch | 0.7554 | 0.5725 | 0.1829 | 0.4695 |

Discarding the 15 past-tap weights moved the paired gap below 0.20. Applying their weights to the current frame retained the crossing even though that control also removed the time variation from those 15 earlier convolution inputs. Both recordings lost absolute separability under all three controls. The native block 3 gap is sensitive to the branch's learned weighting, and the threshold alone cannot establish that varying past-frame inputs at this kernel are necessary. Earlier layers still supply temporal context. [Follow-up design](CONV_CONTROL.md) · [Convolution measurements](runs/cpu-if_p9mgv/convolution.json)

## Official path and software comparison

The A and B commands came from the registered S=5 dev run receipts. A used the `lseend` interpreter and release checkout. B used `lseend-copyinstall-20261130` and its separate release tree. Both used Python 3.10.22, PyTorch 1.13.0+cpu, Lightning 1.8.2, NumPy 1.23.5 and librosa 0.9.2. Executable and module paths, overlays, config and source hashes are in each receipt. The release requirements pin PyTorch 1.13.0 and Lightning 1.8.2. The upstream README advertises Python 3.9. The two local runs used the same released AMI checkpoint with the registered decoder-key transformation.

The native validation dataset independently produced identical features and labels in A and B. Whole-meeting encoder outputs were bit-identical across installations and matched the prior replay. In each installation, the actual Lightning `SpeakerDiarization.test_step` saved logits identical to direct `model.test` for both 100-second excerpts, including when the scoring labels were reversed in time. The first 98 seconds in each excerpt matched archived whole-run logits exactly, covering 9,800 speaker decisions. [A path and receipt](runs/cpu-if_p9mgv/A.json) · [B path and receipt](runs/cpu-if_p9mgv/B.json)

The newer CPU comparison used Python 3.11.18, PyTorch 2.5.1+cpu and NumPy 1.26.4. It consumed the identical serialized block 3 inputs and short acoustic feature matrices, model source and weights. Maximum absolute shifts were 1.53 × 10⁻⁵ at block 3, 2.39 × 10⁻⁵ at block 4 and 4.77 × 10⁻⁶ in short logits. Both adjusted probe scores in each meeting were identical across stacks and all 10,000 short-window decisions agreed. The changed interpreter and numerical libraries make this a runtime-stack comparison. [Newer runtime receipt](runs/cpu-if_p9mgv/alternate.json)

## Execution

Run `bash run.sh` from this directory. The local unit runs serially on CPU 9 with one CPU of quota, a 4 GiB memory cap, zero swap and hidden CUDA. It writes a new run directory each time. The CPU comparison recorded DiCoW holding the exclusive GPU lock with SPATEX waiting. The paired GPU measurement remains deferred behind P0. [Launcher](run.sh) · [Measurement code](measure.py) · [GPU lease observation](runs/cpu-if_p9mgv/launch.json)
