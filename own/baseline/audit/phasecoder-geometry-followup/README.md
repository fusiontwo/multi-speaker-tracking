# PhaseCoder geometry counterfactuals on CPU

The released 6M localized 139 of 144 active windows within 10° with the correct coordinates. Randomly reassigning those coordinates to the same four audio channels reduced the count to 5. Moving the audio and coordinates together recovered 129 hits. On the same examples the frozen local 1.5M v1 obtained 4 hits with correct geometry and 2 with either permutation. These are synthetic diagnostics only. The four arrays and repeated speech snippets limit generalization. They provide no paper PASS or training-gate decision.

## Results

The released geometry function produced 128 nonfinite elements for one microphone exactly at the centroid of an eight-channel array. Moving only that microphone by 1/1024 m made every element finite. Across the saved validation bank and available training ring, none of 616,704 three- to eight-channel subsets had a microphone exactly at their centroid. The research CLI reports the invalid embedding before scoring a recording. This input limitation did not explain the bank results. [Release-code diagnostic](centroid.py) · [Counts by file](centroid.json)

Each hit requires a direction from the full 38-class azimuth argmax and circular error ≤10°. All 144 active windows count, including abstentions. The emitted count gives the denominator for conditional MAE. The four additional silent windows are scored separately. The bracketed order in a permutation identifies the original channel assigned to each input slot, starting at zero. [Complete metrics](metrics.json)

| Input and scoring reference | 6M hits / 144 | 6M emitted | 6M conditional MAE | 1.5M v1 hits / 144 | v1 emitted | v1 conditional MAE |
|---|---:|---:|---:|---:|---:|---:|
| Correct | 139 | 141 | 4.60° | 4 | 113 | 88.68° |
| Positions only, cycle [1,2,3,0] | 3 | 141 | 121.84° | 3 | 106 | 90.06° |
| Positions only, reverse [3,2,1,0] | 0 | 140 | 156.39° | 2 | 107 | 90.10° |
| Positions only, random derangement per example | 5 | 136 | 108.01° | 2 | 108 | 90.74° |
| Audio and positions, same random derangement | 129 | 140 | 5.60° | 2 | 109 | 91.00° |
| Source and array rotated +90°, rotated reference | 141 | 142 | 4.37° | 5 | 112 | 92.73° |
| Wrong rotation, same input with original reference | 0 | 142 | 90.17° | 2 | 112 | 89.50° |
| Positions exchanged with a different example | 7 | 136 | 84.16° | 2 | 109 | 89.50° |
| Zero geometry embedding | 8 | 137 | 88.88° | 10 | 143 | 87.29° |
| Array alone turned +90°, re-rendered audio, correct positions | 139 | 142 | 4.49° | 10 | 120 | 88.10° |
| Same re-rendered audio, stale positions | 0 | 143 | 89.92° | 10 | 120 | 87.07° |

**Rotation.** Physically rotating the source and microphones together gave an exact waveform match on re-rendering. The consistent and wrong-reference rows therefore use the same samples, coordinates and predictions. For 139 of the 140 windows where 6M emitted before and after rotation, its predicted bearing moved to within 10° of the expected +90° shift. V1 did so for 1 of 111. The mean circular deviation from the expected shift, including every active window by forcing a direction, was 3.47° for 6M and 89.31° for v1. Turning only the array provides a second check with independently rendered channel delays and a fixed world bearing. Correcting the metadata on that audio recovered 139 hits for 6M.

**Joint relabeling.** The 6M raw azimuth argmax changed on 33.3% of active windows after a joint relabel, but its forced bearing moved by just 4.03° on average. Randomizing the positions alone moved it by 106.46°. This is substantial tolerance to channel relabeling with measurable order dependence. The same coordinate-only intervention changed mean azimuth posterior total variation by 0.934 for 6M and 0.0081 for v1. Mean cosine similarity of the paired 256-dimensional output embeddings was 0.534 and 0.998, respectively.

**V1 sensitivity and accuracy.** With correct inputs, v1 had a mean top-two azimuth probability margin of 0.0050 and mean entropy of 3.617 nats (38-class maximum 3.638). Removing geometry changed its full argmax on 95.8% of active windows and produced 30 additional emissions, while forced MAE went from 88.47° to 87.06°. A changed winner in this nearly flat distribution gives little evidence of localization. A uniformly random forced bearing from the 36 distinct grid directions has expected Acc@10 of 5.56% and MAE of 90° on this angular sweep. With correct metadata, forced Acc@10 was 98.61% for 6M and 4.17% for v1. Both models abstained on all four baseline silent windows. These measurements characterize the frozen v1 checkpoint. They do not identify the training cause.

## Inputs and scoring

- Four fixed asymmetric four-microphone arrays have distinct 3-D shapes. Each has 36 bearings from −177° to +173° in 10° steps, elevations drawn from −11.25°, 0° and +11.25°, and distances from 1 to 2.5 m. Each base array also has one silent window. For the exchange, arrays 0 and 1 swap positions and arrays 2 and 3 swap positions at the same bearing. Every random microphone permutation moves all four positions.
- Four hash-checked LibriSpeech test-clean utterances supply two active excerpts each. The renderer applies a spherical direct-path fractional delay and amplitude for every channel at 16 kHz. The shared original window gain sets the RMS over all channels to −26 dBFS and also applies to the array-turn render. Each forward pass uses 4,000 samples, the release STFT and the pristine release geometry layout. Zero geometry means an exact zero at the embedding input, which avoids the undefined spherical angles of coincident coordinates. [Input hashes, array coordinates and model identities](inputs.json)
- The released checkpoint uses the previously restored local copy with regenerated Orbax structural metadata. Its restored state digest matches the recorded release. The small model uses the final independent retrain checkpoint `params-s2-004433.npz` at data step 103,433. Both its file and parameter digests match the prior evaluation. [V1 checkpoint record](../../evidence/inputs/phasecoder-1p5m-retrain-20261202.json)
- All three heads include forced and conditional MAE, class counts, class usage, exact-class accuracy, cross-entropy, confidence, entropy, no-source probabilities, detection precision, recall and silence specificity. MAE uses degrees for azimuth and elevation and metres for distance. The weighted loss uses azimuth + elevation + 0.5 × distance. Azimuth additionally has forced, conditional and all-active Acc@10, all-active coverage within 30°, per-array Acc@10 and paired hits gained and lost. All summaries weight individual windows equally.
- Paired active-window metrics compare each intervention with its own original example. They include argmax changes, total variation, forward KL, Jensen–Shannon divergence in nats, raw and mean-centered logit differences and embedding cosine similarity and L2 distance. Rotation scoring also compares the observed shift with the expected shift, for both forced bearings and common emissions. The rotation-aligned posterior metrics merge the equivalent ±180° endpoint bins, shift the 36 directional probabilities and preserve the no-source bin. [Paired predictions and per-example change measures](predictions.npz)

## Reproduce

From the baseline directory, full inference uses the local checkpoints, the test-clean sources, their existing synthetic-audit manifest and ffmpeg. It pins the process to at most two logical CPUs before importing numerical libraries, selects the JAX CPU backend, and runs the checkpoints sequentially. The recorded run used CPUs 14 and 15. The rescore command checks the prediction archive digest, recomputes every saved metric, and cross-checks seven azimuth metrics for both models and every condition against the earlier project scorer. [Runnable script](run.py)

```bash
nice -n 10 .artifacts/env/phasecoder/bin/python -IB audit/phasecoder-geometry-followup/run.py
.artifacts/env/phasecoder/bin/python -IB audit/phasecoder-geometry-followup/run.py --rescore
```

## Completed continuous 1.5M checkpoint

The separate 48,000-step continuous-circle checkpoint was evaluated on 22 paired geometry conditions with an independent waveform delay estimator. [Results, coverage and physical checks](CONTINUOUS_RESULTS.md)

The CPU follow-up replays all training-label counts, decomposes the +50° margin, and tests four matched frozen-body readouts. [Attribution and held-out repair results](attribution/RESULTS.md)

The §4.3 successor extends the historical nested-bank comparison to K8 and conditionally K16. [Registered exposure protocol](exposure/PROTOCOL.md) · [Queue and outputs](exposure/README.md)
