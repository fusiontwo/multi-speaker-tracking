# Independent LS-EEND layer audit

This audit runs the released AMI checkpoint on the two preselected whole meetings, IB4001 and IB4002. The independent Python environment uses the registered B source tree. The audit builds its own inputs from the archived A SoX 8 kHz Mix-Headset WAVs, applies the release's evaluation layers directly, and compares five speaker heads with the archived raw logits and HDF5 posteriors from both installations. All derived evidence is local to this directory. [Replay code](audit.py) · [IB4001](IB4001.json) · [IB4002](IB4002.json)

## Results

**Encoder block 3 is the first sustained crossing.** All 18 whole recordings were eligible. The table gives chance-adjusted balanced accuracy and the median of the 17 meetings other than IB4002. The gap is IB4001 minus IB4002.

| Stage | IB4001 | IB4002 | Gap | Peer median | Meets rule |
|---|---:|---:|---:|---:|---|
| acoustic | 0.2150 | 0.2108 | 0.0042 | 0.2064 | no |
| projection | 0.4486 | 0.3695 | 0.0791 | 0.3350 | no |
| projection norm | 0.4693 | 0.3847 | 0.0846 | 0.3737 | no |
| block 1 | 0.5934 | 0.4735 | 0.1199 | 0.5282 | no |
| block 2 | 0.7879 | 0.5971 | 0.1909 | 0.7879 | no |
| block 3 | 0.8465 | 0.6259 | 0.2206 | 0.8719 | yes |
| block 4 | 0.8522 | 0.3373 | 0.5149 | 0.8890 | yes |
| speaker embedding | 0.9399 | 0.3567 | 0.5832 | 0.9498 | yes |
| speaker posterior | 0.9153 | -0.0219 | 0.9373 | 0.9129 | yes |

Block 2 missed the 0.20 gap by 0.0091. Blocks 3 and 4 cleared the gap and peer-median requirements consecutively. Removing IB4001 from the peer pool also yielded block 3, with 16-peer medians of 0.8815 and 0.8920 at blocks 3 and 4. This locates the separation under the registered probe in these two selected recordings. [Full-split verification](full-split.json)

Both selected meetings had four eligible speakers, giving chance balanced accuracy 0.25. Identity scored 1.0 and its cyclic shift scored 0.0. IB4002 posterior balanced accuracy was 0.23354, or −0.02195 after chance adjustment. Across all nine stages, the largest difference from any reported balanced, adjusted, or shifted probe accuracy was 1.4 × 10⁻¹⁷.

The independent replays matched every saved five-head decision in A and B, including each HDF5 decision, across 17,806 and 18,823 frames respectively. Maximum absolute logit differences were 3.25 × 10⁻⁶ on IB4001 and 1.40 × 10⁻⁵ on IB4002. The measured replay cgroup peak was 2.55 GiB on CPU 9.

The first 30 seconds had zero eligible meetings. At 300 seconds, 17 of 18 qualified. Only FIE038 in IB4001 had ten or more solo-speaker frames in both folds (1,145 odd and 1,246 even). IB4002 had three qualifying speakers. The preselected prefix comparison therefore has no paired estimate.

## Inputs and scoring

The acoustic path uses float64 PCM, a centered 256-point STFT with a 200-sample window and 80-sample hop, 23 log-power mel bins, cumulative mean subtraction, seven context frames on each side, and tenfold subsampling. Model input hashes cover every frame of each selected meeting. Inference receives only this feature matrix, uses evaluation mode with gradients disabled, and fixes the decoder width at seven slots including silence and termination. Temporal retention runs across the entire meeting separately for each head. Speaker attention and feed-forward computation operate on short groups of frames to bound peak memory.

The scoring path checks the source IHM WAV and prepared WAV hashes, sample counts and complete meeting roster. It reads AMI dev `only_words` RTTMs, verifies their speaker and interval mapping against Kaldi `utt2spk` and `segments`, rounds endpoints on the native 10 ms grid and samples every tenth frame. The resulting label hash matches the prefix evidence on all 18 recordings. For IB4001 and IB4002 the full label and feature hashes also match the registered outputs. [Source and prefix checks](prefix.json)

Only solo-speaker frames enter the centroid probe. A speaker needs ten such frames in each fold. Thirty-second blocks alternate from the first frame, with three-second blocks in the thirty-second prefix. Each held-out fold tests centroids built from unit vectors in the opposite fold. Confusion matrices give true speaker by row and predicted speaker by column, in eligible-speaker order. The score averages per-speaker recall with equal weight across both folds. With K eligible speakers and balanced accuracy A, the adjusted score is (K × A − 1)/(K − 1). The one-hot identity and cyclic controls check speaker alignment and the direction of the shift.

## Execution

The replay and peer calculation run sequentially in one-core user units with a 4 GiB memory cap, zero swap and hidden CUDA devices. From a fresh output directory at this layout, run `bash run.sh replay` for the two inferences, then `bash run.sh peers` once the original whole-split result is available. Both commands publish files exclusively. The peer calculation reads saved per-record evidence and reconstructs source label counts for all 18 meetings. It also computes the median excluding both preselected meetings to expose the effect of including IB4001 in the registered peer pool. [Launcher](run.sh) · [Peer calculation](peers.py)
