# Fixed-4 SPATEX whole-waveform level intervention

Each of 16 held-out scenes spans 2 seconds at 8 kHz. A single gain on all four channels placed source 1 at −9 or +9 dB relative to source 0 on mic 0. Both frozen checkpoints received the two native direction cues on each identical mixture. The primary cohort comprises the 12 scenes outside the earlier crop intervention. The four overlapping IDs are 0, 5, 10 and 15. [Preregistration](PREREG.md)

## Cue-switch margin

Values are mean dB. For each waveform, the margin is SI-SNR to source 1 minus SI-SNR to source 0. Switching from cue 0 to cue 1 yields the change in that margin. Positive values favor the newly requested source.

| Cohort | Checkpoint | Original | Unity sham | −9 dB | +9 dB |
|---|---|---:|---:|---:|---:|
| 12 disjoint | hold3 | +2.83 | +2.83 | +4.33 | +0.99 |
| 12 disjoint | 85.pt | +65.56 | +65.56 | +56.54 | +61.66 |
| All 16 | hold3 | +2.31 | +2.31 | +4.03 | -0.66 |
| All 16 | 85.pt | +62.18 | +62.18 | +53.56 | +62.05 |
| 4 prior crop IDs | hold3 | +0.75 | +0.75 | +3.13 | -5.60 |
| 4 prior crop IDs | 85.pt | +52.04 | +52.04 | +44.65 | +63.22 |

## Requested source versus louder source

A conflict is cue 1 at −9 dB or cue 0 at +9 dB. Each scene contributes two conflict trials. The first two counts rank the manipulated pair by SI-SNR. The remaining counts rank all three source images.

| Cohort | Checkpoint | Conflict trials | Requested wins pair | Louder wins pair | Pair ties | Requested first of 3 | Louder pair member first of 3 | Source 2 first |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 12 disjoint | hold3 | 24 | 0 | 24 | 0 | 0 | 18 | 6 |
| 12 disjoint | 85.pt | 24 | 21 | 3 | 0 | 21 | 2 | 1 |
| All 16 | hold3 | 32 | 0 | 32 | 0 | 0 | 24 | 8 |
| All 16 | 85.pt | 32 | 27 | 5 | 0 | 27 | 4 | 1 |
| 4 prior crop IDs | hold3 | 8 | 0 | 8 | 0 | 0 | 6 | 2 |
| 4 prior crop IDs | 85.pt | 8 | 6 | 2 | 0 | 6 | 2 | 0 |

## Verification

All 16 original mixture and target-image hashes matched the prior roster. The 64 original/sham pairs produced identical output bytes. Independent NumPy scoring of all 256 forwards differed from the native SI-SNR by at most 7.11e-15 dB. The release original scores for both cues on all 16 scenes agreed with the archived six-thread direction comparator to 0.0003 dB, with the same pair winners.

The worker ran on CPUs 8–9 for 46.81 min, with a peak RSS of 1535.9 MiB. CUDA initialization was false.

The cohort summaries also include concordant trials, true global loudness, joint handoffs, requested-source SI-SNR improvement and high-minus-low changes at fixed cue. Each per-scene entry carries its crop-overlap marker. [Verified cohort results](attempt-001/summary.json) · [Scene table](attempt-001/scene-table.csv) · [Raw per-forward scores](attempt-001/scores.jsonl) · [Checkpoint and resource manifest](attempt-001/run.json)
