# Fixed-4 SPATEX relative-level counterfactual

**On the four preregistered speaker-disjoint crops, hold3 followed the louder member of the manipulated source pair on all 8 cue–power conflicts.** The released epoch-85 model selected the requested source on 4/8 of those same trials. Holding each cue fixed and taking source 1 from 9 dB below source 0 to 9 dB above it changed hold3's preferred source from 0 to 1 on 7/8 paired comparisons. This supports a level-sensitive shortcut on these crops. It leaves the mechanism and its prevalence on longer speech open. [Frozen design](PREREG.md) · [Per-scene scores](attempt-001/scene-table.csv)

| Endpoint | Fixed-4 hold3 | Released 85.pt |
|---|---:|---:|
| Requested source wins when cue and relative power conflict | 0/8 | 4/8 |
| Louder of sources 0 and 1 wins those conflicts, also first among all three sources | 8/8 | 4/8 |
| Global loudest of all three sources wins those conflicts | 7/8 | 3/8 |
| Requested source wins the pair when angle and power agree | 7/8 | 7/8 |
| Requested source first among all three when angle and power agree | 5/8 | 7/8 |
| Fixed-cue low→high comparisons that switch from source 0 to source 1 | 7/8 | 3/8 |
| Fixed-cue low→high comparisons with increased source-1 margin | 8/8 | 6/8 |
| Correct handoffs for both angles on the same mixture, original / low / high | 0/4 · 0/4 · 0/4 | 1/4 · 1/4 · 2/4 |

A conflict is low-level source 1 with cue 1, or high-level source 1 with cue 0. Each cue–power stratum has two trials per crop, four crops per model. On conflict trials the third source never ranked first and there were zero ties. On one low-level crop source 2 had greater power than both members of the manipulated pair. “Louder” in the primary test refers specifically to sources 0 and 1. [Verified denominators, transitions and power rankings](attempt-001/summary.json)

## Size of the effects

The margin is mic-0 SI-SNR against image 1 minus SI-SNR against image 0. Increasing source 1 raised the unprocessed mixture margin by **29.64 dB** on average. Hold3's mean output margin rose by **21.13 dB with cue 0** and **18.50 dB with cue 1**. The released model's changes were **26.04** and **25.78 dB**. A rise alone can therefore reflect the input mixture. The discriminating observations are which source actually wins and what changes when only the requested angle switches. [Verified summary](attempt-001/summary.json)

| Mean margin change from switching cue 0 to cue 1 on an identical input | Original | Source 1 low | Source 1 high |
|---|---:|---:|---:|
| Fixed-4 hold3 | −1.87 dB | −2.84 dB | −5.47 dB |
| Released 85.pt | +23.27 dB | +18.71 dB | +18.45 dB |

Positive values favor the newly requested source. The release control retained directional sensitivity, although its original short-crop joint handoff was only 1/4. The earlier full-length direction-control receipt records 3/4 joint handoffs on these same four IDs and 14/16 on its complete unseen roster. The new level intervention was run only on the crops. [Original full-length receipt](../../evidence/inputs/spatex-fixed4-direction-controls.json) · [New scene table](attempt-001/scene-table.csv)

## Identity and controls

All **16/16** original four-channel test-clean mixtures matched the recorded waveform hashes, seeds and directions. Ordered reconstruction from the three ground-truth reverberant source images was bitwise identical to the dataset mixture for all 16. The 40-speaker test pool had zero overlap with the 251-speaker training pool. The scored IDs were 0, 5, 10 and 15, one 2,048-sample (256 ms) crop each, starting at samples 6,144, 6,144, 8,192 and 8,192 respectively. The crop rule used source activity only. [Roster, component and realized mixture hashes](attempt-001/roster.json)

Only source 1's amplitude changed, identically on all four channels. The reference for source 1 was its correspondingly scaled image. The common mixtures, fixed source order, native cue vectors, geometry and absent enrollment argument follow the original DOA-only control. Each predictor received audio and the requested direction; references went to the scorer after each forward. The original and the independently decoded unity-gain reconstruction gave identical waveforms for **16/16** scene × model × cue comparisons. [Frozen runner](experiment.py) · [Per-forward scores and hashes](attempt-001/scores.jsonl)

The two frozen checkpoints were the released epoch 85 and the pass-355 hold3 state (2,840 historical optimizer steps). Across four scenes × four arms × two cues × two checkpoints there were **64 forward calls** on **12 distinct mixture inputs**. Wall time was **46.69 s**, peak process RSS **899.36 MiB** and cgroup peak **648.34 MiB**. The foreground run used CPUs 8 and 9, a 4.5 GiB hard memory cap, disabled swap, and CPU FP32 throughout. [Checkpoint and execution manifest](attempt-001/run.json) · [Resource receipt](attempt-001/resources.json)

## Reproduce

From the baseline directory, the first command verifies the saved measurements and regenerates their summary and scene table. The second checks the saved evidence hashes. The final command repeats the frozen experiment under its CPU, memory and wall limits in a fresh numbered attempt.

```bash
d=audit/spatex-level-followup
taskset -c 8,9 python3 -B "$d/verify.py" "$d/attempt-001"
(cd "$d" && sha256sum -c evidence.sha256)
"$d/run.sh"
```
