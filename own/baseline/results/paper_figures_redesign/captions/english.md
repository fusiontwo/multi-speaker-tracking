# Paper captions

**Fig. 1.** Across 32 overlapping turns in 16 NOTSOFAR meetings, four audio front ends together produce exact transcripts on seven turns, all seven already exact with local MCA. Four are exact on the correct MCA track.

All turns have at least 50% overlap. The rows use the same reference turns. A transcript is exact if it has zero scored word edits after clip-level permutation. A correct speaker track covers at least half the scored turn after whole-meeting reference mapping. Linking words to a speaker additionally requires the matching output slot. N/A marks unsupported endpoints. PhaseCoder returns a bearing without a labeled source direction for verification. ArrayDPS receives the true speaker count, PATSE uses fixed directions, and Beyond DER lacks author pretraining. Inputs and temporal context differ by path.

[Six native outputs](../data/A_evidence.csv) · [Exact-turn unions](../data/A_output_union.csv) · [Turn ledger](../data/AE_paired_turns.csv) · [Vector figure](../overview/A_evidence.pdf)

**Fig. 2.** Community-1 and local MCA both missed 6,677 NOTSOFAR turns with over 75% overlap. Time-shifted local Beyond DER tracks still covered 73% as many of these turns, on average, as the original tracks.

From 12,477 turns with over 75% overlap, 6,677 have less than half coverage by their assigned speaker track in both Community-1 and local MCA-DCF-DS. Of these, both runs already register speech for at least half the turn on 6,569. For the added local Beyond DER output, each meeting’s entire multitrack activity pattern is circularly shifted by a quarter, half and three quarters of the scored duration. Each shift preserves each slot’s duty cycle and the concurrent track count distribution. The reference-to-slot assignment is re-estimated per meeting for the original and each shifted condition. The shifted point is the average of three counts. Whiskers give 95% paired meeting-bootstrap intervals. This diagnostic endpoint credits time coverage only. Beyond DER lacks author pretraining.

[Miss rates](../data/B_overlap.csv) · [Shared misses and activity](../data/B_shared_misses.csv) · [Time-shift control](../data/B_timing_control.csv) · [Vector figure](../figures_main/B_overlap.pdf)

**Fig. 3.** Across 9,734 NOTSOFAR turns matched by meeting, duration and overlap, adding local Beyond DER to the oracle widens the speaking-time quartile gap from 19.2 to 37.1 points.

Each meeting’s speakers are ranked by total speaking time. Compare the bottom and top quartiles within the same meeting, duration and overlap band, weighting each of 772 shared cells by its combined number of turns. A miss means the mapped track covers less than half of the turn. The two-system oracle chooses a whole track from Community-1 or local MCA. The three-system oracle can also use the experimental local Beyond DER track. Whiskers are 95% meeting-bootstrap intervals. Whole-meeting reference speaker mappings and the best-track choice are for evaluation.

[Conditional miss rates](../data/C_quartile_rates.csv) · [Matching cells](../data/C_matched_cells.csv) · [Paired gaps](../data/C_participation.csv) · [Vector figure](../figures_main/C_participation.pdf)

**Fig. 4.** With the true target direction supplied in six simulated rooms, PATSE gains 5.00 dB more at 120° than at 15° (paired 95% interval, 3.88–6.15 dB).

Local frozen PATSE in six simulated four-microphone rooms. At eight interferer bearings per room the target, dry speech pair, room and noise seed remain fixed. The sources have equal power at microphone 0, with 15 dB signal-to-noise ratio. The vertical axis gives the scale-invariant signal-to-distortion ratio (SI-SDR) improvement relative to microphone 0, for the fixed target only. The ribbon is a pointwise 95% room-bootstrap interval. The paired 120° minus 15° effect is 5.00 dB (3.88–6.15). The six rooms also have six distinct speech pairs. The controlled experiment supplies ground-truth direction.

[Per-room, per-angle reference and output scores](../data/D_room_gains.csv) · [means](../data/D_geometry.csv) · [paired contrast](../data/D_paired_difference.csv) · [Vector figure](../figures_main/D_geometry.pdf)

**Fig. 5.** In four NOTSOFAR meetings, 78 of the 79 transcripts corrected by local MCA-DCF-DS already had a speaker track covering at least half the turn.

Of 610 turns in four previously studied NOTSOFAR meetings, 481 had an incorrect microphone-0 transcript under the same estimated timing and fixed speaker mapping. A recovery changes a previously incorrect transcript to zero scored word errors on the separated stream. The two rates have their own initially incorrect denominators. Coverage uses the reference-mapped track and never selects an ASR hypothesis. Whiskers resample the four meetings. These groups can differ in SNR, duration and intrinsic difficulty. The fixed segmentation also directly constrains which words can be emitted.

[Recovery and damage by track](../data/E_recovery_by_track.csv) · [Meeting-level counts](../data/E_outcomes_by_meeting.csv) · [Paired contrast](../data/E_track_gap.csv) · [Vector figure](../figures_main/E_damage.pdf)

**Fig. S1.** For 32 track misses in four NOTSOFAR meetings, true boundaries and transcript-guided choice recover 17 exact transcripts from mic 0 and local MCA, or 29 with the target’s microphone.

Diagnostic upper bound in four NOTSOFAR meetings. From turns with less than half coverage by the target’s mapped track, eight per meeting were selected by a fixed hash. Rows cumulatively retain the current path and add access to the microphone-0 signal on reference boundaries, four local MCA slots on those boundaries, and the target speaker’s wearable. A transcript oracle keeps any exact output. The wearable alone gives 28 exact transcripts. Whiskers show count sensitivity under four-meeting resampling. Neither the reference boundaries, transcript selector nor target microphone is available to a deployed far-field policy.

[32 sampled turns and nested choices](../data/F_sampled_turns.csv) · [oracle totals](../data/F_oracle.csv) · [Vector figure](../figures_supplementary/S1_recoverability.pdf)
