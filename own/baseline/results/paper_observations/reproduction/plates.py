"""Printing order, figure labels and captions for the released plates."""

DETAILS = {
    "02_failure_landscape": "S4_failure_landscape",
    "03_speaker_coverage": "S5_speaker_coverage",
    "04_model_comparison": "S6_model_comparison",
    "05_target_access": "S7_target_access",
    "06_spatial_conditions": "S8_spatial_conditions",
    "07_attributed_recovery": "S9_attributed_recovery",
}

PLATES = [
    (
        "figures_main",
        "01_six_baselines",
        "Fig. 1.",
        "Six frozen baselines on four tasks. ArrayDPS receives the speaker count, PATSE the target direction. "
        "PhaseCoder uses the locally calibrated azimuth convention. Whiskers are 95% cluster intervals.",
    ),
    (
        "figures_main",
        "02_turn_evidence",
        "Fig. 2.",
        "NOTSOFAR, 61 turns in 18 clips. Each column is one turn. Blue marks exact words or ≥50% time with a mapped track or any bearing. "
        "PATSE queries fixed 0° and 180°. ArrayDPS receives the true speaker count.",
    ),
    (
        "figures_main",
        "03_overlap",
        "Fig. 3.",
        "NOTSOFAR turns with <50% (n = 29) or ≥50% (n = 32) overlap. PATSE uses fixed bearings. Track and "
        "bearing coverage require at least half the scored turn. Whiskers resample meetings (95%).",
    ),
    (
        "figures_main",
        "04_recovery_damage",
        "Fig. 4.",
        "Changes on the same 61 NOTSOFAR turns. Exact words are paired with mic 0, tracks with Community-1, and "
        "bearing availability with raw-gain PhaseCoder. PATSE uses two fixed bearings. Counts use all turns.",
    ),
    (
        "figures_main",
        "05_two_speakers",
        "Fig. 5.",
        "Both transcripts were exact in 0/18 NOTSOFAR clips for each waveform model. (b) Each assigned track "
        "must cover half of every turn. (c) Bearings during 19.04 s of overlapping speech. PATSE uses "
        "fixed bearings.",
    ),
    (
        "figures_main",
        "06_scoring_rule",
        "Fig. 6.",
        "NOTSOFAR, 61 turns. Stricter scoring requires exact words or 95% time coverage. PATSE uses fixed "
        "bearings. A PhaseCoder response does not identify the voice. Whiskers resample meetings (95%).",
    ),
    (
        "figures_main",
        "07_meeting_example",
        "Fig. 7.",
        "First registered NOTSOFAR clip, MTG_32342. (a) Edits use clip-level assignment. (b) Jenny is above Sally for each track pair. "
        "Tracks use meeting-wide mapping. PhaseCoder marks any bearing. PATSE queries 0° and 180°.",
    ),
    (
        "tables",
        "six_baselines",
        "Table 1.",
        "Six baselines on their native tests and 61 NOTSOFAR turns. Gains and losses count exact transcripts "
        "versus mic 0. Beyond DER uses full-turn coverage, PhaseCoder clipped bearing coverage. Only 12 identity-probe windows fit inside a "
        "scored clip.",
    ),
    (
        "figures_supplementary",
        "S1_spatial_evidence",
        "Fig. S1.",
        "(a) PATSE separation gain over microphone 0 with known target direction in six simulated rooms. (b) "
        "PhaseCoder versus inter-microphone phase difference (IPD) for speaker identification with labeled "
        "enrollment in 129 NOTSOFAR meetings. Whiskers show 95% cluster intervals.",
    ),
    (
        "figures_supplementary",
        "S2_microphone_budget",
        "Fig. S2.",
        "Microphone choice for the DCF-DS statistical predecessor on 4,479 LibriCSS turns. (a) Only one layout "
        "reaches the required activity coverage. (b) Both oracles can skip recordings under the same measured "
        "runtime budget.",
    ),
    (
        "figures_supplementary",
        "S3_which_recordings",
        "Fig. S3.",
        "DCF-DS spatial predecessor, seven microphones, half the LibriCSS runtime budget. (a) Input order and low "
        "speaker-cluster margin each select 26 recordings (0S/0L denote short/long silences). (b) Diamonds show "
        "medians and central 95% ranges of budget-feasible random subsets. The matched control preserves the "
        "low-margin policy’s six condition counts.",
    ),
    (
        "figures_supplementary",
        "S4_failure_landscape",
        "Fig. S4.",
        "Missed turns in 93 NOTSOFAR meetings. (a) Local MCA-DCF-DS misses Sarah while track 1 carries Beth. (b) "
        "Among 22,117 turns, each bar counts misses with at least half a turn of the indicated activity.",
    ),
    (
        "figures_supplementary",
        "S5_speaker_coverage",
        "Fig. S5.",
        "Speaker coverage in 93 NOTSOFAR meetings. (a) Correct track covers under half the turn (22,117 turns). "
        "(b) Least-minus-most talkative gap after matching 9,734 turns by meeting, duration and overlap. Whiskers "
        "show 95% meeting-bootstrap intervals.",
    ),
    (
        "figures_supplementary",
        "S6_model_comparison",
        "Fig. S6.",
        "Exact transcripts gained or lost versus microphone 0 across 18 clips per corpus. Initially "
        "incorrect/exact turns were (a) 33/3 and (b) 55/6. All models share a recognizer. ArrayDPS receives the "
        "true speaker count.",
    ),
    (
        "figures_supplementary",
        "S7_target_access",
        "Fig. S7.",
        "Local MCA-DCF-DS in four NOTSOFAR meetings. (a) An oracle adds audio choices for 32 missed turns (95% "
        "meeting-bootstrap intervals). (b) Replacing all 64 transcripts at reference times can lose previously "
        "correct words.",
    ),
    (
        "figures_supplementary",
        "S8_spatial_conditions",
        "Fig. S8.",
        "(a) PATSE receives each true direction in turn. Both outputs must better match their intended voice in "
        "the same two-speaker mixture. (b) SpatialNet word error on 4,479 timed LibriCSS turns, grouped by "
        "overlap. Whiskers resample nine parent sessions (95%).",
    ),
    (
        "figures_supplementary",
        "S9_attributed_recovery",
        "Fig. S9.",
        "Local MCA-DCF-DS. (a) Of 33 initially wrong LibriCSS and 55 NOTSOFAR turns, progressively fewer "
        "recoveries retain the speaker ID and avoid unassigned words. (b) In four full NOTSOFAR meetings, "
        "identical estimated time boundaries are used before and after separation (95% meeting-bootstrap "
        "intervals).",
    ),
]
