"""Release order and the single printed caption for each standalone plate."""

PLATES = [
    (
        "tables",
        "six_baselines",
        "Table 1.",
        "Six baselines on their native tests and 61 NOTSOFAR turns. Gains and losses count exact transcripts versus mic 0. Coverage requires half the full turn. Only 12 of 33 identity-probe windows fit inside a scored clip.",
    ),
    (
        "figures_main",
        "01_failure_landscape",
        "Fig. 1.",
        "Missed turns in 93 NOTSOFAR meetings. (a) Local MCA-DCF-DS misses Sarah while track 1 carries Beth. (b) Among 22,117 turns, each bar counts misses with at least half a turn of the indicated activity.",
    ),
    (
        "figures_main",
        "02_speaker_coverage",
        "Fig. 2.",
        "Speaker coverage in 93 NOTSOFAR meetings. (a) Correct track covers under half the turn (22,117 turns). (b) Least-minus-most talkative gap after matching 9,734 turns by meeting, duration and overlap. Whiskers show 95% meeting-bootstrap intervals.",
    ),
    (
        "figures_main",
        "03_model_comparison",
        "Fig. 3.",
        "Exact transcripts gained or lost versus microphone 0 across 18 clips per corpus. Initially incorrect/exact turns were (a) 33/3 and (b) 55/6. All models share a recognizer. ArrayDPS receives the true speaker count.",
    ),
    (
        "figures_main",
        "04_target_access",
        "Fig. 4.",
        "Local MCA-DCF-DS in four NOTSOFAR meetings. (a) An oracle adds audio choices for 32 missed turns (95% meeting-bootstrap intervals). (b) Replacing all 64 transcripts at reference times can lose previously correct words.",
    ),
    (
        "figures_supplementary",
        "S1_spatial_evidence",
        "Fig. S1.",
        "(a) PATSE separation gain over microphone 0 with known target direction in six simulated rooms. (b) PhaseCoder versus inter-microphone phase difference (IPD) for speaker identification with labeled enrollment in 129 NOTSOFAR meetings. Whiskers show 95% cluster intervals.",
    ),
    (
        "figures_supplementary",
        "S2_microphone_budget",
        "Fig. S2.",
        "Microphone choice for the DCF-DS statistical predecessor on 4,479 LibriCSS turns. (a) Only one layout reaches the required activity coverage. (b) Both oracles can skip recordings under the same measured runtime budget.",
    ),
]
