# Reading the figures

[Open the seven-page figure collection](figure_collection.pdf). The first page is the six-baseline comparison. Pages 2–5 are the main figures. Pages 6–7 contain controls. Each standalone PDF includes its English caption. The SVG preserves the exact glyph outlines, and the PNG is 360 dpi.

| Plate | What the reader can establish | Measurements |
|---|---|---|
| [Table 1 · Six baselines](../tables/six_baselines.pdf) | Which outputs can support a statement about words, speaker activity, identity, or target access on the same natural turns? | [Per-turn evidence](../05_model_complementarity/model_evidence_by_turn.csv.gz) · [Native results and assumptions](../tables/six_baselines.csv) |
| [Fig. 1 · Occupied tracks](../figures_main/01_failure_landscape.pdf) | An active output often belongs to someone else. Protecting that person’s activity sharply limits how much time can be reassigned. | [Activity bound and meeting intervals](../tables/protected_capacity.csv) · [Case evidence](../08_case_studies/figure.md) |
| [Fig. 2 · Misses by participation](../figures_main/02_speaker_coverage.pdf) | The least talkative speakers suffer more misses within the same meetings at comparable durations and overlaps. | [Matched estimates](../02_speaker_coverage/controlled.csv) · [Room sensitivity](../tables/room_sensitivity.csv) |
| [Fig. 3 · Three waveform models](../figures_main/03_model_comparison.pdf) | Same-clip exact-word gains coexist with losses. Inspect the originally correct and incorrect denominators separately. | [Exact words by turn and model](../05_model_complementarity/matched_turns.csv.gz) · [Cluster intervals](../tables/complementarity.csv) |
| [Fig. 4 · Target access](../figures_main/04_target_access.pdf) | Adding reference timing and target audio raises the recovery ceiling. Mandatory replacement can lose words. | [Four-meeting probe](../06_recoverability/target_probe.csv.gz) · [Paired outcomes](../tables/timing_target.csv) |
| [Fig. S1 · Spatial evidence](../figures_supplementary/S1_spatial_evidence.pdf) | A known direction helps extraction as the sources move apart. Identity attribution from spatial cues is a separate measurement. | [Paired room effects](../tables/paired_angle_effects.csv) · [All and enrolled probes](../tables/phase_probe.csv) |
| [Fig. S2 · Microphone budget](../figures_supplementary/S2_microphone_budget.pdf) | Most subset-specific wins favor seven microphones. Even oracle channel selection adds just five net recoveries at half budget. | [Coverage threshold sensitivity](../tables/threshold_sensitivity.csv) · [Net-optimal purchases](../07_compute_tradeoff/optimizer_recheck.csv) |

**Reading the common cohort.** All three waveform systems process the same annotated clips. Their inputs differ in microphone count and ArrayDPS receives the true source count. Exact transcripts permit a scoring permutation. Beyond DER estimates full-meeting activity. PhaseCoder has a separate enrolled-ID probe on 33 of the 61 turn keys, of which only 12 windows fit inside the shared clips. PATSE has no measured target direction here. Community-1 is an additional comparator in Figs. 1–2.

**Curation.** Room-specific simulations and budget optima are controls. Aggregate roster counts, return-gap distributions, other microphone layouts, WOLF phase statistics and the second acoustic example stay in the measurement folders. They have limited speaker ground truth, overlap a stronger panel, or address a different question. The previous eleven-plate edition is preserved in commit `39b0abe3d`.

[Exact printed captions](../reproduction/plates.py) · [Regeneration and validation](../reproduction/README.md)
