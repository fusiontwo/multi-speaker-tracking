# Speaker coverage and recovery

[Open the overview and four main figures with captions (PDF)](main_figures.pdf)

[![Fig. A. Which outputs connect a speaker to the words?](../overview/A_evidence.png)](../overview/A_evidence.pdf)

**Fig. A. Finding:** Local MCA covers 23 of 32 overlapping turns with the correct track and delivers exact words on that same track for four.

**Implication:** Crediting a speaker recovery requires checking who spoke and which output carried the words.

[![Fig. 1. Which turns lose their speaker track?](../figures_main/B_overlap.png)](../figures_main/B_overlap.pdf)

**Fig. 1. Finding:** At more than 75% overlap, Community-1 misses 61% of turns and local MCA misses 78%, compared with 5% and 11% when overlap is 1% or less.

**Implication:** A system searching for uncovered speech must examine intervals where another speaker is already active.

[![Fig. 2. Does the participation gap persist within similar turns?](../figures_main/C_participation.png)](../figures_main/C_participation.pdf)

**Fig. 2. Finding:** Within the same meeting, duration band and overlap band, the least-active speaker quartile has a 19.0-point higher miss rate for Community-1 and an 11.5-point higher rate for local MCA.

**Implication:** Evaluate coverage across speakers with different amounts of speech, including those who contribute little to meeting-wide averages.

[![Fig. 3. How much does interferer direction change extraction?](../figures_main/D_geometry.png)](../figures_main/D_geometry.pdf)

**Fig. 3. Finding:** With the true target direction supplied, moving the interferer from 15° to 120° raises PATSE’s mean target SI-SDR gain by 5.00 dB.

**Implication:** Evaluate an extractor across angular separations and report how it obtains the target direction.

[![Fig. 4. What does a replacement transcript cost?](../figures_main/E_damage.png)](../figures_main/E_damage.pdf)

**Fig. 4. Finding:** Local MCA recovers ten exact transcripts and loses one, while ArrayDPS with the true count recovers two and loses six on the same 61 turns.

**Implication:** Score each intervention on both the errors it repairs and the correct speech it displaces.

[![Fig. S1. Which missing information raises the recovery ceiling?](../figures_supplementary/S1_recoverability.png)](../figures_supplementary/S1_recoverability.pdf)

**Fig. S1. Finding:** With reference boundaries and transcript-guided choice, far-field audio yields 17 exact transcripts from 32 track misses, rising to 29 when the target wearable is available.

**Implication:** Measure which targets the available microphones can recover before attributing the remaining errors to an action selector.

## Editorial decisions and evidence

Fig. 1 is the strongest population description in this collection. It compares the same 22,117 turns in 93 meetings on the same activity endpoint. Fig. 2 tests whether an imbalance persists within meeting, overlap and duration bands. Fig. 4 asks what happens when the available audio is actually replaced. Together they motivate a system that can find uncovered speech, attribute the evidence to an output and preserve correct speech during an intervention. These are exploratory, previously exposed cohorts. [Paper motivation](paper_motivation.md) · [Full paper captions](../captions/english.md)

| Figure | Raw evidence and scientific decision | Place in the paper |
|---|---|---|
| A | Rejoined the ASR hypotheses to the activity run that produced the corresponding MCA audio. On 32 heavily overlapping turns it covers 23, with seven exact transcripts and four satisfying both on the same slot. A dash denotes an unsupported check. The PhaseCoder output has no physical azimuth annotations for validation here. [Turn ledger](../data/AE_paired_turns.csv) | Background, immediately before Motivation |
| 1 | Reintegrated scored reference and prediction intervals. Community-1 misses 137/2,684 at ≤1% and 7,605/12,477 at >75% overlap. Local MCA misses 306/2,684 and 9,681/12,477. Whiskers and paired changes resample meetings. [Counts](../data/B_overlap.csv) · [Contrasts](../data/B_high_minus_low.csv) | First field observation |
| 2 | Matched top and bottom speaking-time quartiles within each meeting and within duration and overlap bins. Both intervals exclude zero. The matched-cell estimates are +19.0 and +11.5 percentage points. [772 strata per model](../data/C_matched_cells.csv) | Coverage across speakers |
| 3 | Recomputed the gain from the target and mic-0 SI-SDR measurements for each of 48 room-angle pairs. The target stays fixed. The paired 5.00 dB difference has a room-bootstrap interval of 3.88–6.15 dB. [Room measurements](../data/D_room_gains.csv) | Controlled geometry experiment |
| 4 | Rescored four waveform paths and the original mic against the same reference words. Gains/losses were 10/1 for local MCA, 2/1 for SpatialNet, 2/6 for oracle-count ArrayDPS and 0/5 for fixed-direction PATSE. Transition direction is encoded by position and fill. [Paired ASR decisions](../data/E_replacements.csv) | Last motivation result before specifying the objective |
| S1 | Rechecked each transcript against its reference and reproduced the hash-selected cohort. The nested ceilings are 0, 11, 17 and 29 turns out of 32. Just four meetings and privileged information support this diagnostic. [Turn choices](../data/F_sampled_turns.csv) | Supplement only |

### Correction to the earlier six-model comparison

The earlier overlap figure reported local MCA coverage of **17/32**. In four affected meetings the activity records used for the old comparison gave different coverage from the records attached to the exported MCA audio. The new overview verifies the run’s model digest and matches every activity segment overlapping each of the 18 crops to that run’s crop receipt, then computes the whole-meeting speaker permutation from those same native tracks. Six high-overlap turns cross the coverage threshold, all upward, yielding **23/32**. Across the full 61-turn cohort the change is **42 → 49**. The four exact transcripts on a matching active slot require a separate lexical and slot check. Fig. 1 and Fig. 2 explicitly analyze the original 93-meeting diarization series. That series contains 79 SC-initialized NSD profile files and 14 native activity files and does not join their outputs to ASR audio. [Paired original and audio-linked coverage](../data/AE_paired_turns.csv) · [Native file identities](../data/input_hashes.csv)

### What changed from Figs. 1–7

| Earlier figure | Editorial decision |
|---|---|
| 1 · Four metric panels | Fig. A now uses a shared turn set and distinguishes kinds of evidence in a single table. |
| 2 · 61-row evidence grid | The turn ledger remains available for inspection. A reader can see all supported checks in Fig. A without reading a grid of individual turns. |
| 3 · Two overlap strata on clips | Fig. 1 uses all shared meeting predictions, four specified exposure bands and paired uncertainty. Fig. 2 addresses speaker participation in a separate plot. |
| 4 · Lexical, track and bearing gains/losses | Fig. 4 mirrors two directions of the same exact-transcript transition on one axis. |
| 5 · Both speakers entirely correct | Near-zero complete-clip counts were sensitive to crop boundaries. The small cohort contributes to the two scoped comparisons A and 4. |
| 6 · Strict and lenient cutoffs | Repeated plots of the same clips were retired. The new plots define their endpoint and show sample or cluster counts. |
| 7 · One selected exchange | The example remains in the original archive. Controlled geometry and the privileged-input ceiling now have their own, separately scoped figures. |

### Statistical and measurement limits

- Meetings are the resampling unit for the field plots, and rooms for the geometry experiment. All intervals use 2,000 paired percentile bootstrap draws, seed 20261123. The pointwise bands do not guarantee simultaneous coverage. Counts in Fig. A describe its fixed probe. The original score keys, input digests and tested checkpoints allow inspection of the saved inference; the redesign recalculates measurements from these inputs. [Input manifest](../data/input_hashes.csv) · [Frozen checkpoint ledger](../../paper_observations/00_inventory/checkpoints.csv)
- Fig. 1 and Fig. 2 use a whole-meeting reference permutation to assign anonymous tracks for scoring. Community-1 provides an additional reference system. The local Beyond DER checkpoint gives a high-minus-low overlap difference of −3.9 points (95% interval −9.1 to +1.7), with 58.1% already missed in the lowest band. It lacks author pretraining. This counterexample limits generalization across diarizers. Neither plot identifies a newly arrived speaker. [All three systems](../data/B_overlap.csv)
- Fig. 2 compares talking-time quartiles ranked inside each individual meeting. It has a different denominator from Fig. 1. The estimand weights cells by the number of included turns, so larger cells have more influence. These observational data leave microphone distance, level, voice and fine-grained overlap as alternative explanations. [Cell weights](../data/C_matched_cells.csv)
- Fig. 3 holds the dry speech and noise seed fixed at all eight angles within each room. Room reverberation interacts with bearing. Only six room/speech pairs support its interval. It cannot establish a real-meeting direction estimator or select a run-time switching angle. [Rendering protocol](../../baseline_reanalysis/bearing_plan.json)
- In Fig. 4, 43 of 61 reference utterances intersect a crop boundary. Clip-level permutation allows oracle assignment during scoring. Recognition, channel count and available context mediate differences. The zero observed PATSE gains also produce a degenerate empirical bootstrap interval. A separate continuous-meeting check, using fixed speaker mapping and estimated timing across 610 turns, yielded **79 transcripts gained and 13 lost** with local MCA. The four meetings have gains/losses of 15/2, 15/3, 28/4 and 21/4. The continuous experiment has a different protocol and shares one meeting with the crop cohort. [Per-meeting counts](../data/E_continuous_check.csv)
- S1 selects eight inadequate-track turns per meeting under the frozen hash rule. The transcript oracle can retain any previously exact result as more outputs are added. The target wearable alone produces 28 exact transcripts. Close-talk access, target identity and reference time boundaries limit operational interpretation. [Sampling and oracle](../scripts/measure.py)

### Design and print inspection

The standalone plots are 3.45 inches wide. Fig. A uses 7.05 inches. The type is embedded Microsoft Times New Roman, and the SVGs preserve glyph outlines. Marker shape and dash distinguish the diarizers, open versus solid bars distinguish damage and recovery, and sign has its own position relative to zero. All plotted count and rate axes include zero. The controlled-angle plot uses a linear degree scale. The context line under each title names the data or experimental setting and its sample size. [Rendered PDF proofs](print_proof.png) · [Grayscale proofs](grayscale_proof.png)

We examined local MobiSys examples, including TimelyLLM Fig. 11, ARIA Fig. 12 and SynCheck Fig. 12, at their plotted scale. Their unit labels and economical placement of symbols informed the axes and keys. We also inspected participant-level measurements in SenSys, throughput comparisons in NSDI and the paired axes and compact tabulation in OSDI. The single-question plots here keep these elements and give the local MCA tracking and lexical measures separate definitions. [Local reference collection](/home/yereum/proj/toptier_figures/graphs) · [NutriEar, Fig. 8](https://mobile-systems.cl.cam.ac.uk/papers/sensys26.pdf#page=8) · [OrbitCache, Fig. 8](https://www.usenix.org/system/files/nsdi25-kim.pdf#page=10) · [Clockwork, Fig. 7 and Table 2](https://www.usenix.org/system/files/osdi20-gujarati.pdf#page=12)
