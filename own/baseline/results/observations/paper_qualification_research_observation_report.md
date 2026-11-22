# Research observations under qualified comparisons

Each observation is restricted to its measured population, identity rule, available conditioning and cost accounting. The two updated ASR tests use different tasks and do not establish a cross-model ranking.

## Output selection changes the SpatialNet comparison

On 4,479 LibriCSS test excerpts with provided boundaries, raw WER was 26.45%. At 10,000 updates a waveform-only energy rule yielded 22.38% and the transcript-assisted choice yielded 20.50%. The 1.88-point difference measures selection headroom for the same two outputs.

The energy rule commits before transcription. The oracle can select the target transcript even on a weak or interfering output. Their difference includes recognition errors, target ambiguity and separation quality. Interpreting it as causal evidence for any deployable routing method would require another independently evaluated policy.

![paper_qualification/spatialnet_selection](../figures/paper_qualification/spatialnet_selection.png)

LibriCSS excerpts use the release utterance boundaries and the same BLSTM/Kaldi decoder. Circles select the maximum-energy output without a transcript. Diamonds select the output with fewer reference word errors. Open and filled model symbols denote 2,100 and 10,000 updates. Population WER is word-weighted. The nine paired test gains each use one distinct parent session. Positive gain indicates fewer word errors.

Evidence: results/tables/paper_spatialnet_wer.csv and the paired utterance ledgers. The official sessions overlap in replayed source content. Source-disjoint sensitivity is reported separately in the evaluation report.

## What estimated-RTTM separation changes

Across four additional preselected NOTSOFAR meetings (669 shared crops, 5,194 words), pooled tcpWER moved from 37.79% to 29.21%. Insertions changed from 854 to 703, deletions from 602 to 549 and substitutions from 507 to 265.

Duplicate candidates changed from 588 to 147 pairs. The unaltered enrollment omitted 1/17 meeting-speakers. Changing the waveform leaves the enrollment and crop boundaries fixed, so any word improvement is conditional on the available tracks and time spans.

![paper_qualification/mca_meetings](../figures/paper_qualification/mca_meetings.png)

One physical seven-channel array per NOTSOFAR meeting. Both arms use identical estimated speaker tracks and sample boundaries, organizer Whisper Large-v3 and a five-second tcpWER collar. The meeting above the dashed line was the earlier independent test. The four other meetings were registered together before scoring. Panel (b) pools 5,194 reference words from these four additional meetings.

Evidence: results/tables/paper_mca_meetings.csv and each meeting’s rttm_asr/error_audit.json. Duplicate pairs can include natural simultaneous repetitions. Without clean reference images on these meetings, word edits cannot fully identify residual acoustic leakage or reverberation.

## Verification scope of experiments A–E

### A · Activity versus identity

NOTSOFAR, 129 meetings and 29,777 turns. At .50 the local TA missed any activity on 20,030 turns. At Dev-selected .25 this fell to 104. Correct-speaker misses remained on 11,570 turns. Activity calibration and attribution cause distinct failures. The original prior is missing. Historical low-activity and overlap strata describe the original operating point.

Evidence file: results/metrics/baseline_qualification/beyond_der/summary.json

### B · Spatial cue complementarity

With a shared enrollment protocol on 12,778 NOTSOFAR probes, PhaseCoder alone was right on 793 and IPD alone on 881. The accuracy difference was -0.69 pp (paired 95% interval -1.52 to +0.18). Enrolled closed-set identity probe with nominal geometry. The scores do not measure acoustic separation or physical localization on these recordings.

Evidence file: results/metrics/phasecoder_full_probe/summary.json

### C · Per-turn recovery upper bound

Across 80 NOTSOFAR meetings, three actions recovered 780 of 10,268 initial severe misses jointly, versus 719 for the strongest fixed action. The 61-turn gap is 0.59 pp of initial misses (95% interval 0.40 to 0.83). The action set changes physical array or diarization stage. It does not isolate within-array channel selection. Actions share many successes; the per-turn choice uses test labels.

Evidence file: results/recovery_oracle/notsofar_sc_array/summary.json

### D · Recovery at equal measured budget

Across 54 LibriCSS recordings at a 1,522 s budget, low-margin seven-channel processing recovered 100 turns. Optimal timing on that subset recovered 129; oracle joint timing/subset choice recovered 137. This is a different pipeline from MCA ASR. The ceiling includes only the measured processing components. There is no full-system FLOP, latency or deployed scheduler conclusion.

Evidence file: results/metrics/estimated_spatial_channels/budget_summary.json

### E · Damage and word duplication

In the same 19,331 NOTSOFAR turns as C, the fixed action with 719 recoveries damaged 1,390 previously covered turns, a net -671 under the historical coverage rule. The initial severely missed and previously covered populations have different denominators. Word-level duplicate-pair candidates in the new MCA audit are a separate endpoint. Historical three-stream replay and repaired four-stream recognition have separate provenance.

Evidence file: results/recovery_oracle/notsofar_sc_array/summary.json

The existing lineage audit links five experiment cards to input hashes and archived figures. None consumes the defective four-identical-waveform run. The repaired MCA comparison updates meeting recognition evidence only. Existing source data and scores are preserved.

Machine-readable evidence: results/tables/paper_observation_scope.csv and results/metrics/baseline_qualification/mca_lineage/observations.json. The earlier Research Observation Report contains the underlying stratifications and associated figures.
