# Failure, recovery and damage in multi-speaker recordings

## Experimental setup

The four local releases were audited at their native recording clocks. LibriCSS parent sessions and NOTSOFAR meetings define independent sampling units. Fully trained local diarizers, frozen released components and early supervised checkpoints are identified separately. Speaker assignments use maximum session overlap. A missed turn has less than 5% correctly attributed coverage; recovery requires at least 50%. Correct lexical content, detected activity and correctly attributed words are separate outcomes.

## Failure characterization

Research question. Which speakers and utterances lose their mapped identity?

All 90,922 evaluable reference utterances had a frozen TA prediction. All 378 recording-level speaker-time decompositions were checked against NIST md-eval. MCoRec test and WOLF lack comparable timed references. The machine-readable strata also give failure rates by speaker count, instantaneous concurrency, first appearance and utterance length.

![local_closeout/local_failure_profile](../figures/local_closeout/local_failure_profile.png)

Frozen local EEND-TA on all 54 LibriCSS and 129 NOTSOFAR test recordings. Left, the denominator is distinct reference speakers per recording. Right, the denominator is reference utterances. A miss covers less than 5% of the reference speaker or utterance time under the session-wide identity mapping. Bars are 95% intervals from 2,000 parent-session or meeting resamples. Empty bins have no marker. Positive overlap bins include their upper endpoint. Audio conditions and speaker activity can covary.

Observation 1. On NOTSOFAR test, all 14 speaker-recordings in the 10–30 s bin were below 5% recall, versus 135/195 (69.2%) above 120 s. Yet zero-overlap utterances were missed 3,666/3,723 times (98.5%), versus 13,967/16,386 (85.2%) above 75% overlap. An overlap-only trigger would ignore a high-risk stratum. The comparison is conditional on a weak local checkpoint; speech level, identity coverage and airtime may covary. Exact-zero misses are also retained separately from low, positive recall.

| Method limitation | System design hypothesis |
| --- | --- |
| A trigger that requires overlap cannot process an entirely solo missed turn. | Test candidate proposals on low-evidence solo turns as well as overlaps, including reappearing identities. |

## Spatial feature effectiveness

Research question. Does a learned spatial representation supply information beyond an inter-channel phase cue?

Observation 2. On 12,778 paired identity probes, magnitude scored 39.2%, IPD 53.2%, ILD 49.6%, SCM 38.5% and PhaseCoder 52.5%. PhaseCoder minus IPD was -0.69 points (95% meeting-bootstrap interval -1.52 to +0.18). Only PhaseCoder identified 793 probes correctly and only IPD identified 881. A cue may help individual probes even with similar overall accuracy.

![phasecoder_full_split_comparison](../figures/phasecoder_full_split_comparison.png)

Frozen-protocol identity diagnostic on every eligible NOTSOFAR development and test meeting, using one complete seven-channel device per meeting. No classifier or threshold was fitted to these test predictions. Each meeting still provides oracle first-half solo-speaker enrollment; this is not blind speaker discovery or original localization accuracy. All descriptors share the same retained 250 ms snippets and provisional official nominal geometry. Bars show pooled accuracy; whiskers are 95% meeting-cluster bootstrap intervals (2,000 replicates). Dashed lines mark the fraction of probes whose target identity has an enrollment prototype: the closed-set classifier cannot identify the rest. Test meetings are disjoint from development meetings. Counts, per-meeting results and supplemental enrolled-only scores are preserved.

In a distinct LibriCSS processing experiment, fixed two-, four- and seven-channel configurations recovered 17, 124 and 150 of 301 initial turn misses; they damaged 2,672, 50 and 7 previously covered turns, respectively. These values depend on the particular subsets and statistical spatial processor. They do not isolate physical source angle. The identity probe uses oracle solo enrollment; local arrays lack verified per-target direction, so no DOA-error or angular-separation trend was estimated.

| Method limitation | System design hypothesis |
| --- | --- |
| A fixed single descriptor discards instances resolved only by the other descriptor. An oracle union requires knowledge of the correct identity. | Test a held-out cue-agreement signal for routing or verification and charge its extraction cost. |

## Model complementarity and identity alignment

Research question. How much action complementarity survives without ground-truth identity reassignment?

Observation 3. For the same 301 initially missed LibriCSS turns, re-matching every action to the reference gave an oracle union of 159 and best fixed coverage of 150. Matching actions to the initial predicted identities gave 150 versus 150. The second rule has no way to introduce a new speaker. An apparent scheduling gain can depend on ground-truth identity assignment.

![libricss_joint_activity_heatmap](../figures/libricss_joint_activity_heatmap.png)

Held-out LibriCSS reference utterances with less than 5% initial matched speaker activity. A colored cell indicates at least 50% matched coverage from the indicated output. Rows include two spatial component paths and three locally trained EEND-TA objectives. Each TA system uses session-wide reference matching. This diagnostic measures speaker-activity coverage. The separately decoded raw-channel transcripts are supplied in the source data.

On 80 NOTSOFAR meetings, fixed initial identities still allowed a union of 780 versus 719 for the best single action, for 10,268 misses. This is a 0.59-point recall gap (meeting 95% interval 0.40–0.83). The increment measures conditional headroom. Optimum action choices use reference turns after inference.

| Method limitation | System design hypothesis |
| --- | --- |
| An output restricted to the original predicted identities has no explicit enrollment path for a new speaker. | Test new-ID insertion separately from reprocessing of existing identities, accounting for duplicate IDs. |

## Costs and the size of the oracle gap

Research question. Can timing and channel choice improve recovery under the same compute ceiling?

Observation 4. At the same half-budget ceiling, inspect the actual additional measured time, recovered turns and damage together. The oracle knows the outcomes and costs. The fixed-channel oracle can choose recording times, while keeping the channel subset fixed.

| Policy | Additional time (s) | Recovered / 301 | Damaged |
| --- | --- | --- | --- |
| Chronological, 7 ch | 1,497.7 | 34 | 7 |
| Low-margin, 7 ch | 1,484.2 | 100 | 0 |
| Oracle times, 7 ch | 1,515.2 | 129 | 0 |
| Oracle times and subset | 1,515.4 | 137 | 8 |
| Oracle, zero observed damage | 1,499.7 | 134 | 0 |

![estimated_spatial_channel_pareto](../figures/estimated_spatial_channel_pareto.png)

Empirical non-dominance of actually evaluated policies, plotted against actual charged successful work rather than the budget limit. The two-dimensional frontier minimizes cost and maximizes recovered activity; it does not constrain damage. Step lines connect retained measured choices and do not imply fractional recording actions. Oracle and non-oracle frontiers are kept separate. These are frontiers of the evaluated policy/grid choices, not an enumeration of every feasible schedule. Right: the same non-oracle choices show recovery versus utterances whose previously >=50% coverage falls below 50%, colored by actual cost. The damage axis is linear from 0 to 10 and logarithmic above 10, retaining the large two-channel damage without hiding small losses. Repeated seeded choices are not independent population samples. Coarse activity damage is not acoustic false recovery, word error, or a safety certificate.

Changing the subset under optimal timing adds eight recoveries at this budget. At full budget the recording action oracle and turn union each cover 150 turns. The ceiling charges measured successful processing and selection; failed attempts, complete pipeline FLOPs and acquisition latency were unavailable. Absolute times are hardware- and implementation-dependent.

| Method limitation | System design hypothesis |
| --- | --- |
| An always-on fixed strategy spends computation on meetings with little marginal recovery. | Start with a low-margin fixed-channel policy; require an adaptive channel scheduler to outperform it at equal charged time and damage. |

## False recovery and damage risk

Research question. What happens to previously correct output when additional activity is recovered?

Observation 5. Applying the best fixed NOTSOFAR action recovered 719 of 10,268 initial misses but lost coverage of 1,390 of 8,040 initially covered turns. The action uses the second real array. Aggregate new detections alone would hide these losses.

![local_closeout/notsofar_oracle_audit](../figures/local_closeout/notsofar_oracle_audit.png)

Matched NOTSOFAR test turns across 80 meetings and two arrays per meeting. Left, each initially missed turn enters exactly one nonempty success pattern. P, R and N denote Plaza NSD, Rockfall SC and Rockfall NSD. Of 10,268 initial misses, 780 reached 50% coverage of the reference speaker with at least one action. Right, positive counts are recoveries from below 5% to at least 50%; negative counts are previously covered turns falling below 50%, among 8,040 initially covered turns. The baseline and speaker association are anchored to Plaza SC throughout. Counts use the frozen historical floating-point scoring rule.

| Action | Unique | Recovery | Damage | R minus D | Change in covered | False events |
| --- | --- | --- | --- | --- | --- | --- |
| plaza nsd | 43 | 114 | 67 | 47 | 241 | 3936 |
| rock sc | 18 | 606 | 1543 | -937 | -612 | 1595 |
| rock nsd | 74 | 719 | 1390 | -671 | -278 | 3296 |

All 19,331 unique turns share a baseline and speaker map. Of 780 recovered misses, 645 responded to multiple actions. The change in all covered turns includes transitions from the intermediate stratum. False events are newly added identity-activity intervals with zero time overlap for the assigned reference identity. They are counted in events, separately from reference turns. On exact integer time the oracle and best fixed action recover 781 and 721 turns. The headline uses the frozen floating-point decisions.

In a separate, two-device example of early MCA separation and re-recognition, 2,104 of 2,808 inserted words had a temporally overlapping identical token on another output stream. 79 insertions fell in reference silence at zero tolerance. These diagnostics can overlap. They prioritize inspection of duplication and timing; neither proves that a sound was generated or that no physical speech occurred.

| Method limitation | System design hypothesis |
| --- | --- |
| Recovery-only selection does not penalize lost identities, extra words or duplicated lexical output. | Test an acceptance rule that protects previously covered words and checks identity and cross-stream consistency. |

## Research implications and limitations

![notsofar_separated_word_risk_test_scores_first_pair](../figures/notsofar_separated_word_risk_test_scores_first_pair.png)

Unmatched recognized words on 2 NOTSOFAR device recording(s) from 1 meeting(s). Reference speaking intervals and the initial speaker assignment are held fixed. The left panel uses word midpoints outside all annotated turns, the middle panel uses midpoints with only other reference speakers active, and the right panel counts unmatched words temporally overlapping an identical token on another stream. Categories can overlap. The published source table also reports a 250 ms tolerance and unmapped words. These diagnostics do not establish acoustic hallucination or verbatim duplication.

Background. An activity model needs an identity inventory and evidence for each turn. A separator or a second microphone can expose evidence without supplying the identity needed to use it. Overlap alone was a poor indicator in the local TA case.

Evidence for a candidate-generation stage. On the paired challenge devices, 6,856 of 20,937 initial misses had no matching identity and another 5,149 had an identity but no selected window. These are utterance-device counts. A refinement module limited to those windows cannot recover omitted candidates through frame classification alone.

Design hypothesis. Test new-speaker proposal and identity verification before adding a more complex scheduler. Evaluate a second array or cue when support is weak, then require acoustic and identity agreement before replacing an existing turn. Compare against the low-margin fixed-channel policy at equal measured cost. Require the verification stage to preserve existing words and reduce insertions on speakers already covered.

Alternative explanations include local training-domain mismatch, enrollment availability, device geometry, uncalibrated thresholds and re-use of previously studied sessions. The LibriCSS count is fixed at eight and its six acoustic variants share parent sessions. MCoRec rosters may include silent participants. The WOLF audio supports spatial statistics but has no validated local speech-time references. Local DOA accuracy, acoustic artifact ground truth and calibrated deployment-time recovery precision remain unmeasured.
