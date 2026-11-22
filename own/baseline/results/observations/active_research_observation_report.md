# Research observations after baseline qualification

## Reliability of missed speech

On 129 NOTSOFAR test meetings, turns with less than 5% activity coverage irrespective of identity fell from 20,030 to 104 of 29,777 when only the development-calibrated activity threshold changed. Missed turns with the correct session identity fell from 26,231 to 11,570. The remaining false alarms and confusion constrain a detector based on raw activity alone.

![beyond_activity_review/activity_cases_01](../figures/beyond_activity_review/activity_cases_01.png)

Each panel shows a twelve-second excerpt from a different NOTSOFAR test meeting. The upper trace is the peak-normalized microphone-zero amplitude envelope. Colored lanes identify reference speakers within each meeting. Gray marks an unmatched output. Both prediction tracks use whole-meeting optimal speaker matching and the same trained weights and counting threshold. Only the activity threshold changes. Windows were selected by a fixed hash of the recording identifier before drawing the traces. All horizontal axes use recording time in seconds.

## Does a learned spatial representation supply information beyond an inter-channel phase cue?

Fixed first-half solo enrollment, same nominal seven-channel geometry, classifier and 12,778 probes from all 129 NOTSOFAR test meetings. IPD 53.21%, PhaseCoder 52.52%. PhaseCoder minus IPD was −0.69 points, with 95% CI −1.52 to +0.18. Only PhaseCoder was correct on 793 probes and only IPD on 881.

Individual disagreements coexist with similar pooled identification accuracy. Test a held-out cue-agreement signal for routing or verification and charge its extraction cost.

This is a closed-set identity diagnostic. The microphone geometry is nominal and the local recordings lack physical source angles. No causal separation benefit in dB is established.

## How much action complementarity survives without ground-truth identity reassignment?

Apply the same actions on the same initial misses. Contrast independently rematched and fixed predicted speaker IDs. The oracle sees ground truth after inference. On 301 LibriCSS misses, independent assignment gave 159 recoveries versus 150 best fixed. Fixed-ID alignment gave 150 versus 150. On 10,268 NOTSOFAR misses the fixed-ID comparison gave 780 versus 719. In 80 NOTSOFAR test meetings the excess was 61/10,268 or 0.59 percentage points (95% paired meeting interval 0.40 to 0.83). The three actions uniquely recovered 43, 18 and 74 misses; 645 turns responded to multiple actions.

Part of the apparent gain can come from reassigning identities. Residual action complementarity varied by dataset. Test new-ID insertion separately from reprocessing of existing identities, accounting for duplicate IDs.

Full-recording association looks into future audio; these estimates measure offline activity coverage. The methods do not share identical training data. The three NOTSOFAR actions combine physical arrays and initializer refinements. All per-turn oracle decisions see the answer. Integer timestamps give 781 versus 721 at the coverage boundaries.

## Can timing and channel choice improve recovery under the same compute ceiling?

Use the same 54 LibriCSS recordings, three fixed subsets and measured processing costs. Compare record selection and subset selection under a common seconds budget. At a 1,522 s ceiling, low-margin seven-channel selection recovered 100 turns; optimal timing at fixed seven channels recovered 129, and joint oracle timing/subset choice recovered 137. The zero-observed-damage oracle recovered 134.

At this budget, timing accounts for more of the observed headroom than the final choice among the tested subsets. Start with a low-margin fixed-channel policy; require an adaptive channel scheduler to outperform it at equal charged time and damage.

Upper bounds know actual costs and outcomes. Failed-attempt cost, complete end-to-end FLOPs and isolation from all system load are unavailable.

## Damage-aware recovery

The 80-meeting cohort used 19,331 turns and 160 array recordings. Across the three fixed actions, the reference-informed union recovered 780 severe misses versus 719 for the strongest fixed action, which damaged 1,390 previously covered turns. This compares devices and diarization stages. The source matrix uses SC and NSD activity.

![local_closeout/notsofar_oracle_audit](../figures/local_closeout/notsofar_oracle_audit.png)

Matched NOTSOFAR test turns across 80 meetings and two arrays per meeting. Left, each initially missed turn enters exactly one nonempty success pattern. P, R and N denote Plaza NSD, Rockfall SC and Rockfall NSD. Of 10,268 initial misses, 780 reached 50% coverage of the reference speaker with at least one action. Right, positive counts are recoveries from below 5% to at least 50%; negative counts are previously covered turns falling below 50%, among 8,040 initially covered turns. The baseline and speaker association are anchored to Plaza SC throughout. Counts use the frozen historical floating-point scoring rule.

Penalizing lost coverage and redundant output is the strongest design motivation. Selective reprocessing of missed speakers is a second candidate. Scheduling spatial descriptors is a third candidate. Existing oracle results establish headroom; a held-out, inference-time policy needs its own measured costs, error rates and damage.

Correction of the local four-stream branch produced the following native diagnostic. Passed the controlled single-, two- and four-target tests. After repair, mean fixed-target SI-SDR 3.68 dB versus -5.52 dB before repair and raw -5.51 dB on 6 validation scenes and 36 targets. On four full continuous outputs tcpWER is 144.93% with 1,833 insertions and cpWER is 143.12%. Matched raw tcpWER 47.17%. Historical failed separated tcpWER 230.05% is retained as a fault diagnosis. All comparisons cover one previously examined meeting. With the DCF-DS RTTM export and identical estimated segments (228 clips), tcpWER is 26.00% on separated audio and 38.64% on the matched microphone. In the frozen independent meeting MTG_32264 (207 estimated clips, 1591 words), raw tcpWER is 49.03% and separated tcpWER is 36.27%. A poor reconstructed model does not establish a limitation of the paper.

Net gain from severe recoveries minus damage for the best fixed action was -671 turns. Obtaining 61 additional oracle recoveries alone gives no deployable policy for protecting previously correct output.

The earlier duplicate-word example is historical, from a separate, weak three-stream separator. Attribution of general damage to a separation method requires a qualified separator. All 972 local windows were replayed. Every pair of local output spectra differed. See the recorded window replay by physical device in mca_lineage/separated_audio.json.
