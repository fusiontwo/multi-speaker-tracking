# Research Observation Report: Evidence, Hypotheses and Limits

Development pilots and a frozen held-out identity diagnostic, 20 November 2026. **The seven-baseline research objective is not complete.** This report distinguishes observations about the executed diagnostic/pilot from hypotheses about future full systems. A favorable narrative is not assumed; small oracle gaps and measured degradation are retained.

## 1. Experimental setup / dataset characteristics

The dataset audit and read-only adapters are documented in docs/datasets.md. Annotation-derived records: 90,922. The executed spatial probe uses 803 second-half development utterances with first-half oracle enrollment; the ArrayDPS cohort uses ten complete two-utterance overlap segments and one independent LibriCSS parent session. The separate PhaseCoder identity diagnostic covers all eligible36dev/129testmeetings, with4,638/12,778probes and explicit within-session oracle enrollment; original-task test benchmarking remains incomplete. Session/parent clustering, nullable unavailable metadata and exact raw paths are retained. Different tasks are never pooled into a ranking.

![dataset_characteristics](../figures/dataset_characteristics.png)

Empirical distributions of lexical utterance duration and overlap in the locally available development annotations. UEM governs scored overlap. These distributions describe annotation units, which differ across corpora; they are not speaker-miss measurements. All examples are real, and no model output is inferred.

## 2. Baseline reproduction results

| Baseline | Current evidence | Missing reproduction work |
| --- | --- | --- |
| Beyond DER | Full EEND-TA/EDA architecture, trainer, loss/optimizer tests | Original pretrained weights/corpora and training; exact unreported details; trained evaluation |
| MCA-DCF-DS | Estimated SC on all60LibriCSS recordings; estimated spatial refinement on2dev; NSD/MC component checks | Independent RTM NSD, exact MC config/weights; NOTSOFAR initialization, full SI-SSD/adaptation/KD |
| SpatialNet | Official architecture CPU/CUDA smoke | Task-matched trained checkpoint and original training |
| PATSE | Official TIGER weights executed; Conv2D MCFF and spatial/FiLM/loss components | Complete spatial encoder/one-target decoder specification, PATSE weights, DOA |
| PhaseCoder | Official JAX weights; frozen identity diagnostic on dev36/test129 meetings (4,638/12,778 probes) | Calibrated geometry and original localization reference labels |
| ArrayDPS | Original prior; four400-step conditions on ten segments and matched ASR | Original benchmark and continuous-input full-dataset evaluation |
| RAISE | Real Qwen DIRECT on original MMAR fixture; full backend adapters | Original prompts; gated generator/extractor weights, router API; full benchmarks |

Full per-paper equation maps are in docs/specs. ArrayDPS numerical inference and PhaseCoder pretrained inference and the nominal-geometry probe are executable. Full EEND reconstruction and original NSD/spatial-module tests are software evidence, not trained target-model performance. RAISE DIRECT has one original QA fixture, not a benchmark result. Superseded ArrayDPS configuration results are archived, not silently deleted or selectively reported.

## 3. Failure characterization

The cited estimated SC initializer is now evaluated on all 60 LibriCSS recordings, and two development recordings also have estimated-prior spatial refinement. Observations 13 and 14 report actual speaker and utterance misses, automatic counts, activity recovery and false-alarm risk with their scope limits. These results are distinct from the earlier oracle-conditioned NSD diagnostic. Full trained target-system evaluation remains incomplete; findings for this initializer cannot be assigned to all seven baselines.

## 4. Spatial feature effectiveness

![spatial_feature_diagnostic](../figures/spatial_feature_diagnostic.png)

Development-only, oracle-enrolled target-identity probe; this is not a trained-baseline ablation. Enrollment uses solo speech in the first half, and probes use at most two seconds of second-half utterances. Unknown speakers count as incorrect. Bars use seven channels except reference-channel magnitude. Error bars are 95% session-cluster bootstrap intervals (2,000 resamples); LibriCSS has one parent session, so its interval is not estimable. Features and classifier are defined in configs/spatial_probe.json.

![overlap_identity_diagnostic](../figures/overlap_identity_diagnostic.png)

Target-identity error by ground-truth whole-utterance overlap, using the same development-only oracle-enrollment probe. Probe audio is truncated to at most two seconds, so whole-utterance overlap is an imperfect exposure measure. This metric is neither DER nor missed-speaker rate. Bin sizes and cluster confidence intervals are retained in the CSV; lines only guide the eye and imply no causal relationship.

![phasecoder_nominal_geometry_probe](../figures/phasecoder_nominal_geometry_probe.png)

Controlled spatial-feature diagnostic on 539 held-out-half utterances from 6 NOTSOFAR development sessions. All descriptors use identical seven-channel samples retained as complete 250 ms snippets (at most 2 s per utterance). PhaseCoder uses the unchanged official checkpoint and published nominal NOTSOFAR microphone coordinates; the source geometry retains an unresolved TODO. Its 256-dimensional snippet embeddings are mean-pooled and classified against first-half solo-speech speaker prototypes. Left: pooled accuracy and 95% session-bootstrap intervals (2000 replicates, 6 clusters). Right: paired session accuracies. This is an oracle-enrollment identity probe, not localization accuracy or a trained diarizer ablation. No source DOA is fabricated.

The learned-feature comparison uses 539 common NOTSOFAR probes and exactly matched 250 ms snippet input extent. Its feature values differ from the earlier probe because that earlier one retained fractional final snippets. Nominal official geometry is explicitly provisional; location labels remain absent.

The protocol was subsequently frozen and expanded to all eligible36development/129testmeetings. Test PhaseCoder 6711/12778 (52.52%), IPD 6799/12778 (53.21%). Paired difference -0.689 points, 95% meeting-cluster interval [-1.518, 0.180]. Phase-only 793, IPD-only 881, both 5918; oracle union 7592/12778 (59.41%). Enrollment coverage is65.50% on dev and74.78% on test; scores cannot be attributed solely to spatial features. No source-location labels are available.

![phasecoder_full_split_comparison](../figures/phasecoder_full_split_comparison.png)

Frozen-protocol identity diagnostic on every eligible NOTSOFAR development and test meeting, using one complete seven-channel device per meeting. No classifier or threshold was fitted to these test predictions. Each meeting still provides oracle first-half solo-speaker enrollment; this is not blind speaker discovery or original localization accuracy. All descriptors share the same retained 250 ms snippets and provisional official nominal geometry. Bars show pooled accuracy; whiskers are 95% meeting-cluster bootstrap intervals (2,000 replicates). Dashed lines mark the fraction of probes whose target identity has an enrollment prototype: the closed-set classifier cannot identify the rest. Test meetings are disjoint from development meetings. Counts, per-meeting results and supplemental enrolled-only scores are preserved.

![phasecoder_full_overlap](../figures/phasecoder_full_overlap.png)

Identity error under the unchanged oracle-enrollment protocol, stratified by the original prespecified overlap bins. The exposure is overlap in the at-most-two-second candidate probe before discarding its final partial 250 ms snippet; exact sample support is saved. This is an association, not a causal effect or missed-speaker rate. All five descriptors use identical audio. Top: primary all-probe cohort. Bottom: supplemental post-hoc stratification restricted to targets with first-half enrollment; the underlying predictions are unchanged. Whiskers are 95% meeting-cluster bootstrap intervals; bin/meeting counts are in the source table. Lines guide the eye and do not fit a model.

![phasecoder_full_complementarity](../figures/phasecoder_full_complementarity.png)

Paired correctness of IPD and original PhaseCoder embeddings on the complete matched development/test cohorts. Left: both-correct, descriptor-unique and neither-correct outcomes; right: pooled accuracy difference with paired 95% meeting-cluster bootstrap intervals. The union is a GT-aware descriptor upper bound, not a deployable selector or separated-speech recovery oracle. Oracle enrollment and provisional nominal geometry apply to every result.

## 5. Model complementarity / recovery oracle

![feature_success_heatmap](../figures/feature_success_heatmap.png)

Measured per-utterance target-identity success for four simple descriptors, not four baseline models. All probe utterances appear in fixed lexicographic order. Blue denotes a correct label; gray includes unenrolled speakers. The associated table reports feature complementarity and an evaluation-label oracle; neither is a missed-utterance recovery result.

This first matrix concerns feature descriptors, not separation models. A separate 20-utterance matrix now compares actual ArrayDPS and oracle cACGMM–MVDR2/4 / 7-channel actions. It uses a timed exact-phrase transcription proxy on oracle segments; GT activity additionally conditions MVDR. Its unrestricted union recovers 10 new phrases, exactly the best fixed 4-channel count. This does not establish seven-model speaker recovery.

![recovery_pilot_success_matrix](../figures/recovery_pilot_success_matrix.png)

Measured timed lexical success for 20 reference utterances in ten prespecified LibriCSS development segments. A full normalized reference phrase must occur in an ASR stream with both endpoints within 0.5 s of the reference. This is a transcription proxy, not session speaker detection. All separator actions use oracle boundaries/count; MVDR additionally uses GT activity to initialize cACGMM. Blue cells do not certify absence of extra words or acoustic artifacts. One independent parent session; no population confidence interval.

![recovery_pilot_complementarity](../figures/recovery_pilot_complementarity.png)

Unique and shared timed lexical recoveries among the measured actions, relative to raw-channel ASR. The union is an analysis-only per-utterance upper bound and may require more than one action on a segment. MVDR uses additional oracle activity; bars are not a fair ranking of learned systems. Counts come from 20 utterances in one independent parent session.

## 6. Compute–recovery trade-off

![channel_subset_diagnostic](../figures/channel_subset_diagnostic.png)

IPD target-identity accuracy for every tested subset containing channel 0: six pairs, twenty four-channel subsets, and the full seven-channel array. Each dot is a measured subset and the horizontal tick is its median. No eight-channel condition is synthesized. These are within-session development probes with oracle enrollment; they do not establish a deployable channel-selection policy.

![arraydps_compute_pilot](../figures/arraydps_compute_pilot.png)

Measured warm processing cost and CUDA allocation for the same ten ArrayDPS pilot segments on one RTX5080. ASR runs on CPU with four threads. CUDA timing is synchronized and peak allocation reset per trial. Cold model loads, GT-based candidate selection, scoring and disk writes are not included; this figure must not be labeled an end-to-end recovery-scheduler benchmark. FLOPs are unmeasured.

The feature probe shows only small aggregate channel-subset headroom. Separately, 40 measured recovery actions allow a restricted warm-processing budget analysis. At 30 s, best fixed prefix/fixed-action oracle scheduling/dynamic oracle recover 4/9/10 new timed phrases. A single fixed action with oracle trigger selection captures most of the gap; unlimited action choice adds zero recoveries. Real candidate detection is missing, so no end-to-end scheduler claim follows.

![recovery_pilot_compute_damage](../figures/recovery_pilot_compute_damage.png)

Exploratory development budget and damage analysis. Left: the exact multiple-choice integer-program oracle chooses at most one measured action per two-utterance segment; model selection for the best fixed curve is post hoc. The fixed-action oracle schedule also selects segments with GT, separating the value of selective reprocessing from changing actions. Action costs include separation and ASR, with measured channel-quality overhead charged to its policy. Baseline ASR is shared and reported separately; realistic candidate detection is unavailable, so this is not end-to-end scheduler latency. Right: newly satisfied versus lost timed-phrase criteria, not verified acoustic false recovery. Only budgets up to 120 s are displayed; full data retain larger budgets. One independent parent session.

## 7. False recovery / damage risk

![arraydps_asr_paired](../figures/arraydps_asr_paired.png)

Paired ASR errors on ten prespecified two-utterance LibriCSS development segments. The official trained ArrayDPS prior runs 400 steps with effective released-code settings, oracle source count two and oracle segment boundaries. Both conditions use the same Whisper-large-v3-turbo CPU-int8 decoder. cpWER enforces speaker-stream consistency; supplemental ORC-WER permits reference utterance combination. Values above 100% are possible through insertions and are not clipped. Points above the diagonal indicate harm. All segments come from parent session0, so no independent-session confidence interval is available.

Corrected ArrayDPS cpWER worsens in 10/10 cases and improves in 0/10 under the stated pilot. This is a measured downstream transcription result, not a definitive mechanism diagnosis. Acoustic hallucination, duplication and word damage need alignment/listening or validated annotation. Consistency of summed outputs with the mixture is insufficient to certify correct separation.

The follow-up sensitivity experiment retains the original outputs and adds two explicitly qualified recipe conditions on the same fixed development cohort. Raw channel0 cpWER 74.56%, ORC-WER 26.32%, new/lost timed phrases 0/0; Released code cpWER 108.33%, ORC-WER 106.14%, new/lost timed phrases 0/5; Paper parameters cpWER 125.00%, ORC-WER 125.00%, new/lost timed phrases 0/5; Qualified C.2 cpWER 72.37%, ORC-WER 71.49%, new/lost timed phrases 0/3. None of the conditions uses GT result-based sampling retries.

![arraydps_recipe_sensitivity](../figures/arraydps_recipe_sensitivity.png)

ASR sensitivity on ten frozen LibriCSS development segments (20 utterances, one parent session). Top: paired per-segment errors, including the907.7% insertion-heavy outlier without clipping. Bottom: pooled word-error counts divided by total reference words, on a separate labeled scale. The original EMA prior and400steps are shared. Paper params changes four settings; qualified C.2 also changes guidance and explicitly resolves paper ambiguities. These are not original-benchmark reproductions. Raw transcripts match across runs. No independent-session confidence interval is available.

Expanded action matrix: 140 records, union new 10, best fixed new 10, unrestricted gap 0. Fifty frozen random-policy seeds describe algorithmic variability, without inventing independent-session confidence intervals.

![recipe_recovery_success_matrix](../figures/recipe_recovery_success_matrix.png)

Expanded development-only timed-phrase success matrix. Correct means the full normalized GT phrase appears in one ASR stream with both endpoints within 0.5 seconds. Three rows are recipes of the same ArrayDPS model, not distinct baseline architectures. Oracle MVDR2/4/7 additionally uses GT activity and is not a fair trained-model ranking. Speaker discovery, session identity, acoustic hallucinations and generalization are not evaluated.

![recipe_recovery_compute_damage](../figures/recipe_recovery_compute_damage.png)

Restricted oracle analysis after adding two ArrayDPS recipe conditions to the existing actions. Every action costs one complete two-utterance segment, including measured preprocessing/separation and CPU ASR. Fixed-prefix envelopes and fixed-action oracle triggers distinguish processing selection from action choice. The dynamic oracle is an exact multiple-choice budget optimization with a second minimum-cost solve. Curves display budgets up to80s; the CSV retains all budgets. Shared raw ASR, realistic candidate detection, cold loads and scoring are outside the additional cost. This is not a deployable scheduler or acoustic-artifact risk estimate.

![recipe_policy_comparison](../figures/recipe_policy_comparison.png)

Six restricted policy comparisons on actual measured actions. Full-channel/confidence use the fixed seven-channel oracle MVDR action. Channel quality chooses among2/4/7-channel MVDR using raw inverse spectral flatness and charges its measured feature overhead. Random chooses a random order and one action per segment, using50prespecified seeds; shading is the5th–95th percentile across those policy seeds, NOT a population confidence interval. The best fixed prefix is post-hoc and the dynamic oracle uses GT. Each condition shares the same raw ASR cost, reported separately. Oracle candidate segmentation and activity prevent deployment or seven-model claims.

The separate follow-up changes only the guidance normalization expression while retaining the released shared clipping attenuation and all other sampler rules. control cpWER 125.00%, ORC-WER 125.00%, new/lost timed phrases 0/5, warm RTF 8.716; independent cpWER 134.21%, ORC-WER 134.21%, new/lost timed phrases 0/5, warm RTF 9.737. Paired cpWER improves/worsens/ties on 2/7/1 segments. The hypothesis was chosen after development outcomes; no held-out validation or complete paper reproduction is implied.

![arraydps_guidance_ablation](../figures/arraydps_guidance_ablation.png)

Controlled normalization ablation on the same ten development segments (20 utterances; 228 words; one parent session). Top: pooled errors. Bottom: paired independent-minus-shared differences; negative values favor independent normalization. Both conditions use the four paper hyperparameters with the released sampler, original prior, 400 steps and one seed/trial. The intervention independently normalizes the array/reference gradients and applies the reference weight outside normalization. The original shared coordinatewise clipping attenuation, epsilon, SNR gate, IVA scaling, filter branch and Heun indices remain. This post-result development hypothesis is neither a held-out confirmation nor the full C.2 profile. All cases, including outliers, are retained; no one-session population interval is invented.

## 8. Key observations within the executed scope

### Observation 1 — Spatial identity cues remain useful but degrade under overlap (diagnostic)

**Research Question:** Does a fixed simple spatial descriptor retain target identity as overlap grows?

**Experimental Setup:** Same temporal oracle enrollment and cosine-prototype classifier; fixed full-array features; second-half probes; whole-utterance overlap bins.

**Quantitative Evidence:** NOTSOFAR IPD accuracy is 53.99% versus magnitude 32.65% (539 probes); IPD error is 23.60% for zero overlap (n=89) and 56.30% above .5 overlap (n=357). LibriCSS IPD error is 5.22% at zero overlap (n=134) and 46.67% above .5 (n=90).

**Supporting Figure / Table:** spatial_feature_diagnostic; overlap_identity_diagnostic; matching CSVs.

**Interpretation:** Spatial descriptors contain identity-related information in these sessions, but a single pooled descriptor does not resolve all overlapping sources.

**Why Existing Methods Are Insufficient:** The tested descriptor/prototype method is limited; no conclusion about the insufficiency of trained PhaseCoder, SpatialNet or the seven complete systems follows.

**Implication for New System Design:** Hypothesis: evaluate overlap-conditioned spatial confidence and multi-source representations after obtaining trained baseline outputs.

**Limitations / Alternative Explanations:** Oracle labels, within-session enrollment, heterogeneous annotation units, unknown-speaker errors, first-two-second audio versus whole-utterance overlap, possible motion/voice-quality confounds, only one independent LibriCSS cluster. The relation is not causal.

### Observation 2 — Feature-oracle gains depend strongly on the corpus (diagnostic)

**Research Question:** Are the errors of simple features complementary enough to motivate selection experiments?

**Experimental Setup:** Same four descriptor predictions on every probe; oracle is correct if any descriptor is correct, using evaluation labels only.

**Quantitative Evidence:** NOTSOFAR: best fixed IPD 291/539 (53.99%); any-feature oracle 352/539 (65.31%), gap 61 utterances/11.32 percentage points. LibriCSS: best fixed ILD 210/264 (79.55%); oracle 214/264 (81.06%), gap 4/1.52 points.

**Supporting Figure / Table:** feature_success_heatmap and feature_success_matrix_{dataset}.csv.

**Interpretation:** The probe exposes complementary errors on NOTSOFAR, while aggregate headroom is small on LibriCSS. Both outcomes must be retained.

**Why Existing Methods Are Insufficient:** A fixed descriptor leaves measurable headroom in one diagnostic; this does not show that the best trained model leaves recoverable speech.

**Implication for New System Design:** Hypothesis: test whether inference-time cues predict complementary recovery outcomes; stop pursuing complex scheduling if held-out model-action oracle gaps are similarly small.

**Limitations / Alternative Explanations:** Oracle uses GT and has no compute constraint; descriptors differ in dimension/pooling, no causal attribution to spatial geometry, no deployment policy, no multi-model recovery evidence.

### Observation 3 — This probe shows little aggregate gain from selecting four channels

**Research Question:** Does using all available channels substantially hurt the tested representation?

**Experimental Setup:** All six channel 0 pairs, twenty channel 0 four-channel subsets and full seven channels; identical classifier/probes.

**Quantitative Evidence:** libricss: best four 79.17%, full seven 78.03%, difference 1.14 points; notsofar: best four 54.36%, full seven 53.99%, difference 0.37 points.

**Supporting Figure / Table:** channel_subset_diagnostic.csv and figure.

**Interpretation:** There is no large aggregate advantage for post-hoc best-four selection in this probe, despite variability among pairs.

**Why Existing Methods Are Insufficient:** No evidence here establishes a material full-channel deficiency in trained systems. A negative or small result constrains, rather than supports, a novelty claim.

**Implication for New System Design:** Prefer a simple fixed/full-channel policy unless matched held-out recovery gains and actual cost savings justify dynamic selection.

**Limitations / Alternative Explanations:** Best subset is chosen retrospectively from twenty candidates; no adjusted selection uncertainty, no learned-model retraining, uncalibrated nominal geometry for NOTSOFAR, no FLOP-based fairness.

### Observation 4 — Added separation does not guarantee downstream ASR improvement (restricted pilot)

**Research Question:** What happens when the actual released ArrayDPS sampler is added before the same ASR backend?

**Experimental Setup:** Ten fixed two-utterance development overlap segments; same three microphones; oracle segmentation/count 2; one trial; exact effective released-code recipe, 400 steps.

**Quantitative Evidence:** Raw cpWER 74.56%, ArrayDPS cpWER 108.33%; raw ORC-WER 26.32%, ArrayDPS ORC-WER 106.14%. cpWER improves/worsens/ties on 0/10/0 cases. Warm ArrayDPS+ASR processing RTF 8.31.

**Supporting Figure / Table:** arraydps_asr_paired, arraydps_compute_pilot, arraydps_paired.csv, all raw hypotheses/waveforms.

**Interpretation:** Additional compute is not sufficient evidence for useful recovery in this tested setup. The measured result must be reported even if unfavorable.

**Why Existing Methods Are Insufficient:** This only characterizes this checkpoint, released-code recipe, ASR backend and short local cohort. It does not invalidate the original paper or prove all existing separation methods fail.

**Implication for New System Design:** Hypothesis: a verification stage should compare original and processed evidence and preserve a bypass option; establish its benefit on a larger matched candidate/action cohort before system design.

**Limitations / Alternative Explanations:** One independent parent session, only ten short segments, single seed/trial, original-paper/code parameter discrepancies, out-of-domain low-level recordings, no aligned source-quality metric, raw cpWER has a single-stream constraint, artifacts not adjudicated.

### Observation 5 — No unrestricted action-complementarity gain in this lexical pilot

**Research Question:** Do other actions recover reference phrases missed by the strongest fixed action?

**Experimental Setup:** Twenty references in ten development oracle overlap segments; raw/ArrayDPS and GT-initialized cACGMM–MVDR2/4 / 7-channels; exact normalized phrase and 0.5 s endpoint tolerance.

**Quantitative Evidence:** Raw correct 5/20. Among 15 baseline failures, new recoveries are 0/5/10/9 for ArrayDPS/2ch/4ch/7ch. Union 10, best fixed 10, oracle gap 0; one phrase unique to 4 ch.

**Supporting Figure / Table:** recovery_pilot_success_matrix, recovery_pilot_complementarity; pilot_timed_phrase_records.jsonl.

**Interpretation:** For these candidates, adding the other actions to 4 channel MVDR does not enlarge the recovered set. Lower 7-channel cpWER and lower 4-channel timed-phrase failure reflect different metrics, not contradictory arithmetic.

**Why Existing Methods Are Insufficient:** No broad existing-method insufficiency is established. The result argues against claiming model diversity alone as a motivation on this cohort.

**Implication for New System Design:** Require a replicated held-out nonzero oracle gap before designing a complex per-utterance model selector.

**Limitations / Alternative Explanations:** One parent session; MVDR receives extra GT activity; no speaker tracking; exact phrase proxy can fail for timing alone; not a fair ranking of seven trained systems.

### Observation 6 — Oracle trigger selection accounts for most of the limited-budget gap

**Research Question:** Does dynamic action selection add value beyond selecting when to use one fixed action?

**Experimental Setup:** One action per segment; measured warm separation+ASR costs; fixed ordered prefixes and exact two-stage MILP oracles; no GT used in confidence/channel-quality features.

**Quantitative Evidence:** At 30 s, best fixed prefix 4/15, fixed-action oracle schedule 9/15, dynamic oracle 10/15; zero-phrase-damage oracle 10/15. At 40 s fixed-action scheduling also reaches 10/15. Unlimited action-choice gap 0.

**Supporting Figure / Table:** recovery_pilot_compute_damage; pilot_budget_results.jsonl and pilot_segment_actions.jsonl.

**Interpretation:** The large prefix-versus-oracle gap mostly reflects which segments are revisited; changing actions contributes only one extra phrase at the 30 s sampled budget.

**Why Existing Methods Are Insufficient:** A fixed chronological policy wastes part of this restricted budget. This is not evidence that an implementable dynamic scheduler can reproduce the oracle, or that model switching is necessary.

**Implication for New System Design:** First test a cheap reliable trigger with a strong fixed action; justify action selection only after its separate benefit exceeds feature/detector overhead.

**Limitations / Alternative Explanations:** GT candidates and activity; baseline ASR 21.370 s shared; detector/cold-start costs missing; no FLOPs; single random seed; exploration on dev only; no latency SLA or external validity.

### Observation 7 — Unconditional reprocessing can lose previously correct timed phrases

**Research Question:** Does satisfying more reference phrases preserve existing correct phrases?

**Experimental Setup:** Paired raw-versus-processed outputs on the same 20 references; no truth-based repair of ASR transcripts.

**Quantitative Evidence:** ArrayDPS newly recovers 0 and loses 5 previously correct phrases. MVDR 2/4/7 ch recovers 5/10/9 and each loses 1. A GT-selected no-damage segment oracle retains all 10 possible new recoveries within 30 s.

**Supporting Figure / Table:** recovery_pilot_compute_damage and the per-utterance success matrix.

**Interpretation:** The proxy exposes a measurable preservation risk and an oracle bypass opportunity; low aggregate WER alone does not certify preservation of every already-correct utterance.

**Why Existing Methods Are Insufficient:** These unconditional actions do not guarantee lexical preservation. There is no validated acoustic hallucination label or evidence that a practical verifier can identify harmful cases.

**Implication for New System Design:** Evaluate a bypass/verifier against both new correctness and damage; preserve original evidence. This remains a design hypothesis until held-out trigger/verifier tests exist.

**Limitations / Alternative Explanations:** Exact phrase/timing proxy, one development parent, differing oracle information; loss of a criterion is not proof of generated nonexistent speech or speaker-ID error.

### Observation 8 — Initial six-meeting development probe: limited learned-feature benefit

**Research Question:** Does the original pretrained PhaseCoder representation improve this particular oracle-enrolled speaker-identity diagnostic?

**Experimental Setup:** Six NOTSOFAR dev sessions, 539 second-half probes, first-half solo enrollment; identical 7-channel samples in complete 250 ms snippets; official nominal geometry with unresolved TODO; unchanged PhaseCoder checkpoint, mean pooling and cosine classification.

**Quantitative Evidence:** PhaseCoder 284/539 (52.69%), IPD 307/539 (56.96%). Paired session-bootstrap difference -4.27 points, 95% interval [-6.55, -1.94] with 6 clusters. Phase-only successes 21, IPD-only 44; two-feature oracle union 328/539 (60.85%).

**Supporting Figure / Table:** phasecoder_nominal_geometry_probe; phasecoder_probe/summary.json, probabilities/embeddings and exact sample-index records.

**Interpretation:** A learned localization representation is not automatically the strongest identity descriptor under this pooling/classifier and geometry assumption. Some instance-level complementarity exists despite its lower aggregate accuracy.

**Why Existing Methods Are Insufficient:** This is not proof of a deficiency in the original localization task. It does show that adding this representation without validating the downstream use is insufficient evidence of improvement.

**Implication for New System Design:** Treat representation choice and pooling as hypotheses to validate; measure the held-out value of complementary features before adding their cost to a selector.

**Limitations / Alternative Explanations:** Only 6 development clusters; source geometry TODO; oracle enrollment; no speaker-location GT; location-to-speaker identity is not one-to-one; pooling is a supplemental design choice; no trained classifier/ablation and no original localization score.

### Observation 9 — The initial aggregate gap is not established on the larger test cohort

**Research Question:** Does the original six-meeting comparison extend to new meetings under unchanged settings?

**Experimental Setup:** Frozen original classifier/features; every eligible36dev and129testmeeting,4,638/12,778probes; one7-channel device each. GT first-half solo enrollment remains explicit. 2,000 meeting-cluster bootstrap replicates.

**Quantitative Evidence:** Test PhaseCoder 6711/12778 (52.52%), IPD 6799/12778 (53.21%). Paired difference -0.689 points, 95% meeting-cluster interval [-1.518, 0.180]. Phase-only 793, IPD-only 881, both 5918; oracle union 7592/12778 (59.41%).

**Supporting Figure / Table:** phasecoder_full_split_comparison; phasecoder_full_complementarity; phasecoder_full_probe/summary.json and all per-meeting records.

**Interpretation:** The test interval includes zero; neither a directional difference nor equivalence is established. Instance-level complementary outcomes remain despite the small aggregate difference.

**Why Existing Methods Are Insufficient:** No insufficiency of either original model is proved. A six-meeting development comparison alone is inadequate evidence for a general feature ranking.

**Implication for New System Design:** Validate downstream pooling/classification on new meetings; a descriptor oracle can motivate a selective-feature hypothesis, but cannot establish recovered speech, a practical selector or its cost benefit.

**Limitations / Alternative Explanations:** Oracle enrollment, provisional geometry, no DOA labels, supplemental classifier. The union uses GT. Test outputs have now been analyzed and cannot serve as untouched data for future tuning.

### Observation 10 — Enrollment coverage materially limits the closed-set diagnostic

**Research Question:** How much of the all-probe error reflects unavailable target identities rather than the tested descriptor?

**Experimental Setup:** Post-hoc descriptive stratification of the same saved predictions; no new inference, thresholds or cohort substitution. An identity is enrolled only if first-half eligible solo speech exists.

**Quantitative Evidence:** Dev enrolled 3038/4638 (65.50%); test 9555/12778 (74.78%). All3,223 unenrolled test probes fail by construction. On the9,555 enrolled test probes, PhaseCoder 70.24%, IPD 71.16%; primary all-probe values are52.52% and53.21%.

**Supporting Figure / Table:** phasecoder_full_overlap; phasecoder_full_enrolled_only.csv; enrollment flags in every prediction row.

**Interpretation:** Primary accuracy conflates enrollment availability with representation/classifier error. The large conditional shift is a change of denominator, not an improvement to a model.

**Why Existing Methods Are Insufficient:** This closed-set diagnostic has no mechanism to create a missing identity. That limitation cannot be attributed to the seven original systems or called observed missed-speaker recovery.

**Implication for New System Design:** Separate candidate discovery, enrollment availability and conditional attribution when designing Experiment A; evaluate new-speaker insertion with a discovery-capable trained baseline.

**Limitations / Alternative Explanations:** Post-hoc descriptive analysis; target enrollment correlates with activity/overlap, so conditioning is not a causal control. Original-task localization and blind speaker counting remain unevaluated.

### Observation 11 — Downstream results must be tied to the executed reconstruction profile

**Research Question:** How sensitive is the original local ArrayDPS conclusion to paper-versus-code reconstruction choices?

**Experimental Setup:** Same ten frozen LibriCSS development segments,20references, original EMA prior,400steps, one trial/seed2026 and matched CPU ASR. Separate released-code, four-parameter and qualified C.2 profiles; ambiguous paper branches documented before the new inference.

**Quantitative Evidence:** Raw channel0 cpWER 74.56%, ORC-WER 26.32%, new/lost timed phrases 0/0; Released code cpWER 108.33%, ORC-WER 106.14%, new/lost timed phrases 0/5; Paper parameters cpWER 125.00%, ORC-WER 125.00%, new/lost timed phrases 0/5; Qualified C.2 cpWER 72.37%, ORC-WER 71.49%, new/lost timed phrases 0/3. Expanded action union/best fixed 10/10; unrestricted gap 0.

**Supporting Figure / Table:** arraydps_recipe_sensitivity; recipe_recovery_success_matrix; arraydps_recipe_comparison/summary.json; full waveforms/ASR logs.

**Interpretation:** The measurements bound conclusions to explicit execution profiles. Qualified C.2 slightly improves raw cpWER but worsens raw ORC-WER and newly satisfies no complete timed phrase. This paired sensitivity analysis does not reproduce SMS-WSJ results or establish which individual setting caused a difference.

**Why Existing Methods Are Insufficient:** A model name alone is insufficient experimental specification when the paper and released driver disagree. No broad claim that all separation methods fail follows.

**Implication for New System Design:** Carry configuration provenance into every recovery action; test bypass and damage controls on a larger task-matched held-out candidate set before motivating a scheduler.

**Limitations / Alternative Explanations:** One parent session, oracle boundaries/count, single sampling trial, simultaneous setting changes including removal of gradient clipping, unresolved printed ambiguities, retained FCP stabilizers, unequal GT conditioning for MVDR, and lexical proxy rather than adjudicated acoustic fidelity.

### Observation 12 — Independent normalization alone does not reproduce the C.2 gain

**Research Question:** Does changing only the normalization expression explain the entire three-recipe difference?

**Experimental Setup:** Post-result follow-up on the same ten frozen development segments. Four-parameter released sampler control versus independent array/reference normalization. Shared clipping attenuation, epsilon, SNR and step gates, IVA scaling, filter branch and Heun indices retained. One seed/trial and matched ASR.

**Quantitative Evidence:** control cpWER 125.00%, ORC-WER 125.00%, new/lost timed phrases 0/5, warm RTF 8.716; independent cpWER 134.21%, ORC-WER 134.21%, new/lost timed phrases 0/5, warm RTF 9.737. Paired cpWER improves/worsens/ties on 2/7/1 segments. All20references and228words remain; no independent-session confidence interval is estimable.

**Supporting Figure / Table:** arraydps_guidance_ablation; arraydps_guidance_comparison/summary.json; guidance_timed_phrase_records.jsonl.

**Interpretation:** Independent normalization alone increases pooled cpWER by9.21percentage points, with2improved/7worsened/1tied segments and no new complete timed phrase. It therefore does not reproduce the C.2 benefit under the retained sampler settings. This does not establish that shared normalization is universally better: other changes and their interactions remain unresolved.

**Why Existing Methods Are Insufficient:** An uncontrolled multi-change comparison cannot identify a failure mechanism. This control improves attribution but remains insufficient for claims about all speakers, rooms, samplers or full-system recovery.

**Implication for New System Design:** Track numerical guidance rules as part of action provenance and validate their downstream effect with matched inputs; preserve a bypass option and separate word error from complete utterance recovery.

**Limitations / Alternative Explanations:** Development hypothesis chosen after earlier outcomes, one parent session, one seed, oracle segmentation/count, trajectory-dependent gradients, no aligned source score or acoustic-artifact labels. Further independent data are required before claiming a general mechanism.

## Observation 13 — Short speech is disproportionately missed by the cited initializer

Research question: which speakers and utterances does the actual estimated-initialization component miss? Experimental setup: the archived ESPnet LibriCSS recipe referenced by DCF-DS, its specified Kaldi model 0012, original WebRTC VAD and NME clustering. All 6 development and 54 test recordings run on original channel 0 without reference activity or a supplied count. The selected archived commit is pinned; the paper did not identify its historical commit. This is the predecessor initializer, not full MCA-DCF-DS. Its settings were unchanged before test inference; earlier independent project experiments had already exposed these recordings.

Quantitative evidence: 4,479 test utterances and 432 speaker-recording instances across nine parent sessions. Pooled DER 18.63%,95% parent-bootstrap interval[17.40%,20.10%]; MI 13.30%,FA 1.29%,CF 4.04%. Count MAE0.352,exact35/54; inferred 7/8/9 speakers in 9/35/10 recordings. Exact-zero and recall <5% speaker misses both 9; utterance misses 301. CPU wall time325.705s including cache/process startup,RTF0.00995. All 60 real outputs independently agree with NIST speaker-time scoring within0.01s native printing precision.

All 9 missed speaker instances have less than 60 s speech:2/20 below 30 s and 7/119 at 30–60 s, versus 0/293 at 60 s or longer. Utterance misses occur in80/289 below 2 s (27.68%) and28/1425 at 5–10 s (1.96%). These durations describe the actual cohort; they are not learned decision thresholds. Supporting data: sc_initializer_sessions.csv,sc_initializer_duration_misses.csv,5,023complete dev/testutterance records,initial_clustering_analysis/summary.json.

![sc_initializer_overlap_count](../figures/sc_initializer_overlap_count.png)

Estimated-prior x-vector/NME spectral-clustering initializer on all 54 LibriCSS test recordings, nine parent sessions. Left: zero-collar, overlap-including DER components; vertical intervals show 95% parent-session bootstrap intervals for total DER (2,000 resamples). Each released condition has nine recordings; 0L and 0S denote long- and short-silence zero-overlap conditions. Right: inferred counts; every reference recording has eight speakers, so this corpus cannot establish degradation with increasing true speaker count. No reference activity or speaker count is supplied to inference. These are precursor component results, not trained MCA-DCF-DS results.

![sc_initializer_duration_misses](../figures/sc_initializer_duration_misses.png)

Failure distributions for the estimated-prior SC initializer on all LibriCSS test recordings. Speaker and utterance misses use mapped activity recall below 5%; exact-zero speaker misses are separately retained in the summary. Speaker speech duration is measured within each recording. Nonempty bins show sample counts and 95% bootstrap intervals resampling the nine parent sessions, not individual utterances. Blank bins are unobserved, not zero-error estimates. Single-output SC cannot represent simultaneous speech. Duration and overlap associations do not establish causation or failures of the full MCA system.

Interpretation / insufficiency: the cited single-track initializer has observed low-activity misses and cannot represent overlap by construction. Supplying only its discovered global IDs to later components cannot introduce a completely absent identity. Implication for system design: separately evaluate new-identity discovery and recovery of omitted utterances from already enrolled identities; a count estimate alone does not establish complete coverage. Limitations / alternatives: nine test parents, one model component,noncausal duration association,possible embedding/VAD/overlap confounding. All true counts are 8, so no true-count scaling claim is possible. These results do not establish that trained MCA,BeyondDER or SpatialNet fail similarly.

## Observation 14 — Estimated-prior spatial refinement recovers activity while adding false alarms

Research question: can spatial refinement recover actual initializer misses, and what harm accompanies it? Experimental setup: the predeclared 0L/OV40 development recordings, original 7 channels,estimated SC initialization,13 original WPE/cACGMM 90 s/45 s windows per recording,then literal author MATLAB VAD. This remains the cited predecessor VAD; it differs from MCA Eq. 10 frequency-mean thresholding and does not execute independent SI-SSD reclustering or adaptation/KD. No GT activity enters inference. Recovery uses the initial evaluation identity mapping frozen before refinement; independent optimal mappings are used only for conventional DER.

| Condition | DER before / after | Recovered initial miss | FA speaker seconds before / after | Additional wall time |
| --- | --- | --- | --- | --- |
| 0L | 7.33% / 5.96% | 0 / 0 | 12.784 / 2.496 | 117.113s |
| OV40 | 30.21% / 15.53% | 8 / 14 | 2.601 / 43.559 | 114.753s |

Quantitative evidence: OV40 recovers 8/14 initial misses under recall <5% before and >=50% after; 6 remain unrecovered. No initially >=50% utterance falls below50%, but false-alarm speaker-time grows 2.601→43.559 s. A zero count under this particular utterance-damage criterion therefore does not mean harmless output. The two stages retain the same optimal identity mapping in these recordings. Supporting data: 158 paired utterance records,full posterior artifacts,estimated_spatial_recovery_damage,and the actual waveform/STFT/GT/prediction timeline sc_qualitative_failure with its selection rule and raw arrays.

![estimated_spatial_recovery_damage](../figures/estimated_spatial_recovery_damage.png)

Estimated SC priors followed by the original author WPE/cACGMM and MATLAB VAD component on the predeclared 0L and OV40 development recordings. Left: zero-collar, overlap-including DER with independently optimal session-global mappings. Right: activity recovery and damage with the initial mapping frozen: recovered means initial mapped recall <5% and refined recall >=50%; damage means initial recall >=50% and refined recall <50%. These thresholds come from the existing evaluation protocol. No GT activity is supplied to inference; seven original channels are used for spatial refinement. Both recordings share one parent session, so no population confidence interval is shown. This is predecessor VAD, not MCA Eq.10, full SI-SSD, lexical recovery or acoustic-artifact validation.

Interpretation / insufficiency: activity recovery and excess detected speaker-time coexist. Aggregate DER improvement or a coarse utterance-retention check cannot establish safe recovery. Implication for new system design: test over-detection and identity/lexical consistency independently of coverage gain; this motivates verification as a hypothesis, not a completed verifier. Limitations / alternatives: two development conditions share one parent,so no population confidence interval is estimated; no ASR,source-quality or adjudicated acoustic-artifact measure; added cost includes GPU startup/posterior IO but not ASR,FLOPs or measured device-wide peak. Inherited speaker slots cannot create missing identities. No conclusion about model complementarity or scheduling follows from one spatial action.

Source audit,algorithm-to-code map,checkpoint hashes,version differences and executed commands: docs/sc_initializer.md. The full seven-model and full A–E objectives remain incomplete despite this completed component evaluation.

## 9. Research implications / potential novelty

Background: multi-speaker processing combines source discovery, attribution, separation and lexical recognition; their failures and required inputs differ. Executed observations: the simple spatial probe degrades under overlap, feature complementarity is corpus-dependent, aggregate channel-subset headroom is small, and separation can change ASR adversely. The restricted action pilot has zero unlimited complementarity gain, mostly trigger-selection headroom at limited cost, and measurable timed-phrase damage. Motivation is therefore conditional: test whether actual missed utterances are recoverable by complementary actions and whether safe selective processing improves matched cost budgets. No final system novelty is established yet.

A future design hypothesis is a candidate detector plus confidence/spatial-quality action selector and an evidence-consistency verifier. This is not an implemented Ours. Necessary evidence includes session-level low-activity misses, held-out per-action recovery success, a material dynamic-versus-best-fixed oracle gap after charging detector/feature/ASR costs, and a favorable correct-versus-damaged recovery frontier. If those gaps are small or harm dominates, a fixed policy with bypass may be the justified outcome.

Nearby work already studies low-activity speaker losses, slot limits, selective reruns and extra-speaker damage: Yamaguchi, arXiv:2611.19160v1 (14November2026). These themes alone are not novel. Spatially informed action choice would require independent matched cost/damage evidence beyond trigger selection; the present pilots do not establish that contribution. Source: https://arxiv.org/abs/2611.19160; detailed comparison in docs/asset_search.md.

## 10. Limitations / future experiments

Finish the highest-priority trained baseline before ranking methods. EEND architecture/trainer and original NSD/WPE/cACGMM components now execute, but original training and full MCA integration remain. Resolve unconfirmed details, acquire/train task-matched weights and run A immediately. Obtain PATSE details/DOA and verified PhaseCoder geometry/source-location references before angle-based B/C. Expand ArrayDPS beyond oracle short segments only after defining source-count and segmentation inputs; retain effective-code and paper-algorithm variants as distinct runs. Validate the implemented RAISE generation/extraction/router adapters when original gated weights/API access are available; one real MMAR DIRECT example has run. No full A–E conclusion or seven-baseline reproduction claim is warranted by the current artifact.
