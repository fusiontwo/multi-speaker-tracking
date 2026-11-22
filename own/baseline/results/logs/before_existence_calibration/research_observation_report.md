# Research Observation Report: Evidence, Hypotheses and Limits

Executed component diagnostics and frozen public QA evaluations, 21 November 2026 (KST). **The seven-baseline research objective is not complete.** This report distinguishes observations about the executed diagnostic/pilot from hypotheses about future full systems. A favorable narrative is not assumed; small oracle gaps and measured degradation are retained.

## 1. Experimental setup / dataset characteristics

The dataset audit and read-only adapters are documented in docs/datasets.md. Annotation-derived records: 90,922. The executed spatial probe uses 803 second-half development utterances with first-half oracle enrollment; the ArrayDPS cohort uses ten complete two-utterance overlap segments and one independent LibriCSS parent session. The separate PhaseCoder identity diagnostic covers all eligible36dev/129testmeetings, with4,638/12,778probes and explicit within-session oracle enrollment; original-task test benchmarking remains incomplete. Session/parent clustering, nullable unavailable metadata and exact raw paths are retained. Different tasks are never pooled into a ranking.

![dataset_characteristics](../figures/dataset_characteristics.png)

Empirical distributions of lexical utterance duration and overlap in the locally available development annotations. UEM governs scored overlap. These distributions describe annotation units, which differ across corpora; they are not speaker-miss measurements. All examples are real, and no model output is inferred.

Source-disjointness qualification for all LibriCSS results: the official session split shares430 source-utterance IDs and31 speakers between dev and test;946 test utterances reuse dev source IDs. Parent-session bootstrap intervals condition on this released corpus, not independent underlying speech or unseen-source generalization. Exact audit: results/metrics/libricss_source_reuse.json. No frozen settings or predictions were changed.

## 2. Baseline reproduction results

| Baseline | Current evidence | Missing reproduction work |
| --- | --- | --- |
| Beyond DER | Full EEND-TA/EDA; completed local TA objectives and183-recording evaluations; see follow-up | Original large-scale pretraining; exact unpublished details; original benchmarks |
| MCA-DCF-DS | Estimated SC, qualified NSD and NSD-spatial on60recordings; seven-channel fusion diagnostic | Independent RTM NSD, exact MC config/weights; NOTSOFAR initialization, original teacher/adaptation/KD |
| SpatialNet | Full Small/Large supervised paths; real optimization/resume contracts; original session0 ASR callback | Original training corpus and completed task-matched optimization |
| PATSE | Connected full TIGER/MCFF/spatial/FiLM/target network; real-array gradient validation | Unpublished dimensions explicitly reconstructed; trained PATSE and original supervised experiment |
| PhaseCoder | Official JAX weights; NOTSOFAR identity diagnostic; LOCATA31recordings,4input ablations | Original label/amplitude contract,elevation bounds,VAD/matching/RSL protocol |
| ArrayDPS | Original prior; four400-step conditions on ten segments and matched ASR | Original benchmark and continuous-input full-dataset evaluation |
| RAISE | Original Qwen DIRECT on MMAR/MMAU; actual Stable Audio generation, original SAM EXTRACT and four-reference IMAGINE component | Original prompts/SAM settings; router API and full-agent benchmarks |

Full per-paper equation maps are in docs/specs. ArrayDPS numerical inference and PhaseCoder pretrained inference and the nominal-geometry probe are executable. The original NSD/spatial-module tests are qualified component evidence. Full EEND-TA now also has supplementary local training and held-out evaluation, detailed in the follow-up; original large-scale pretrained reproduction remains incomplete. RAISE DIRECT now covers all 1,000 MMAR and 1,000 public MMAU test-mini questions; full-agent inference remains incomplete; executed component paths and authentication status are reported in the follow-up section. Superseded ArrayDPS configuration results are archived, not silently deleted or selectively reported.

## 3. Failure characterization

The cited estimated SC initializer is now evaluated on all 60 LibriCSS recordings, and all 60 recordings also have estimated-prior spatial refinement. Observations 13 and 14 report actual speaker and utterance misses, automatic counts, activity recovery and false-alarm risk with their scope limits. These results are distinct from the earlier oracle-conditioned NSD diagnostic. Full trained target-system evaluation remains incomplete; findings for this initializer cannot be assigned to all seven baselines.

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

**Limitations / Alternative Explanations:** GT candidates and activity; baseline ASR 21.370 s shared; detector/cold-start costs missing; no FLOPs; random-policy seed variability is not population uncertainty; exploration on dev only; no latency SLA or external validity.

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

Research question: can spatial refinement recover actual initializer misses, and what harm accompanies it? Experimental setup: the predeclared 0L/OV40 development recordings, original 7 channels,estimated SC initialization,13 original WPE/cACGMM 90 s/45 s windows per recording,then literal author MATLAB VAD. This remains the cited predecessor VAD; it differs from MCA Eq. 10 frequency-mean thresholding and uses the earlier SC-initialized path rather than Figure1(c) NSD initialization, and does not execute adaptation/KD. No GT activity enters inference. Recovery uses the initial evaluation identity mapping frozen before refinement; independent optimal mappings are used only for conventional DER.

| Condition | DER before / after | Recovered initial miss | FA speaker seconds before / after | Additional wall time |
| --- | --- | --- | --- | --- |
| 0L | 7.33% / 5.96% | 0 / 0 | 12.784 / 2.496 | 117.113s |
| OV40 | 30.21% / 15.53% | 8 / 14 | 2.601 / 43.559 | 114.753s |

Quantitative evidence: OV40 recovers 8/14 initial misses under recall <5% before and >=50% after; 6 remain unrecovered. No initially >=50% utterance falls below50%, but false-alarm speaker-time grows 2.601→43.559 s. A zero count under this particular utterance-damage criterion therefore does not mean harmless output. The two stages retain the same optimal identity mapping in these recordings. Supporting data: 158 paired utterance records,full posterior artifacts,estimated_spatial_recovery_damage,and the actual waveform/STFT/GT/prediction timeline sc_qualitative_failure with its selection rule and raw arrays.

![estimated_spatial_recovery_damage](../figures/estimated_spatial_recovery_damage.png)

Estimated SC priors followed by the original author WPE/cACGMM and MATLAB VAD component on the predeclared 0L and OV40 development recordings. Left: zero-collar, overlap-including DER with independently optimal session-global mappings. Right: activity recovery and damage with the initial mapping frozen: recovered means initial mapped recall <5% and refined recall >=50%; damage means initial recall >=50% and refined recall <50%. These thresholds come from the existing evaluation protocol. No GT activity is supplied to inference; seven original channels are used for spatial refinement. Both recordings share one parent session, so no population confidence interval is shown. This is predecessor VAD, not MCA Eq.10, full SI-SSD, lexical recovery or acoustic-artifact validation.

Interpretation / insufficiency: activity recovery and excess detected speaker-time coexist. Aggregate DER improvement or a coarse utterance-retention check cannot establish safe recovery. Implication for new system design: test over-detection and identity/lexical consistency independently of coverage gain; this motivates verification as a hypothesis, not a completed verifier. Limitations / alternatives: two development conditions share one parent,so no population confidence interval is estimated; no ASR,source-quality or adjudicated acoustic-artifact measure; added cost includes GPU startup/posterior IO but not ASR,FLOPs or measured device-wide peak. Inherited speaker slots cannot create missing identities. No conclusion about model complementarity or scheduling follows from one spatial action.

Source audit,algorithm-to-code map,checkpoint hashes,version differences and executed commands: docs/sc_initializer.md. The full seven-model and full A–E objectives remain incomplete despite this completed component evaluation.

## Diagnostic hypothesis — Adaptation-prior contamination

Research question: do Eqs.10–13 produce clean adaptation audio? Setup: two predeclared LibriCSS0L/OV40 dev recordings; estimated SC initialization, actual Kaldi i-vectors, original NSD network and guided-cACGMM masks. The531 SC-checkpoint tensors are not verified independent RTM weights. Standalone800-frame/100-hop NSD windows are combined with DCF top-four selection and real training-bank padding: a qualified component adapter, not released MCA inference.

Equation correspondence: average posteriors before threshold0.2. Exact sample partitions preserve the45s half-hop offset; midpoint decision cells and NSD threshold0.5 are disclosed local choices. Eq.13 removes NSD overlap. Missing NSD tails are excluded. Quality auditing freezes the initial SC identity mapping; GT never enters inference.

| Condition / stage | Correct solo speaker-s | Overlap speaker-s | Wrong-ID / silence speaker-s | Solo precision |
| --- | --- | --- | --- | --- |
| 0L / Eq.10–11 | 322.479 | 0.000 | 0.000 / 0.129 | 99.96% |
| 0L / + Eq.13 | 321.707 | 0.000 | 0.000 / 0.123 | 99.96% |
| OV40 / Eq.10–11 | 305.236 | 129.029 | 14.567 / 0.040 | 68.00% |
| OV40 / + Eq.13 | 303.267 | 125.654 | 14.183 / 0.008 | 68.44% |

Quantitative evidence: OV40 overlap precision29.23%, recall2.21%; the clean-solo fraction changes68.00% to68.44%. The gate removes1.96925s of correct solo speech and3.37475s of target-present overlapping speech;125.654441s of target-present overlap and14.183312s of wrong-identity speech remain. In0L, NSD falsely marks113.29s as overlap. Candidate intervals are often short, with per-speaker median0.104–0.336s. Their existence does not validate the paper's ten-segment adaptation recipe.

![mca_adaptation_prior_quality](../figures/mca_adaptation_prior_quality.png)

MCA adaptation-prior equations applied to measured components on two predeclared LibriCSS development recordings. Left: disjoint speaker-time categories before and after NSD overlap removal. The initial SC identity mapping is frozen. Correct solo requires the mapped reference speaker to be the only active reference. Target + overlap is contaminated adaptation audio despite a correct identity. Right: duration-weighted NSD overlap precision and recall; N/A denotes no reference overlap. NSD uses the SC DCF checkpoint branch and a qualified four-slot session adapter, not verified RTM weights. Spatial masks use original guided cACGMM; midpoint-cell timing is an explicit reconstruction choice. No GT conditions inference. One parent session precludes a population confidence interval. This is prior-quality validation, not full MCA performance or an ablation of its trained adaptation model.

Supporting data: 474 utterance records,3934 candidate audits; mca_estimated_nsd_dev/summary.json and docs/mca_adaptation_prior.md. Masks, coverage, padding IDs, hashes, commands and separately scoped costs are retained.

Interpretation: these outputs are not verified clean adaptation audio. Identity correctness alone does not exclude overlap. Design hypothesis: verify identity and solo-speech purity before self-training. Existing-method insufficiency is unproven: original RTM weights and segmentation policy remain unresolved. Limitations: one parent, qualified decoder/timing, uncertain SC-branch training history, no adapted-model or acoustic-fidelity result. This is not a general Observation about MCA.

## SC failure attribution: speaker absence despite retained activity

Research question: are the nine completely missed speakers absent because VAD detected none of their speech? Setup: audit the saved pre-clustering VAD and final activity intervals from the original cited initializer, with unchanged predictions and the existing session assignment. All 480 dev/test speaker instances are audited; the following attribution conditions on the nine exact-zero test misses. GT defines solo intervals only, so overlapping speakers cannot supply the measured VAD coverage.

Evidence: all 9 missed speakers have some VAD-covered solo speech. Of 241.811 solo speaker-seconds, 191.091 (79.03%) remain in VAD and the final activity output under other session-mapped IDs. The cohort spans 7 parent sessions; no population CI is claimed for this selected nine-instance subset.

![sc_missed_speaker_vad_attribution](../figures/sc_missed_speaker_vad_attribution.png)

Every exact-zero session-mapped speaker miss from the cited SC initializer on 54 LibriCSS test recordings: nine speaker instances in seven parent sessions. Each bar contains only reference solo speech, excluding overlapping voices that could independently trigger VAD. Blue spans were retained by the estimated pre-clustering VAD and by the final activity output under other session-mapped IDs; gray spans were outside VAD. Percent labels denote solo VAD coverage, not correct identity or words. All nine speakers have some retained solo activity. This post-hoc audit rules out complete VAD non-detection as the sole explanation for these cases, but cannot distinguish embedding, clustering, count estimation, or assignment errors. It is not full MCA-DCF-DS or a causal intervention.

Interpretation: complete VAD non-detection cannot by itself explain these speaker-level misses. All nine cases have seven inferred identities versus eight reference identities, so a one-to-one assignment necessarily leaves a reference identity uncovered. The subsequent count-only intervention is reported separately below; this initial attribution alone did not establish that count correction would restore identity. Existing activity detection is insufficient to preserve a separate session identity in these cases. A future recovery system should distinguish missing activity from missing identity, and verify reassignment as well as recovered audio. The VAD attribution alone does not distinguish embeddings, cluster merging, estimated counts, or assignment ambiguity. It establishes neither intelligible words nor successful extraction. Supporting files: sc_miss_mechanisms/summary.json, sc_speaker_vad_attribution.jsonl and sc_missed_speaker_vad_attribution.csv. This is post-hoc component analysis, not full MCA or a new-method result.

## Observation 15 — Correct count is insufficient for correct identities

Research question: do complete speaker misses disappear if the cited initializer receives the correct count? Setup: post-hoc intervention on all 60 LibriCSS recordings using the unchanged original NME CLI. The sole algorithm input change is oracle --num_clusters=8. Audio, VAD, stored x-vectors and cosine matrices, automatic neighbor selection, and clustering seed remain fixed. Every originally eight-count output is byte-identical after intervention: five development and 35 test controls. All 60 new outputs independently agree with NIST scoring.

Quantitative evidence: test exact-zero speaker misses change from 9 to 3. Among the nine initial misses, 8 acquire nonzero mapped speech, but only 3 reach 50% recall; 2 previously observed speaker instances become entirely missed. The <5% missed-speaker criterion changes from 9 to 7. Utterance misses change from 301 to 267, with 49 <5%-to->=50% coverage gains and 44 >=50%-to-<50% losses. Pooled DER changes from 18.63% to 18.52%; paired difference and 95% parent-bootstrap interval: -0.110 pp [-0.597, 0.409].

![sc_count_oracle_intervention](../figures/sc_count_oracle_intervention.png)

Post-hoc count-only intervention with the original x-vector/NME clustering code on all 54 LibriCSS test recordings (nine parent sessions). The correct count of eight is explicitly supplied as oracle information; VAD, embeddings, cosine matrices, neighbor selection and clustering seed are unchanged. Left: pooled DER by initially inferred count, with 95% parent-cluster bootstrap intervals (2,000 resamples); every originally eight-count recording is a byte-identical negative control. Right: all nine initially completely missed speaker-recording instances; baseline recall is zero. Speaker labels use parent / overlap condition / reference ID; the dotted vertical line marks the50% speech-coverage criterion. Independent session-optimal assignments are necessary after reclustering, so changes are reference coverage diagnostics rather than fixed-ID recovery. Correct-count enforcement is not a deployable scheduler or full MCA reproduction.

Both new complete test misses occur when the initial estimate is reduced from nine to eight, not when seven is increased to eight. The unchanged eight-count stratum remains identical. Interpretation: the count deficit is not a sufficient explanation for identity coverage. An available cluster can be assigned to an already represented speaker while a different speaker remains missing. Existing-method insufficiency is limited to this initializer and these recordings; the count intervention also changes the clustering partition and cannot isolate embedding quality. System implication: evaluate recovered identity, sufficient speech coverage and damage together, rather than optimizing the count alone. Limitations: GT count makes this an analysis-only intervention; all true counts are eight; reclustering requires independently optimal identity assignments, so the reported changes are reference coverage, not fixed-ID recovery. Supporting records: sc_count_oracle/{summary.json,protocol.json,nist_parity}, sc_count_oracle_speakers.csv and 5,023 per-utterance records.

## Observation 16 — Full-cohort spatial activity recovery and inherited identity limits

Research question: does the two-recording spatial refinement result extend to the complete corpus? Setup: all six development and 54 test recordings, original seven-channel samples, estimated SC priors only, unchanged WPE/cACGMM and literal author MATLAB postprocessing. No GT count, activity or identity enters inference. The original eight allocated VAD states are extended to nine only for nine-ID initializer outputs (one development and ten test recordings); an independent Octave comparison verifies this capacity-only adaptation. Original-capacity results are separately reported. The fixed recipe was extended after earlier SC results were inspected; no claim of a newly untouched test set is made.

| Test subset | Recordings | DER before / after | Paired difference, 95% CI |
| --- | --- | --- | --- |
| all | 54 | 18.63% / 11.39% | -7.236 pp [-7.936, -6.559] |
| original_capacity | 44 | 18.57% / 10.50% | -8.078 pp [-9.173, -7.029] |
| nine_state_extension | 10 | 18.87% / 15.50% | -3.370 pp [-5.793, -0.818] |

![estimated_spatial_full_performance](../figures/estimated_spatial_full_performance.png)

Estimated SC followed by the original WPE/cACGMM and literal author VAD on all 54 LibriCSS test recordings. No reference activity, identity or count is supplied. Left: pooled zero-collar, overlap-including DER with 95% parent-session bootstrap intervals (nine parent clusters, 2,000 draws). Right: all paired recording results; triangles identify the explicit 8-to-9 VAD-state allocation adaptation when SC estimated nine speakers. Full-cohort and unchanged-capacity aggregates are separately preserved. DER uses an independently optimal assignment at each stage; fixed-initial-ID recovery and damage are evaluated separately. This is the released statistical predecessor, not trained MCA-DCF-DS.

Quantitative evidence: among 301 initial test utterance misses, 150 cross the fixed 50% mapped-coverage recovery threshold. There are 138 remaining <5% utterance misses. Exact-zero speaker misses under the original identity mapping change from 9 to 9. Initial assignments are frozen for recovery and damage; independent assignments are used only for ordinary DER/JER, and change in 0 recordings. All 60 outputs have independent NIST parity checks.

Interpretation: spatial refinement can be assessed as recovery of activity for inherited identities. It cannot introduce an identity absent from the initializer. This structural limitation remains even if aggregate DER falls. System implication: distinguish new-identity discovery from recovery of utterances belonging to known identities. Limitations: this is the released statistical predecessor, not trained MCA, independently trained RTM/MC, adaptation or KD. The single added action does not establish model complementarity or a learned scheduling policy. Supporting files: estimated_spatial_full/summary.json, per-recording protocols and all 5,023 fixed-mapping utterance records.

## Observation 17 — Coverage recovery must be paired with identity and false-activity costs

Research question: can a coarse recovered-utterance count conceal harmful activity changes? Setup: compare the two stages with the initial session-wide identity mapping frozen. Same-speaker overlapping intervals are merged; evaluation UEM is respected. Exact interval algebra partitions predictions into correct identity, incorrect mapped identity during reference speech, unassigned identity during reference speech, and activity during reference silence. Correct-identity gains minus losses must equal the change in correct speaker-time. These partitions are activity diagnostics, not acoustic hallucination annotations.

Quantitative evidence: 150 recovered test utterances coexist with 7 previously >=50%-covered utterances falling below 50%. Exact correct-identity speaker-time gains are 3911.993s and losses are 1145.964s. NIST false-alarm speaker-time changes from 435.576s to 759.618s. The distinct reference-silence prediction measure changes from 435.576s to 141.198s; wrong mapped-identity speaker-time during reference speech changes from 1147.043s to 634.878s. These quantities have different denominators and are not interchangeable error rates.

![estimated_spatial_full_recovery_damage](../figures/estimated_spatial_full_recovery_damage.png)

Activity recovery and damage on all 4,479 LibriCSS test utterances, with the initial session-wide speaker assignment frozen. A recovered miss changes mapped coverage from <5% to >=50%; damage changes initially >=50% coverage to <50%. Counts use the existing evaluation thresholds; nine-state allocation cases are included and separately tabulated. False-alarm speaker-time is the independent NIST-style count excess, not a count of hallucinated words. A coarse coverage criterion can report little damage while correct speaker-time is still lost or false activity increases; the exact speaker-time ledger is retained. No lexical or acoustic-artifact claim is made.

![estimated_spatial_full_failure_conditions](../figures/estimated_spatial_full_failure_conditions.png)

Missed-utterance rates before and after estimated-prior spatial refinement on all LibriCSS test utterances, using the initial session identity mapping and the unchanged <5% mapped-coverage criterion. Descriptive duration and overlap bins match the earlier initializer analysis. Sample counts and 95% parent-cluster bootstrap intervals are shown; lines only connect observed bins. These associations are conditional on the released corpus and inherited SC speaker slots, and do not establish a causal acoustic mechanism or seven-model ranking.

![estimated_spatial_turn_dynamics](../figures/estimated_spatial_turn_dynamics.png)

Descriptive activity misses on all 4,479 LibriCSS test utterances. Left: first annotated speaker appearances and subsequent turns grouped by the gap since the latest preceding utterance of the same speaker. First appearances have no assigned gap; gap bins are descriptive, not tuned recovery thresholds. Right: maximum reference concurrency over each utterance, not the recording-wide speaker count (always eight). SC and spatial-refined predictions use the same initial session-wide identity mapping and <5% mapped coverage criterion. Vertical intervals are 95% parent-session bootstrap intervals over nine parent clusters, with sample counts shown. Duration and overlap distributions differ between groups and are retained in the table; these associations do not isolate a causal insertion, memory or overlap effect.

Interpretation / system implication: a verifier should distinguish activity coverage, identity correctness, preservation of previously correct speech, and output during true silence. A favorable aggregate DER or coarse >=50% coverage threshold cannot alone certify safe recovery. This motivates evaluation of verification, not a completed verification module. Alternative explanations and limits: original VAD hangover/expansion, inherited cluster quality and overlap can contribute; the study does not isolate their causal effects. No ASR, acoustic-artifact adjudication, false lexical recovery precision or calibrated confidence claim follows. Full interval and per-utterance ledgers are retained for independent analysis.

Measured efficiency: test original-SC command time 325.705s plus added spatial/IO/VAD/audit time 3042.984s for 32727.235s of audio, component-pipeline RTF 0.10293. Successful 60-recording work plus measured fresh-process startup has component RTF 0.10295. The long-lived GPU process exhausted memory after 16 completed recordings; the same numerical code resumed successfully in fresh processes. Unmeasured initial startup, failed-attempt work and operator downtime are excluded, so this is not failure-inclusive campaign latency. No ASR or model-selection policy is included in this diarization-component cost. Full TF posterior arrays are computed unchanged in memory, hashed, then reduced to exact VAD decision flags and frequency means. Saved flags replay every final activity array bitwise; the two earlier full-posterior recordings also match bitwise. Storage reduction changes retained intermediates, not numerical inference.

| Estimated speaker slots | Real input | Maximum CuPy allocated / reserved | Warm compute range |
| --- | --- | --- | --- |
| 8 | 90 s / 7 ch | 7.815 / 11.218 GiB | 3.677–3.683 s |
| 9 | 90 s / 7 ch | 8.549 / 11.218 GiB | 4.814–4.823 s |

Memory microbenchmark: the first development recording with each estimated slot count8/9, three repeated original 90 s windows, run after the full cohort with no competing experiment. An allocation/free hook records default-CuPy-pool high-water marks, validated against known transient allocations. CUDA context or library allocations outside that pool are excluded; these are not full-device or full-corpus peaks. Output equality across repeats is verified. FLOPs remain unmeasured. Commands, actual timings, source hashes, failures/corrections and independent checks are preserved under results/logs and each run directory.

## Observation 18 — Measured-cost selection of whole recordings

Research question: how much activity recovery is possible when only selected recordings receive spatial refinement? Setup: all 54 test recordings and one measured spatial action per recording. Fixed input-plan order,50 seeded random orders and low cluster-margin prioritization use no reference outcomes. The margin is the mean own-cluster x-vector cosine, excluding self, minus the strongest competing-cluster mean; it is uncalibrated. Its definition was frozen before full-cohort scoring. This remains a post-hoc diagnostic on an already inspected corpus, not a new untouched test or an utterance candidate detector.

| Policy at half action budget | Recovered / initial misses | Coverage damage | Charged seconds |
| --- | --- | --- | --- |
| fixed input order | 34 / 301 | 7 | 1497.677 |
| low cluster margin | 100 / 301 | 0 | 1484.200 |
| oracle gain | 129 / 301 | 0 | 1515.231 |
| oracle gain without coverage damage | 129 / 301 | 0 | 1515.231 |

![spatial_session_compute_recovery](../figures/spatial_session_compute_recovery.png)

Offline whole-recording reprocessing on all 54 LibriCSS test recordings (nine parent sessions). Each recording has one measured action: estimated-prior original spatial refinement. Budgets charge actual added per-recording computation, IO and VAD, the entire audio-only confidence feature pass, and measured heuristic selection time. Original SC cost is shared and reported separately. Low-margin prioritization uses only cached x-vector similarities and predicted clusters, with its definition frozen before this full-cohort analysis; it is not calibrated confidence. Oracle policies maximize activity recovery under measured future costs, with lexicographic minimum damage/cost ties; the second prohibits >=50%-to-<50% coverage damage but not every kind of harm. Oracle solver overhead is reported as analysis cost, not deployable processing. Random bands are 5th–95th percentiles over 50 fixed seeds, not population confidence intervals. Full spatial processing is the final budget endpoint. This is a post-hoc session allocation diagnostic, not utterance candidate detection, channel selection, a multi-model oracle or measured deployed latency.

Quantitative evidence: at half of the full spatial-action budget, the analysis-only oracle recovers 95 more initially missed utterances than fixed input-order allocation and 29 more than low-margin allocation. Full processing recovers 150 of 301 initial misses and damages 7 previously covered utterances. The complete warm feature pass costs 0.1658s and is charged to every nonzero policy, including policies that do not need the feature; the shared initial SC cost is 325.705s. All 44 nonrandom and 550 random budget records retain exact selected sessions, costs, correct-time gains/losses and false-alarm changes.

Interpretation / system implication: this measures the value of choosing which recordings to process with one action. It cannot establish model or channel complementarity, which requires multiple actions on each candidate. The oracle uses reference recovery/damage and measured future costs and is an upper bound only. It is solved to integer optimality with minimum-damage then minimum-cost tie breaks; a second oracle prohibits coarse coverage damage, not every kind of harm. Existing-method insufficiency is limited to uniform allocation in this action set. Limitations: measured costs mix original warm-process runs and explicitly accounted fresh-child runs after OOM; failed-attempt cost is unmeasured. These are offline measured-cost budget curves, not deployed latency. Random bands describe seed variation, not population uncertainty. Feature-process startup is unmeasured; the warm feature pass includes all cached-input reading, computation and output IO. No ASR, FLOPs, calibrated confidence or acoustic false-recovery precision is claimed.

## Observation 19 — Channel choices change cost and damage, but not the recovery union

Research question: can different physical-channel subsets recover different initially missed utterances? Setup: all 60 recordings receive two additional original spatial runs with indices [0,1] and [0,2,4,6]. These 120 added recordings and 1,560 windows are input ablations; the original 7-channel outputs are reused. SC identities, activity/count estimates, 90 s / 45 s windows, float64 numerical implementation, VAD rules and seed are identical. No geometry, source count or activity is supplied from GT. The fixed subsets were selected before ablation outputs; they are not the optimal combinations for their sizes. All120 added outputs have independent NIST checks and bitwise replay from retained sufficient statistics.

| Test action | DER,95% parent CI | Recovered /301misses | Prior coverage damage |
| --- | --- | --- | --- |
| channel2 | 67.44% [60.53,74.26] | 17 | 2672 |
| channel4 | 13.53% [10.92,17.32] | 124 | 50 |
| channel7 | 11.39% [9.72,13.37] | 150 | 7 |

![estimated_spatial_channel_ablation](../figures/estimated_spatial_channel_ablation.png)

Matched input-channel ablation on all 54 LibriCSS test recordings. The original estimated SC priors, WPE/cACGMM/VAD equations, 90 s windows and seed are unchanged; only fixed physical indices [0,1], [0,2,4,6] and all 7 channels differ. These are selected subsets, not optimal subsets of each size, and no geometry is invented. DER uses independently optimal assignments; error bars are 95% parent-cluster bootstrap intervals over nine parents. Timing includes measured successful processing and outer startup where available, excludes the earlier failed 7-channel attempt, and is not failure-inclusive campaign latency. The same explicit nine-state allocation extension is separately tabulated for every profile. No trained MCA or ASR result is implied.

![estimated_spatial_channel_recovery](../figures/estimated_spatial_channel_recovery.png)

All 301 initially missed LibriCSS test utterances evaluated under the same initial session identity assignment. Recovery means mapped coverage changes from <5% to >=50%; it is not word recognition or new-identity discovery. Top: complete measured success matrix for the three fixed physical-channel subsets, with no outcome sorting. Bottom: all and unique successes plus their GT-aware per-utterance union. The oracle may choose different subsets within a recording and ignores compute, whereas the measured-cost study chooses at most one whole-recording action. Other channel combinations are unmeasured; results cannot establish an optimal channel count or causal effect of microphone geometry.

Quantitative evidence: the complete 301-by-3 success matrix has 150 recoverable utterances in its GT-aware union versus 150 for the best fixed subset, an unrestricted per-utterance oracle gap of 0. Unique recoveries are channel2: 0, channel4: 0, channel7: 26. Full 5,023-by-3 utterance/action records, all 180 recording/action metrics and original-capacity/nine-state strata are preserved.

The union-minus-observed-best recovery-rate gap is 0.00 percentage points, with paired parent-bootstrap 95% interval [0.00,0.00]. All nine test parents enter the paired 2,000-draw pool, including parents with no initial misses; 0 zero-denominator draws are disclosed and omitted. The best fixed subset is chosen from the observed cohort, so this interval is conditional on that post-hoc choice and is not selection-adjusted validation. Per-subset, unique-recovery and paired DER-versus 7-channel intervals are preserved in spatial_channel_paired_uncertainty.csv; simultaneous multiple-comparison coverage is not claimed.

Interpretation: any observed gap applies to these three channel subsets of one statistical method; it is not seven-model complementarity. An oracle may combine different actions within a recording, so its per-utterance union is an upper bound that cannot be implemented by choosing one whole-recording run. Existing-method limits concern uniform use of a tested subset; a small gap would weaken the case for a complex channel scheduler in this action set. Implications remain conditional on identity correctness, damage and cost. Alternative explanations include microphone redundancy, spatial mask estimation and inherited SC errors; the study does not isolate their causal contributions or test every combination.

The observed unrestricted oracle gap is zero: every utterance recovered by either smaller subset is also recovered by the full array. Thus this experiment supplies no evidence of an expanded recovery set from switching among these subsets. Budget-limited action choice is a different question, evaluated below. This negative complementarity result is retained rather than used to discard a tested action or tune a new subset.

| Test action | Mean noise/garbage posterior | Positive VAD gates | Output activity duty cycle |
| --- | --- | --- | --- |
| channel2 | 92.41% | 2.71% | 4.20% |
| channel4 | 69.16% | 8.78% | 11.49% |
| channel7 | 60.32% | 9.79% | 11.98% |

Post-hoc failure audit: the severe two-channel degradation is accompanied by posterior mass concentrating in the noise/garbage class before VAD. The exact-zero-frame removal rule affects zero frames in that two-channel run, so this particular removal rule cannot explain its collapse. The unchanged VAD accepts far fewer speaker-frames. These are retained numerical intermediates, not measured physical noise levels or a causal proof. The audit includes all 180 recording/action cases; raw window averages count overlapping context twice and must not be interpreted as unique audio-time rates. Microphone information, WPE/cACGMM estimation, fixed spectral-bin choices and VAD threshold transfer have not been independently isolated; the result does not establish that two microphones are inherently insufficient. Supporting table: spatial_channel_posterior_audit.csv. No thresholds or outputs were changed after this audit.

![estimated_spatial_channel_compute](../figures/estimated_spatial_channel_compute.png)

Matched measured-cost replay of spatial refinement with 2, 4 and 7 channels on 54 LibriCSS test recordings. At most one full-recording action is selected. Fixed policies process recordings in the same input-plan index order (not inferred physical recording chronology); low-margin selection orders the 7-channel action by the frozen audio-only cluster statistic. Random bands span 5th–95th percentiles across 50 fixed seeds, not population intervals. Costs charge successful measured processing/IO/startup where available, the common warm feature pass and heuristic selection. Right: both policies use GT for optimal recording selection; allowing a different channel subset for each selected recording isolates the value of action choice from GT trigger selection. Exact integer optima use minimum-damage/cost tie breaks. Oracle solver time is retained separately as analysis cost. The no-coverage-damage oracle is also retained in the data. This is not an executable oracle, per-utterance scheduling, failure-inclusive latency, ASR recovery or full trained MCA reproduction.

![estimated_spatial_channel_pareto](../figures/estimated_spatial_channel_pareto.png)

Empirical non-dominance of actually evaluated policies, plotted against actual charged successful work rather than the budget limit. The two-dimensional frontier minimizes cost and maximizes recovered activity; it does not constrain damage. Step lines connect retained measured choices and do not imply fractional recording actions. Oracle and non-oracle frontiers are kept separate. These are frontiers of the evaluated policy/grid choices, not an enumeration of every feasible schedule. Right: the same non-oracle choices show recovery versus utterances whose previously >=50% coverage falls below 50%, colored by actual cost. The damage axis is linear from 0 to 10 and logarithmic above 10, retaining the large two-channel damage without hiding small losses. Repeated seeded choices are not independent population samples. Coarse activity damage is not acoustic false recovery, word error, or a safety certificate.

Matched-cost action-choice control: at half budget, the dynamic record-and-subset oracle recovers 137 utterances; the best fixed-subset oracle, which also optimally chooses recordings using GT, recovers 129. The difference attributable to action choice under this control is 8. At full budget, the best recording-level actions recover 150, compared with the unrestricted per-utterance union of 150; the latter may require multiple runs of a recording and ignores that additional cost. These exact multiple-choice optima permit at most one action per recording; 99 nonrandom and 550random budget records include their selected actions and actual successful costs. A separate oracle prohibits coarse coverage damage. GT selection is analytical only; candidate detector deployment, ASR correctness, acoustic artifacts, FLOPs and failure-inclusive latency remain outside this study.

Damage-aware qualification at the same half budget: the dynamic oracle's 137 recoveries come with 8 coarse coverage losses, versus 129 recoveries and 0 losses for the fixed-seven-channel oracle. Constraining the dynamic oracle to zero such losses yields 134 recoveries, reducing its advantage over that fixed oracle to 5. Therefore the unconstrained recovery gap cannot be presented as a benefit without a damage cost. Zero coarse coverage losses still does not establish acoustic or lexical correctness.

## Diagnostic observation — Five samples and mixture-only selection

Research question: does the original five-sample selection procedure overcome the one-trial failure? Setup: the same ten frozen LibriCSS development segments, original EMA prior and released-code effective 400-step settings. Seed 2026 outputs are retained; seeds 2027–2030 add 40 actual runs. Exact original FCP reference-channel mixture SNR selects one of five outputs, committed before new ASR grading. No GT stopping or retry selection is used.

Quantitative evidence: five-seed pooled cpWER mean 104.82%, sample SD 28.04 points; ORC-WER mean 102.46%, SD 29.35 points. Mixture-ML cpWER 81.14%, ORC-WER 81.14%; new/lost timed phrases 0/5. The post-hoc lexical oracle reaches cpWER 71.93%; mixture selection is lexically suboptimal on 4/10 segments.

Aggregation check: Sec.4.2 describes within-mixture five-sample mean/SD averaged across mixtures, which differs from corpus-pooled seed SD. For this lexical diagnostic, the unweighted mean of per-segment cpWER means is 112.25%; mean within-segment SD is 49.96 points with ddof=0 and 55.86 with ddof=1. Both conventions are retained because the paper does not specify ddof. None of these quantities reproduces its SDR/SI-SDR table.

![arraydps_five_sample_selection](../figures/arraydps_five_sample_selection.png)

Five fixed 400-step samples for each of ten LibriCSS development segments (20 utterances, 228 reference words, one parent session). Seeds 1–5 denote RNG seeds 2026–2030; seed 1 reuses the preserved original output. Mixture ML selects the highest exact FCP reference-channel reconstruction SNR before new ASR scoring. Lexical oracle minimizes segment cpWER using evaluation labels and is NOT the paper's SDR A-Max. All five generations are required by either selector. Bars are pooled measured error counts; the dashed line is the five-seed mean, not a confidence limit. Original-benchmark replication is not claimed.

![arraydps_mixture_selector_regret](../figures/arraydps_mixture_selector_regret.png)

Reconstruction consistency and lexical fidelity under repeated sampling. Left: all 50 measured samples, centered within their segment to avoid comparing absolute SNR across different mixtures; symmetric-log y scale is linear within ±50 percentage points, with all outliers retained. Right: cpWER of the mixture-SNR-selected sample minus the lowest observed cpWER among five samples in that segment. The latter uses evaluation labels only as an upper-bound diagnostic. Zero regret indicates a tie or the best lexical sample. This ten-segment development analysis neither identifies acoustic hallucination nor establishes generalization.

Compute: mixture selection requires all five generations, totaling 2062.06s, plus 43.48s ASR for the chosen outputs. Measured sampling-plus-ASR RTF is 38.21. This excludes model loads, selector I/O and candidate detection. All-five-output ASR is evaluation overhead, not a claimed deployed cost. CPU ASR overlapped sampling, so this is not an isolated latency comparison.

Interpretation: reconstruction consistency and lexical fidelity must be checked separately. Any observed selector regret motivates evaluating candidate verifiers, not assuming that reconstruction SNR certifies speech correctness. Existing-method insufficiency remains limited to this released-code, cross-dataset experiment. No aligned clean references exist here, so the lexical oracle is NOT the paper's SDR A-Max. Sample SD describes five algorithm seeds; a population CI is not estimable from one parent. Supporting artifacts: arraydps_five_trials/summary.json, 160 utterance-action records, all 50 waveform pairs and per-segment selection hashes. This is not SMS-WSJ reproduction or speaker discovery.

## RAISE DIRECT component: all original MMAR questions

Research question: what does the original reasoning backbone achieve under one frozen DIRECT prompt? Setup: original Qwen2-Audio-7B-Instruct weights, all 1,000 author MMAR audio-question pairs, exact audio_path mapping (46 IDs differ from filenames). Audio and metadata are pinned and hashed. The inference plan excludes answers, reasoning, cues and rubrics; grading begins only after all predictions are finalized. One earlier debug fixture is disclosed.

Frozen primary option-policy accuracy 395/1000 (39.50%), 95% video-source-cluster interval [36.26%, 42.63%] over 913 sources. The unchanged author scorer gives 497/1000 (49.70%). All 182 format-invalid responses count as incorrect under the primary policy; the author scorer credits 93 of their unmodified raw texts. It also credits 9 incorrect valid options; its token-set rule can equate opposite directions such as 'far to near' and 'near to far'. All disagreements and a full metadata choice-collision audit are retained. This scoring difference must not be attributed to audio reasoning. Excluding the previously exposed fixture, primary/author correct counts are 395/497 out of 999. Seventeen clips exceed 30 seconds; the explicit prefix crop matches the official fixed-length frontend and discards 37.774 s in total. Long-clip subgroup scores are saved separately.

![mmar_direct_full_accuracy](../figures/mmar_direct_full_accuracy.png)

Original Qwen2-Audio-7B-Instruct DIRECT component on all 1,000 pinned MMAR questions. The frozen primary option policy counts format violations as incorrect (orange squares). The original author scorer separately assesses exact option text or unmodified invalid raw responses (blue circles); no answer-key repair is performed. Error bars are 95% video-source-cluster bootstrap intervals (2,000 resamples, seed 2026). Gray ticks are mathematical uniform-choice expectations, not measured random-model runs. A reconstructed prompt and explicit 30-second prefix policy are used; 17 native clips exceed the limit. This is neither full RAISE nor a speaker-diarization experiment.

Warm inference totals 1014.54s, model loading 6.30s, median question latency 0.701s, peak allocated GPU memory 13.429GiB. CPU offload, complete device map and per-question runtime are recorded. FLOPs and full-agent route costs remain unmeasured.

Interpretation and limits: the primary invalid-answer policy was frozen before inference; the separate author-score interpretation was documented after observing response formats, before aggregate grading. Category differences describe audio-reasoning questions, not missed speakers. The clips lack speaker activity/DOA labels, and no claim about overlap-induced failure follows. The prompt is reconstructed, not an original RAISE author template. Foundation-model pretraining overlap with these public clips is unknown; local answer-key isolation is not a pretraining-contamination guarantee. The original scorer is executed unchanged after exact letter-to-choice conversion. At this DIRECT evaluation stage, gated generator/extractor access and router authentication prevented full-agent evaluation. Both weight accesses have since been authorized; the follow-up section reports actual Stable Audio generation, the candidate-format failure and subsequent extraction status. Full-agent and model-variant accuracy remain unmeasured. Supporting files: mmar_direct_full/summary.json, author_scoring.log, 1,000 retained question records and waveform checksums.

## RAISE DIRECT component: public MMAU test-mini

Setup: all 1,000 public test-mini questions, exact match between pinned author Git and Hugging Face question/choice/answer fields. Same original Qwen checkpoint, frozen prompt and greedy decoding as MMAR; no MMAR outcomes tune this protocol. This partition is distinct from the 9,000 test questions whose answers are withheld. The RAISE paper does not specify its MMAU partition/revision.

Frozen primary option-policy accuracy 471/1,000 (47.10%); 248 format-invalid answers count as incorrect. The unchanged author scorer gives 636/1,000 (63.60%), including 162 raw answers rejected by the option parser. The author scorer additionally credits 3 incorrect valid options. Both metrics use identical retained outputs; there is no post-hoc repair. Primary-policy conditional 95% audio-hash-cluster interval [43.89%, 50.20%], 904 unique waveforms. Underlying video/speaker lineage is unavailable, so this interval may understate dependence. The explicit 30 s frontend crops 66 clips, discarding 23.164 s. Full decoded durations and retained sample counts are saved. Thirteen original category values are singleton lists; grouping uses their sole label while preserving the original annotation. For 38 MP3-encoded assets, header duration estimates differ slightly from decoded length; actual decoded samples control cropping and timing, and the full audit is saved.

![mmau_direct_public_partition](../figures/mmau_direct_public_partition.png)

Original Qwen2-Audio-7B-Instruct DIRECT with the same fixed reconstructed prompt on all 1,000 public MMAU test-mini questions. Orange bars use the frozen primary option policy (format violations count as incorrect); blue bars use the unchanged author scorer on exact option text or unmodified invalid raw answers. Git and Hugging Face annotations agree exactly after removal of published option-letter prefixes. Intervals use 2,000 exact-audio-hash cluster bootstrap resamples; original recording lineage is unavailable, so these are conditional descriptive intervals. Long clips are explicitly cropped by the official 30-second frontend policy. This is not the 9,000 hidden-answer test set, full RAISE, or a speaker-diarization benchmark.

Warm inference 968.90s, model loading 2.22s; median per-question 0.687s, peak allocated GPU 13.372GiB. The unchanged author script uses the actual model_output field, despite a different README field name; all 1,000 records have that key. Independent local and original-script scores are retained.

Interpretation: this closes the public-partition DIRECT execution gap. It does not establish RAISE tool gains, the hidden-test score, audio hallucination labels, or multi-speaker recovery. Supporting artifacts: mmau_direct_full/summary.json,author_scoring.log,all question predictions and pinned audio checksums. Original generator/extractor access is now approved and actual component execution is described in the follow-up; router authentication, full-agent evaluation and original prompting details remain unresolved. Local inference-plan isolation does not establish that foundation-model pretraining excluded these public clips; that overlap was not audited.

## Original-task PhaseCoder evaluation: unresolved input / label contract

This is a reproduction diagnostic, not an additional research Observation. The official LOCATA final release now supplies measured ordered microphone positions and source labels. All424selected archive members (2,036,503,423bytes) pass CRC/SHA256 verification. All31public NAO task1/2recordings ran through the unchanged95-leaf checkpoint:771complete250msframes, first8channels, jointly resampled48to16kHz. The paper states30recordings; no public file was removed to match that count. GT angles follow the same global Cartesian frame as the measured microphone coordinates, rather than incorrectly mixing native LOCATA array-local angles with global predictions.

The protocol was fixed before scoring: infer silence as well as speech; use official propagation-delay-adjusted array VAD for scoring only; count last-class abstentions as wrong; retain both Appendix-B/README endpoint-inclusive and Colab endpoint-exclusive unsigned azimuth grids. There are540majority-VAD speech frames (81dev/459eval). Both frozen unsigned-grid variants give0%Acc@10. The original8-channel model emits no-source on74/81dev and389/459eval speech frames. Those unsuccessful results remain saved. They are not evidence that the published system itself cannot localize, because exact training label and amplitude conventions are unresolved.

Four separately declared inference-time ablations cover the same31recordings/771frames: first2,first4,full12,and zero microphone positional encoding with8channels. Two/twelve microphones are outside the trained3–8range; zero-MPE still retains multichannel phase/magnitude. No profile is called a retrained no-spatial baseline. One channel is excluded because the original centered spherical MPE divides by its zero radius. Original MPE expansion also repeats each microphone over frames despite frame-major audio flattening; the unmodified released behavior is retained, since the actual checkpoint training code is unavailable.

The initial post-hoc, dev-only diagnosis tested one shared scalar gain per retained recording and an unverified signed[-180,180]grid motivated by the range of Appendix-B atan2. Original-gain signed decoding gives6/81correct with74abstentions. Shared-gain unsigned decoding stays0/81. Combining shared gain and signed decoding gives66/81correct(81.48%),3abstentions,and conditional nearest-source MAE7.54degrees on78nonabstainingframes. This supports a contract-mismatch hypothesis, not an unbiased held-out improvement, a verified original recipe or a new model. A subsequent frozen exploratory transfer to all evaluation recordings is reported in the following section; it does not replace these original outputs.

![phasecoder_locata_contract_diagnostic](../figures/phasecoder_locata_contract_diagnostic.png)

Released-checkpoint contract diagnosis, not reproduced paper performance. Left: no-source output on majority-VAD speech frames under predeclared channel/MPE input ablations; stars mark counts outside the trained 3–8 range. Eight-channel zero-MPE retains multichannel magnitude and phase. Original unsigned-grid accuracy is zero for all profiles, so abstention alone is not localization success. Right: explicitly post-hoc development-only diagnostic after inspecting failed baseline outputs. One common peak gain per retained recording preserves interchannel timing/level ratios; a hypothetical signed grid follows the range of Appendix B atan2 but is not a verified training label map. The combination gives 66/81 correct frames, while no-source predictions fall from 74 to 3. Both original and alternative results remain saved; no eval rerun or replacement of the baseline is made. Whiskers use 2,000 recording-cluster bootstrap replicates, with only five dev recordings. These results identify a reproduction-contract uncertainty, not a new system advantage.

Independent SciPy/SoundFile readers agree sample-for-sample; joint resampling equals identical filtering of each channel, with original channel order preserved. Signed elevation and zenith GT plus all18probabilities are saved, but physical elevation error is withheld because label bounds are not released. Distance errors retain both explicitly qualified decoding alternatives. Full frame records, raw probabilities, checksums, protocol locks and the failed original outputs are in phasecoder_locata/ and phasecoder_locata_ablation/. The exact equation/code map and source audit are in docs/phasecoder_locata.md.

Isolated warmCPU batch1features+model median 8.304ms per real250ms/8channel input,20synchronized repeats. XLA HLO estimates4,617,602,560model operations and4,531,111feature operations. These are compiler estimates and microbenchmark timings; I/O,resampling,evaluation and GPU memory are excluded. Earlier ablation wall times overlapped initial plotting work and are not a controlled speed ranking. Original VAD/matching,30-recording subset,RSL split and input/label conventions remain required for an exact paper-table reproduction.

## Exploratory PhaseCoder contract transfer and spatial ablation

Research question: does the development input/label diagnosis transfer to the remaining LOCATA recordings, and do channel subsets offer complementary direction estimates? Setup: unchanged official 95-leaf JAX checkpoint, all 31 recordings, four separately frozen profiles and 3,084 new 250 ms frame predictions. One gain, 0.9/peak, computed from the retained first eight channels is reused across every subset; interchannel phase, time and relative amplitude are preserved. Signed [-180,180] azimuth decoding is an unverified training-contract hypothesis. Original failed outputs and the development diagnostic remain intact. Earlier unsigned evaluation results had been inspected, so this extension is exploratory, rather than a pristine holdout or exact paper replication.

Quantitative evidence: on 459 majority-VAD evaluation speech frames from 26 recordings, eight channels yield 362/459 = 78.87% nearest-source Acc@10 (95% recording-cluster CI 71.31–85.68%). There are 5 abstentions; conditional nearest-source MAE is 6.675 degrees on non-abstaining speech frames. Four channels yield 347/459; the paired four-minus-eight accuracy difference is -3.27 percentage points (95% CI -10.51 to 3.95), which includes zero. Zero-MPE and two-channel inputs are evaluated without retraining or model substitution.

![phasecoder_contract_transfer](../figures/phasecoder_contract_transfer.png)

Exploratory LOCATA contract transfer using the unchanged published PhaseCoder checkpoint; common recording gain and an unverified signed azimuth decoder were motivated by development results. Earlier unsigned evaluation outputs had already been inspected, so this is not a pristine holdout or exact paper reproduction. Official majority array VAD selects scoring only. Abstentions count as incorrect. Error bars are 95% recording-cluster bootstrap intervals (2,000 draws). Counts above bars are correct / scored speech frames. No-source outputs are retained as errors.

![phasecoder_transfer_channel_coverage](../figures/phasecoder_transfer_channel_coverage.png)

Exploratory LOCATA contract transfer using the unchanged published PhaseCoder checkpoint; common recording gain and an unverified signed azimuth decoder were motivated by development results. Earlier unsigned evaluation outputs had already been inspected, so this is not a pristine holdout or exact paper reproduction. Official majority array VAD selects scoring only. Abstentions count as incorrect. Error bars are 95% recording-cluster bootstrap intervals (2,000 draws). Evaluation split, fixed first-channel subsets and zero-MPE ablation. Two channels are outside the trained 3–8 range. At most one active source can match the single direction head. Zero MPE retains all multichannel phase/magnitude input.

Distance decoding remains qualified: on 270 single-active-source evaluation frames, the distance head abstains on 6. Conditional distance MAE is 1.049 m under the previously declared README/Eq.11 interpretation, and 1.017 m under the Colab grid. Both are retained; neither is selected by test error. Physical elevation error remains uncomputed because the original label bounds are not verified. All elevation probabilities and measured elevation targets are preserved.

Across 189 frames with concurrent speech, there are 484 active source-frame instances. The single eight-channel direction head correctly matches 127 frames (67.20%), but its one-match source recall is only 26.24%. This characterizes the released single-direction head, not the unreleased multi-speaker Gemma integration. These scores do not establish utterance, word or identity recovery.

Profile complementarity: four channels correct 58 frames missed by eight channels, while losing 73 previously correct frames. The four-profile GT-aware union reaches 427/459, compared with 362 for the observed best fixed profile, a 65-frame gap. This direction-selection upper bound uses evaluation references and ignores compute. It is not a deployment policy. Subsets use measured coordinates and targets relative to their own centroids.

![phasecoder_transfer_complementarity](../figures/phasecoder_transfer_complementarity.png)

Exploratory LOCATA contract transfer using the unchanged published PhaseCoder checkpoint; common recording gain and an unverified signed azimuth decoder were motivated by development results. Earlier unsigned evaluation outputs had already been inspected, so this is not a pristine holdout or exact paper reproduction. Official majority array VAD selects scoring only. Abstentions count as incorrect. Error bars are 95% recording-cluster bootstrap intervals (2,000 draws). All speech frames appear in fixed recording/time order. Parentheses count successes unique to one profile. The GT-aware union chooses a profile after seeing the reference; it is an analysis upper bound for at least one localized direction, not speech recovery or an inference policy. *Two microphones are outside the trained range.

![phasecoder_transfer_false_and_damage](../figures/phasecoder_transfer_false_and_damage.png)

Exploratory LOCATA contract transfer using the unchanged published PhaseCoder checkpoint; common recording gain and an unverified signed azimuth decoder were motivated by development results. Earlier unsigned evaluation outputs had already been inspected, so this is not a pristine holdout or exact paper reproduction. Official majority array VAD selects scoring only. Abstentions count as incorrect. Error bars are 95% recording-cluster bootstrap intervals (2,000 draws). Left: non-abstaining direction outputs when no source reaches 50% VAD occupancy; these frames can contain brief speech, so this is not proof of acoustic hallucination. Right: gain/loss relative to common-gain eight-channel inference on speech frames. No audio, words or speaker identities are recovered here.

![phasecoder_transfer_angular_separation](../figures/phasecoder_transfer_angular_separation.png)

Exploratory LOCATA contract transfer using the unchanged published PhaseCoder checkpoint; common recording gain and an unverified signed azimuth decoder were motivated by development results. Earlier unsigned evaluation outputs had already been inspected, so this is not a pristine holdout or exact paper reproduction. Official majority array VAD selects scoring only. Abstentions count as incorrect. Error bars are 95% recording-cluster bootstrap intervals (2,000 draws). Evaluation frames with multiple active sources only. Azimuth bins are left-inclusive/right-exclusive, except the final bin includes180°. n is speech-frame count and k is recording count for the eight-channel profile; subset-centroid bins are saved separately. The measured-geometry four- and eight-channel profiles are displayed. Empty bins have no fabricated point. The observed bins do not establish monotonic collapse or a causal angular-separation effect: source count, room and geometry differ, and the smallest-angle bin has just two recordings. This measures direction estimation, not speech recovery.

Verification risk: eight channels emit directions on 32/205 frames in which no source reaches 50% official VAD occupancy. Such frames can contain brief speech; these are threshold-defined non-abstentions, not verified acoustic hallucinations. Gain and loss should be assessed jointly before treating subset selection as useful recovery. No threshold was adjusted after these measurements.

Interpretation (hypothesis): preprocessing and label decoding can dominate apparent spatial-feature failure. Complementary directions and substantial losses motivate jointly testing selection and verification. Angular bins contain only 2–9 recordings with room, activity and geometry confounding; they show no simple monotonic collapse or causal advantage of more microphones. Evidence is retained in phasecoder_locata_transfer/analysis/summary.json, frame records, success matrices, five figure bundles and locata_transfer_validation.json. Every standalone subset is charged full eight-channel gain extraction. This offline gain uses future samples; the CPU costs are not GPU or streaming latency.

## Full LibriCSS qualified NSD component and candidate-prior audit

Research question: how does the available neural activity component change estimated SC misses, excess activity and the spatial action complementarity? Setup: all 6 dev / 54 test LibriCSS recordings, real Kaldi 10 ms FBANK, author i-vector extractor, estimated SC priors only, fixed 800-frame windows / 100-frame hop and 0.5 threshold. The existing four-slot session adapter and checkpoint are unchanged. Prior two development frontend, neural probabilities and stitched outputs reproduce bit-for-bit. The NSD tensors belong to the public SC checkpoint; their independent RTM training role is unverified. This is an expanded qualified-component evaluation, not full MCA, and earlier SC/spatial test outputs had already been inspected.

Quantitative evidence: 35,959 actual neural windows over 60 recordings, 5,023 fixed-initial-ID utterance records, and 60 new independent NIST score comparisons. Test DER changes from 18.628% to 26.230%; paired difference +7.602 percentage points (95% nine-parent CI +7.096 to +8.082). It recovers 0/301 initial <5%-coverage misses to >=50%, while 8 previously >=50%-covered utterances fall below 50%. Complete fixed-ID speaker misses change 9 to 9. These thresholds are unchanged, and coverage alone is not speech intelligibility.

![nsd_full_failure_and_damage](../figures/nsd_full_failure_and_damage.png)

All LibriCSS records, original SC estimated priors and unchanged qualified four-slot NSD session adapter. *The NSD branch of the published SC checkpoint is not verified as the independently trained RTM or MCA model. Left: zero-collar overlap-including DER with stage-optimal assignment. Right: original session IDs fixed, recovery <5% to >=50% activity recall, damage >=50% to <50%. These are activity outcomes, not recovered words. Test has nine parent sessions; bootstrap intervals and detailed time ledgers accompany the figure in nsd_full_cohort/summary.json.

Among 299 post-processing test utterance misses, 95 have no initially mapped identity, 160 have zero selected-window support, and 44 remain missed despite selected support. Thus 255/299 misses encounter structural identity/window gates. This is a component-path attribution, not proof of a unique acoustic cause for the remaining posterior rejections. Duration, speaker activity, overlap, concurrency, insertion and reappearance strata retain sample counts and parent-cluster intervals in failure_conditions.jsonl.

Risk/cost evidence: false-alarm speaker-time changes 435.576 to 3613.265 s. Fixed-ID correct speaker-time gained/lost is 744.199/132.481 s. Successful additional frontend+NSD work takes 1839.276 s across the 54 test recordings; model time is separately 458.091 s and maximum PyTorch allocated memory 0.549 GiB. Additional wall time includes process/model startup, but excludes previous SC, ASR and scoring. SIGTERM-interrupted attempts were preserved and rerun unchanged in smaller batches; their unmeasured elapsed time is excluded. These are successful-action costs, not failure-inclusive pipeline latency. Allocated memory is not device-wide peak, and FLOPs remain unmeasured.

Complementarity: three fixed channel subsets of the original statistical spatial predecessor plus the qualified NSD action produce a complete 301-by-4 initial-miss matrix. The observed best fixed action is channel7 with 150 recoveries; the per-utterance GT-aware union is 150, gap 0. The oracle uses evaluation labels, ignores damage elsewhere and compute, and is not a selection policy. This matrix contains component/subset actions, not four full trained baselines.

![nsd_spatial_recovery_complementarity](../figures/nsd_spatial_recovery_complementarity.png)

All301initial SC test misses, fixed original speaker assignment and coverage thresholds. Blue means activity coverage reaches50%; gray means it does not. Actions are three microphone subsets of the same statistical WPE/cACGMM predecessor and one qualified SC-checkpoint NSD component (*), not four full reproduced models. Right: total recovered and hatched unique recoveries; the vertical line is the per-utterance GT-aware union, which ignores compute and possible damage to other utterances. Raw matrix and parent-cluster confidence intervals are retained.

Measured compute replay extends the same 11 budget fractions and 50 fixed random seeds to four actions, with at most one whole-recording action per recording. There are 132 non-random and 550 random policy outcomes. At half the defined maximum-action budget, the dynamic oracle recovers 137 utterances versus 129 for the best fixed-action oracle (channel7), a gap of 8. Both use GT recording selection; this isolates action choice from oracle triggering. At full budget the recording-action oracle reaches 150, compared with the unconstrained per-utterance union 150. The two action granularities must not be conflated. Costs include successful measured actions and the shared feature pass, while the unavailable failed-attempt duration and feature startup remain excluded. Future action costs are known in this offline replay. This does not establish a deployable scheduler or novel policy.

![nsd_spatial_compute_recovery](../figures/nsd_spatial_compute_recovery.png)

Exploratory offline replay on 54 test recordings: one whole-recording action selected from statistical spatial refinement with 2/4/7 channels or the qualified NSD branch of the SC checkpoint (*), not four complete models. Budgets charge measured successful action costs, the entire shared audio-only margin-feature pass, and measured heuristic selection. Fixed means input-plan order, not physical chronology. Low-margin rules and 50 seeds are reused unchanged; random bands are seed percentiles, not population intervals. Both right-panel oracle curves use GT recording selection, isolating action-choice gain. Exact integer optima use minimum-damage/cost ties. Oracle solver time is retained as analysis overhead. Future costs are known in replay, failed-attempt time and feature startup are unmeasured, and ASR/FLOPs/deployed latency are not claimed.

![nsd_spatial_pareto_damage](../figures/nsd_spatial_pareto_damage.png)

Observed cost–recovery frontiers of the evaluated four-action policy/grid choices; lower charged cost and higher recovery define non-dominance, without a damage constraint. This does not enumerate every feasible schedule. Oracle and non-oracle choices are separated. Right: all measured heuristic/random choices, including poor outcomes, with >=50%-to-<50% activity-coverage damage on a symlog scale linear below 10. This is activity damage, not lexical false recovery or acoustic hallucination. Repeated seeded choices are not independent population samples. The exact no-coverage-damage oracle is retained separately in the source results.

Eqs. 10–13 follow-up: all 60 recordings' actual saved cACGMM frequency means were combined on the exact sample partition and filtered by estimated NSD overlap. No TF masks were reconstructed from averages. Test candidate correct-solo precision changes 84.90% to 85.04%, retaining 18756.554 s of 18808.168 s initial correct-solo candidate time. Estimated overlap precision/recall are 2.81%/1.30%. These are label-quality diagnostics for adaptation input, not a clean-source dataset, NSD-initialized spatial run, synthesis, adaptation or KD training result.

![adaptation_full_prior_quality](../figures/adaptation_full_prior_quality.png)

Candidate-prior composition on every LibriCSS recording, using unchanged Eq10–13 threshold/alignment settings and actual frequency means retained from original cACGMM masks. The estimated NSD overlap detector is the SC-checkpoint branch with a qualified four-slot adapter, not verified independent RTM. Correct-solo, target-present overlap, wrong identity and silence are disjoint GT-audit categories with initial session IDs frozen. Labels above bars give total candidate speaker-minutes; filtering can improve purity while discarding useful solo time. These candidates are not clean waveforms, completed adaptation or KD training.

Interpretation and alternative explanations: these outputs quantify the miss/false-activity trade-off of the available component under inherited identities. They cannot attribute failure to the paper-trained MCA system, because the independent RTM/MC weights and full training chain remain unverified. Initial identity omission, four-slot window selection and domain mismatch remain possible mechanisms. A new system would need to demonstrate actual new-identity/lexical recovery and preservation under comparable measured costs. Supporting files: nsd_full_cohort/summary.json, nsd_full_utterances.jsonl, speaker_time_ledgers.jsonl, nsd_spatial_success_matrix.csv, adaptation_full_cohort/summary.json and nsd_full_validation.json. The current findings are component observations with those explicit limits.

## Adaptation-data synthesis: duration, fragmentation and contamination

Research question: do the executed spatial/NSD pseudo-labels supply sustained single-speaker material for the paper adaptation stage? Setup: the unchanged estimated Eq.10–13 priors from all 6 dev / 54 test LibriCSS recordings. A disclosed downstream rule selects maximal runs with exactly one active spatial identity, then samples ten runs per estimated speaker without replacement. There is no minimum-duration filter, hole filling or GT selection. Original JSALT give_timing is executed with its default overlap/silence values. The paper does not specify these exact sampling/grouping details, so this is a qualified Eq.14 implementation, not the released NOTSOFAR training recipe.

Actual execution: 25,026 seven-channel mixtures, 240.292 hours, with at least four hours per recording. All 387,542,566,768 float32 bytes were actually rendered and hashed. Exact original sample ranges, channel order, shared shifts and addition order are retained in replay recipes; the first waveform per recording is also saved losslessly as FLOAT WAV. Repeated material is not stored as a 387 GB duplicate corpus. No clean acoustic reference, new microphone position, normalization or quantization is introduced.

![mca_adaptation_candidate_audit](../figures/mca_adaptation_candidate_audit.png)

LibriCSS test-component audit after Eq.10–13 pseudo-label generation. Left: exact empirical duration distributions of mutually exclusive candidate runs and ten uniformly sampled runs per estimated speaker (without replacement; shortages retained). No length filter or ground-truth selection is applied. Right: disjoint label-quality categories using the initial session speaker assignment, scored only after generation. Error bars show correct-solo parent-bootstrap 95% intervals (nine parents, 2,000 draws); all category intervals are stored in the source table. Correct-solo means annotation-supported single-speaker activity, not an acoustically clean reference. All 60 recordings have at least four hours of actual seven-channel Eq.14 synthesis, with original JSALT timing defaults and explicitly local grouping choices. This is not completed MCA training or a failure claim about the paper-trained system.

Quantitative evidence: test sampling retains 4,320 segments from 433 estimated speaker slots. One slot has no exclusive candidate and remains explicitly absent. The sampled median duration is 144 ms; 1,593/4,320 are shorter than 100 ms. Only 54/433 slots have ten candidates of at least one second before sampling. Correct-solo annotation coverage is 89.73% (95% nine-parent interval 88.43–90.86%); target-present overlap 8.77%, wrong identity 1.39%, and silence 0.10%. Correct-solo is an activity-label audit, not proof of acoustically clean speech. Parent bootstrapping accounts for repeated recording conditions; these intervals condition on the fixed sampled pool.

Interpretation: four hours of generated audio does not imply four hours of distinct, reliable adaptation speech. Repeated short fragments and residual overlap must be measured before claiming a useful adaptation corpus. The observed candidate/sample difference is descriptive, not an optimized selection gain. Existing-component insufficiency: the available NSD gate and spatial prior do not ensure sustained pure segments. System implication is a hypothesis: candidate continuity and independent verification may matter alongside activity confidence. Alternatives include uncertain SC-branch training history, cell-boundary alignment and domain mismatch; no causal claim about the trained MCA model is established.

KD implementation: the reusable trainer executes literal Eq.15 and Eq.16, frozen teacher evaluation, student training, Adam at 1e-5, alpha 0.005, complete-epoch accounting and per-epoch model/optimizer/RNG checkpoints; its default is five epochs. A separate real-input contract executes one update in the full original 531-tensor NSD architecture in 0.306 s with peak allocated memory 2.226 GiB. Exact state hashes prove that the teacher is unchanged and the student changes. Both copies use the SC checkpoint solely for this contract, and labels are estimated initialization activities. This is not the paper-trained teacher, not five epochs, and not training on the synthesized corpus. The original independently trained RTM/MC and teacher remain missing; no adapted-model accuracy is reported.

A further integration check feeds the first actual generated development waveform through the native author Kaldi/i-vector chain: 4,202 real FBANK frames and eight real speaker enrollments. One full 800-frame/four-stream window executes a second original-NSD KD update with synthesis-derived pseudo-labels. The reference-channel PCM16 cache is sample-exact (zero quantization error). Teacher remains unchanged and student changes. This connects generation, features, enrollment and the optimizer for one example; it does not establish full-corpus training, the specially trained paper teacher or adapted accuracy. The initial CPU-only interpreter attempt is retained; the CUDA run completes.

Evidence: docs/mca_adaptation_synthesis.md; configs/mca_adaptation_synthesis.json; candidate_quality.jsonl; per-recording selected_segments.jsonl / recipes.jsonl / rendered.jsonl; mca_synthesis_validation.json; mca_kd_contract/summary.json; mca_synthesis_integration/summary.json. Every complete generated waveform passes independent re-summation and hash checks. Original seven-baseline and full A–E completion limits remain.

## Follow-up: native adaptation features and connected PATSE

All 60 LibriCSS recordings now have actual generated-waveform native Kaldi feature extraction: 25,026 mixtures, 86,455,081 frames, and 203,704 original 800-frame / 400-hop training windows. Independent validation checks waveform and feature provenance, every window and enrollment ordering. The 2,100 common development examples have bitwise-identical features and labels under both enrollment profiles. No resampled feature concatenation substitutes for waveform feature extraction.

The per-mixture i-vector profile succeeds on 2,100 development mixtures and fails on all 400 mixtures of development recording 003 because at least one pseudo-speaker has no usable enrollment. Failed enrollment is not replaced by a zero or invented vector. The complete 25,026-mixture profile instead reuses the corresponding source-session estimated i-vectors; this is an explicit enrollment difference, not an established original-paper recipe. The five-epoch KD driver requires an independently trained teacher and retains original loss terms and full windows. That training is not complete: the available copied SC initialization is not accepted as an independent teacher. Test-derived adaptation features remain recording-local and cannot be pooled into a global supervised training corpus. Evidence: docs/mca_native_adaptation_features.md and results/logs/adaptation_features_validation.json.

PATSE now has a connected 27,660,971-parameter reconstruction: strict original TIGER encoder/FFI backbone, MCFF, all-pair DOA-guided bandwise spatial attention, FiLM conditioner and a single-target gated complex-mask decoder. A real four-second, four-channel LOCATA input produces shape [1, 64000] and finite gradients through the connected modules. The measured midpoint direction is explicitly oracle. Changing it to its opposite changes the output by maximum 0.00544225; this is conditioning sensitivity, not localization or extraction quality. Original FFI activation recomputation is bitwise forward/backward equivalent under restored dropout RNG.

Unpublished convolution widths/kernels and attention details are explicit reconstruction choices. The target head removes the original across-source sum-to-one constraint, which would force a one-source mask to reproduce the mixture; it is newly initialized, not a trained PATSE checkpoint. The optimizer probe minimizes output energy only to check graph connectivity because this fixture lacks a verified aligned target. It is not Eq.12–14 supervised training. No separation score is claimed. Peak allocation and runtime are preserved but shared-GPU execution is not a controlled efficiency comparison. Evidence: docs/specs/patse.md, patse_connected_network_validation.json and patse_checkpointing_parity.json.

A separate complete-recording software run executes two 4 s windows with 2 s overlap and retains all 87,190 resampled input samples, including the tail omitted by localization frames. Fixed target identities are concatenated without permutation matching. Midpoint overlap cuts and right zero padding are explicit unpublished seam choices. Every real output sample is covered exactly once. This closes chunk plumbing, not trained extraction, VAD or ASR evaluation. Evidence: results/metrics/patse_session_validation/.

## Follow-up: RAISE original model access and executed paths

Stable Audio Open 1.0 access is now authorized and its pinned original checkpoint was strictly loaded. The actual 50-step, CFG 7 backend generated [220500, 2] samples at 44,100 Hz. The official configured sample length is used with a five-second condition, then the first five seconds are retained; the sampler/trim choice is disclosed. The float WAV is retained without clipping (peak absolute sample 1.555). Runtime including load was 45.74 s in a shared-GPU component test. Semantic fidelity and dataset accuracy were not measured.

An explicit IMAGINE component fixture also ran original Qwen candidate validation and contextual inference. Requested branch IMAGINE; effective branch DIRECT; generated references 0. Recorded fallback: JSONDecodeError: Expecting property name enclosed in double quotes: line 1 column 3 (char 2). The response is retained verbatim rather than repaired using the answer key. This fixture tests the control flow; it does not execute the GPT router or establish an IMAGINE accuracy gain. The reconstructed prompts, strict parser and 128-token candidate limit may contribute to this failure, so it cannot be assigned solely to the model.

The original SAM-Audio-large EXTRACT component actually executed after an original Qwen target description. Effective branch EXTRACT; extracted RMS 0.0583197; output 768,000 samples at 48,000 Hz. Target-plus-residual relative mixture error 0.25899 is a consistency diagnostic, not a separation-quality score. Original Qwen reasoning consumed the selected evidence. No answer key was read, router call was made or dataset accuracy claimed. The exact full-weight placement, original DiT numerical parity, configuration choices, stage runtimes and output hashes are saved in raise_extraction_validation. Float32 CPU offload preserves all original DiT blocks; external optional rankers/span models are not used by the explicitly selected one-candidate/no-predicted-span path. RAISE does not specify these SAM settings.

### Diagnostic case: energy acceptance does not certify correct reasoning

Research question: does accepting non-silent extracted audio ensure correct downstream reasoning? Setup: the fixed, text-rule-selected 16-second component fixture; the answer key was accessed only after inference completed. Quantitative evidence: RMS 0.05832 exceeds the disclosed 0.01 gate, but the final answer is 'Phone notification' and the released reference is 'Lie detector'. The original DIRECT response is also incorrect. Therefore this is neither recovery of a correct answer nor damage to a previously correct one. One case establishes a counterexample to a guarantee, not a population failure rate.

![raise_extraction_single_case](../figures/raise_extraction_single_case.png)

Original input, original SAM-Audio-large target and residual for one fixed 16-second MMAR software fixture. Waveforms share a common amplitude scale; spectrograms share a fixed power scale. Display spectra average measured 512-sample STFT power into 64 frequency and 200 time groups after shared 16 kHz analysis resampling; model extraction used 48 kHz. The Qwen target description was 'The sound is that of a phone notification.'. The RMS gate accepted the target (0.0583 > 0.01), but final QA answered 'Phone notification' while the released reference is 'Lie detector'. This is a counterexample to treating an energy gate as a guarantee of task correctness, not an estimate of false-recovery rate. No aligned clean source or speaker timeline exists for this question; acoustic hallucination and separation quality are not labeled. The original DIRECT response was also incorrect. The GPT semantic router was not evaluated.

Interpretation and system-design hypothesis: energy alone verifies non-silence; a future verification module may need independent checks of target relevance and downstream evidence. Existing-method insufficiency here is limited to that gate, not a demonstrated failure of full RAISE: the GPT router was not run. Alternative explanations include the reconstructed prompt, the upstream Qwen description, the unconfirmed SAM configuration and ambiguity of the original question. No clean-source, source-activity or hallucination annotation exists. The figure is a measured acoustic diagnostic, not a ground-truth separation assessment. Supporting data: results/failure_analysis/raise_extraction_case/analysis.json and plot_inputs.npz.

## Follow-up: full-size Beyond DER local training

The full 13,147,905-parameter EEND-TA reconstruction is trained on 128 actual MCoRec/NOTSOFAR train recordings with 61 separate development recordings. Baseline and hybrid alpha=1 use identical seed, data and 150-epoch budgets. The alpha=2 continuation starts from the averaged alpha=1 model and has an additional 150-epoch budget; it is not an equal-total-compute comparison. Original 80,000-hour pretraining is absent. Full-record feature caching and per-record gradient accumulation are explicit local implementation choices. These runs are supplementary local training, not the original pretrained experiment.

Workflow state at report generation: finished / completed_local_training_and_evaluation. Exact commands and timestamps are retained in results/logs/beyond_der_local_workflow.json and per-stage receipts. Waiting or running states do not certify completed training, convergence, testing or analysis.

Execution interruption: the alpha=2 stage stopped after epoch 83. The separate continuation restores the saved model, optimizer, training generator and CPU/CUDA RNG states, and verifies the same 189 cached feature/label tensors before epoch 84. Interrupted and resumed supervisor receipts are retained separately; no successful exit is invented for the interrupted process. A complete 150-epoch trace and successful continuation/evaluation receipts are required for the results below. Bitwise equivalence to an unexecuted uninterrupted run is not asserted. Details: results/logs/beyond_der_training_interruption_audit.json.

Before held-out inference, configs/beyond_der_local_evaluation.json freezes recording selection, thresholds, averaging and scoring. The intended test cohort is 129 NOTSOFAR meetings and 54 LibriCSS recordings; MCoRec test labels are unavailable. Diarization uses session-level assignment, zero collar and included overlap; EEND inputs use explicit arithmetic mono downmix. No clean reference or spatial label is invented. Only finished evaluation/analysis artifacts can support numerical results.

![beyond_der_local_learning_triple](../figures/beyond_der_local_learning_triple.png)

Complete 150-epoch development trajectories for local full-size EEND-TA training on 128 training recordings and 61 separate development recordings. Squares identify the ten lowest-development-DER checkpoints retained for averaging; no Test metric selects a checkpoint or stopping time. Count MAE uses estimated first-stop counts. Hybrid alpha=2, when present, has an additional alpha=1 warm-start stage and therefore more total training. One seed is shown; lines are measured epoch values, not confidence bands. The original 80,000-hour pretraining is unavailable. Objective-specific training losses are retained in the CSV and are not compared as a common performance scale.

| Objective | Best single Dev DER | Averaged Dev DER | Change |
| --- | --- | --- | --- |
| baseline | 68.52% | 80.19% | 11.66 points |
| hybrid_alpha1 | 61.91% | 63.93% | 2.03 points |

Post-hoc Dev-only diagnostic: all 61 cached development feature/label tensors reproduce their original hashes, and both selected single-checkpoint DER values reproduce the saved training validation exactly. Averaging is therefore an observed contributor to poorer local predictions, not assumed benign. This does not isolate BatchNorm, weight trajectory or pretraining as the mechanism. The frozen averaged Test predictions and checkpoint-selection policy are unchanged; no better-looking Test variant is substituted. Missing original pretraining and the explicit local batch/frontend choices remain confounds for attributing these results to the published method. Supporting file: averaging_diagnostic_baseline_hybrid_alpha1.json.

### Completed local comparison: triple

| Dataset | Objective | Sessions | DER | 95% cluster CI (%) | Count MAE |
| --- | --- | --- | --- | --- | --- |
| notsofar | baseline | 129 | 95.35% | [93.95, 96.70] | 1.519 |
| notsofar | hybrid_alpha1 | 129 | 72.23% | [70.47, 73.96] | 3.349 |
| notsofar | hybrid_alpha2 | 129 | 70.42% | [68.72, 72.08] | 3.349 |
| libricss | baseline | 54 | 91.34% | [90.03, 92.68] | 3.056 |
| libricss | hybrid_alpha1 | 54 | 80.06% | [79.14, 80.79] | 1.981 |
| libricss | hybrid_alpha2 | 54 | 81.67% | [80.12, 82.98] | 2.093 |

notsofar: 26231 baseline activity misses; oracle activity recovery 9598, observed best fixed 9339, gap 259. Each independent diarizer receives its own session-level GT assignment for analysis only. These are activity recoveries, not verified words or source extraction.

libricss: 3812 baseline activity misses; oracle activity recovery 663, observed best fixed 578, gap 85. Each independent diarizer receives its own session-level GT assignment for analysis only. These are activity recoveries, not verified words or source extraction.

![beyond_der_local_triple_performance](../figures/beyond_der_local_triple_performance.png)

Held-out local training comparison of full EEND-TA reconstructions. All models use 150 epochs per stage; alpha=2 warm-starts alpha=1. The original large-scale pretraining is unavailable. Stacks separate missed speech, false alarm and confusion; whiskers show 95% parent-cluster bootstrap intervals for pooled DER. Zero collar, overlap included, estimated count. These are not reproduced original-paper benchmark scores.

![beyond_der_local_triple_speaker_duration](../figures/beyond_der_local_triple_speaker_duration.png)

Failure strata for the locally trained full EEND-TA objective comparison. Speaker miss means zero correctly mapped speech across a recording; utterance miss means mapped activity recall below 5%. Error bars are 95% cluster bootstrap intervals over all independent parent sessions. The CSV includes every bin sample count. Empty bins are not plotted. These associations do not establish causality or reproduce the original training regime.

![beyond_der_local_triple_overlap](../figures/beyond_der_local_triple_overlap.png)

Failure strata for the locally trained full EEND-TA objective comparison. Speaker miss means zero correctly mapped speech across a recording; utterance miss means mapped activity recall below 5%. Error bars are 95% cluster bootstrap intervals over all independent parent sessions. The CSV includes every bin sample count. Empty bins are not plotted. These associations do not establish causality or reproduce the original training regime.

![beyond_der_local_triple_counting](../figures/beyond_der_local_triple_counting.png)

Speaker-count error from the first-stop existence decoder, distinct from the number of output streams containing active frames. Estimates use the frozen 0.5 threshold without reference speaker counts. Whiskers are 95% parent-cluster intervals within each count stratum. LibriCSS has eight reference speakers in every recording, so it cannot establish a trend across speaker counts. Sample counts and intervals are retained in the CSV.

Additional failure ledger: 195 condition/profile rows cover total and concurrent speaker counts, utterance length, overlap duration, first appearance, insertion time and reappearance gap. Every eligible reference utterance is accounted for in each applicable partition. The original error definitions and predictions are unchanged. These extra descriptive bins were defined after the initial Test comparison and are explicitly exploratory, not pre-registered causal tests. Rates, sample counts and parent-cluster intervals are saved in results/failure_analysis/beyond_der_local_triple/conditions.csv. No unavailable SNR, source-location or ASR labels are filled in.

### Local observation: DER and counting can disagree

Research question: does reducing diarization error imply better speaker discovery? Setup: the identical local training and held-out cohorts above; comparison of frozen outputs without retuning. Quantitative evidence below is the paired change relative to the decoupled objective, with 95% parent-cluster intervals. Negative DER and negative count-MAE changes are favorable.

| Dataset | Objective | DER change (points), 95% CI | Count MAE change, 95% CI |
| --- | --- | --- | --- |
| notsofar | hybrid_alpha1 | -23.11 [-25.07, -21.23] | 1.83 [1.74, 1.92] |
| notsofar | hybrid_alpha2 | -24.92 [-26.91, -22.96] | 1.83 [1.74, 1.92] |
| libricss | hybrid_alpha1 | -11.28 [-12.58, -9.91] | -1.07 [-1.31, -0.81] |
| libricss | hybrid_alpha2 | -9.66 [-11.13, -8.32] | -0.96 [-1.30, -0.59] |

Interpretation: alpha=1 lowers time-weighted DER in both datasets, yet increases count error in NOTSOFAR and decreases it in LibriCSS. The NOTSOFAR comparison is a counterexample to treating lower DER as sufficient evidence of better counting. Reduced missed time coexists with increased false alarm and confusion. Supporting figures: the performance and counting panels above; full error-component differences and count distributions are retained in results/observations/beyond_der_local_triple.json.

Why a DER-only criterion is insufficient: it does not directly constrain recording-level count error or identity discovery. System-design hypothesis: evaluate missed identities, count calibration and confusion jointly before defining a recovery trigger. This is not evidence that the original pretrained Beyond DER method is deficient. Alternative explanations include missing pretraining, reconstructed frontend/batch choices and the independently observed checkpoint-averaging degradation. Intervals describe corpus sampling for one seed, not training variability or simultaneous multiple-comparison coverage. LibriCSS has only nine independent parents. No scheduler novelty, lexical recovery or causal mechanism is established.

### Exploratory confidence diagnostic: ordered existence queries

The saved nine existence probabilities per recording are graded against ordered count targets: rank k is positive when the reference count is at least k. This does not test confidence in a word, separated source or correctly assigned identity. Ten equal-width bins were added after the initial Test comparison; no prediction threshold or policy is retuned. Bootstrap draws keep all correlated queries within their recording and parent session.

| Dataset | Objective | Recordings | Brier score, 95% CI | 10-bin ECE |
| --- | --- | --- | --- | --- |
| notsofar | baseline | 129 | 0.149 [0.136, 0.163] | 0.185 |
| notsofar | hybrid_alpha1 | 129 | 0.309 [0.289, 0.328] | 0.346 |
| notsofar | hybrid_alpha2 | 129 | 0.364 [0.343, 0.384] | 0.391 |
| libricss | baseline | 54 | 0.259 [0.246, 0.272] | 0.328 |
| libricss | hybrid_alpha1 | 54 | 0.159 [0.132, 0.188] | 0.221 |
| libricss | hybrid_alpha2 | 54 | 0.189 [0.154, 0.224] | 0.234 |

![beyond_der_local_triple_calibration](../figures/beyond_der_local_triple_calibration.png)

Post-hoc reliability of saved ordered speaker-existence probabilities from the locally trained EEND-TA models. Each recording supplies nine queries, including the stop slot. Labels indicate whether the reference speaker count reaches that query rank; no reference counts entered inference. Points show ten equal-width probability bins and 95% parent-cluster intervals on observed frequency, preserving within-recording query dependence. Empty bins are omitted; counts are in the CSV. No thresholds were retuned. LibriCSS always has eight reference speakers. This diagnostic does not calibrate lexical recovery or reproduce the original 80,000-hour-pretrained model.

Calibration depends on dataset and objective in these local runs. The observed discrepancy motivates checking confidence against the intended decision before using it as a recovery trigger; it does not validate a confidence-based scheduler. ECE is descriptive and bin-dependent. LibriCSS always has eight reference speakers, so its reliability diagram cannot establish generalization across counts. Original pretraining, one-seed and reconstruction limits still apply. Raw query probabilities, targets, bin support and source hashes are retained in results/metrics/beyond_der_local/calibration_triple.

## Supervised implementation follow-up on the single RTX 5080

These additional checks close training-code gaps. They do not add held-out results, establish original-paper reproduction, or support new research observations. Full architectures are retained. GPU allocation includes software-verification overhead and is not a controlled model-efficiency comparison.

| Complete architecture | Parameters | Peak allocation | Software-test input |
| --- | --- | --- | --- |
| SpatialNet Small | 1,772,660 | 2.385 GiB | Real aligned sample |
| SpatialNet Large | 8,411,428 | 5.303 GiB | Real aligned sample |
| PATSE reconstruction | 27,660,971 | 3.450 GiB | Analytic non-speech fixture |

### SpatialNet: original supervised loss, resume and full input coverage

The complete 16 kHz, seven-channel Small and Large models execute original PIT source-aggregated SDR, batch2 of four-second inputs, Adam0.001 and norm5 clipping. The released NOTSOFAR sample supplies aligned direct-plus-early targets, including one truly empty output stream. Three supervised updates, original-versus-recomputed gradient parity, bitwise next-update optimizer/RNG resumption and strict checkpoint reload passed. All160,000 input samples survive four-window continuous inference. The sample is not the paper direct-path LibriCSS corpus; no separation quality is scored.

The driver retains the original LibriCSS simulator/sampler, per-epoch LR decay0.99, and ten consecutive checkpoints ending at the best validation epoch. The original session0 ASR worker was missing at this historical contract-check stage; its subsequently completed integration is documented in the following section. Clean train100/360 speech, REVERB noise and the gpuRIR corpus remain unavailable locally. Kernel order follows the paper while normalization follows released defaults, with that uncertainty explicit. Evidence: spatialnet_supervised_contract_small_v3 and spatialnet_supervised_contract_large.

### PATSE: connected Eq12-14 optimization and strict supervision

A supervised PT+FT driver now consumes hash-pinned aligned four-channel audio, target, activity and verified geometry, with disjoint Train/Dev identities. Missing labels are rejected. Full-network Eq12-14 differentiation, Adam5e-4, checkpoint and next-update restoration ran on analytic plane waves with known geometry; this is explicitly not speech or room-simulation training. The observed parameter comparison was bitwise equal. Original CUDA adaptive-pooling/attention backward can be nondeterministic, so warnings and FP32 tolerances are retained instead of asserting a universal guarantee.

Unchanged TIGER computes but never consumes its last local/global fusion output: exactly18 parameter tensors have no gradient. A separate upstream test confirms this set; all weights remain and all connected gradients are checked. Optimizer, batch/epsilon/clipping, dev selection and unpublished architecture choices are disclosed reconstruction decisions. The original50h/6h corpus, complete speech training and VAD/ASR evaluation remain missing. Evidence: patse_supervised_contract_v3; failed earlier runs are retained.

Historical verification: 113 unit tests passed, with source/audio/checkpoint hashes retained at the recorded source snapshot. Subsequent changes and current tests are audited separately below. No performance figure or Observation is generated from these software fixtures. The seven-baseline original-reproduction status remains incomplete.

## Original LibriCSS ASR and NSD-initialized spatial follow-up

This extension closes specific processing/evaluation-code gaps. It does not provide original trained SpatialNet or MCA results. The historical results above remain unchanged, including failed and negative outcomes. Full seven-baseline reproduction is still incomplete.

Additional split audit: the official LibriCSS development/test recording partition shares 430 original source-utterance IDs and 31 speakers;946 of4,479 test utterances use a source ID present in development. Predictions and frozen settings are unchanged. Parent-session bootstrap intervals throughout this report condition on the released reused-source corpus and do not establish unseen-source generalization or independence of underlying speech. Earlier references to independent parent clusters mean recording groups only. The exact source-ID and test-parent overlap audit is results/metrics/libricss_source_reuse.json.

### Original ASR and SpatialNet validation integration

The exact LibriCSS author AM/LM archive is downloaded and hashed. The unchanged 20,944,520-parameter, three-layer bidirectional 512-unit LSTM, original 80-dimensional fbank and priors run with the original Kaldi graph, decoding parameters and large-LM rescoring. The callback processes seven-channel oracle utterances through a SpatialNet checkpoint and scores both output streams. Two real utterances completed the checkpoint-to-ASR contract; fixture/subset results are rejected for epoch selection. Original speech/noise/RIR training and completed optimization remain missing. Current libraries, binary IO bindings, explicit random batch order and float32 separated WAV encoding are documented differences.

| Raw channel0 ASR | Utterances | Word errors / reference | WER |
| --- | --- | --- | --- |
| Dev: session0 | 544 | 2695 / 10798 | 24.96% |
| Test: sessions1–9 | 4479 | 25550 / 96585 | 26.45% |

The dev-only decoder choice, LM weight 15 and insertion penalty 0.5, is frozen before test. Test 95% nine-parent bootstrap interval: [24.36, 29.35]%. Exactly 650 utterances have zero word errors. Original oracle boundaries are provided; no diarization or recovery decision is evaluated. All 5,023 dev/test token-error counts agree with the unchanged author utt_wer scorer. The author reporter instead has cumulative-per-setting totals and raw-ID prefix collisions (45 dev, 374 test); exact IDs and independent dev minima correct those reporting defects. Ordered-grid cumulative diagnostics isolate only the first defect, with exact IDs already fixed.

![libricss_original_asr_overlap_conditions](../figures/libricss_original_asr_overlap_conditions.png)

Original LibriCSS 80-dimensional fbank/BLSTM/large-language-model ASR on raw physical channel 0, all 4,479 test oracle-bounded utterances across 54 recordings. Decoder weight 15 and insertion penalty 0.5 were fixed on session 0 before test decoding. Error bars are 95% parent-session bootstrap intervals with all nine test parents and 2,000 draws; n counts utterances. These intervals condition on the released corpus: 430 source utterance IDs and 31 speakers occur in both official dev and test partitions, so unseen-source generalization is not established. Exact ID matching and independent per-setting dev totals correct documented author reporting bugs, while the actual author token scorer independently validates word-error counts. These are raw-input ASR errors, not separation or diarization results. Overlap describes the complete annotated utterance and does not identify a causal mechanism.

![libricss_original_asr_overlap_error](../figures/libricss_original_asr_overlap_error.png)

Original LibriCSS 80-dimensional fbank/BLSTM/large-language-model ASR on raw physical channel 0, all 4,479 test oracle-bounded utterances across 54 recordings. Decoder weight 15 and insertion penalty 0.5 were fixed on session 0 before test decoding. Error bars are 95% parent-session bootstrap intervals with all nine test parents and 2,000 draws; n counts utterances. These intervals condition on the released corpus: 430 source utterance IDs and 31 speakers occur in both official dev and test partitions, so unseen-source generalization is not established. Exact ID matching and independent per-setting dev totals correct documented author reporting bugs, while the actual author token scorer independently validates word-error counts. These are raw-input ASR errors, not separation or diarization results. Overlap describes the complete annotated utterance and does not identify a causal mechanism.

Post-hoc source-reuse sensitivity, with the same frozen predictions: 3533 test utterances whose source IDs are absent from dev have WER 26.87%; 946 using dev source IDs have WER 24.84%. This descriptive partition is not a new untouched benchmark: speakers can still recur, source distributions differ, and every pair of test parent groups shares some source utterance IDs. The primary official-split score remains unchanged.

Executed ASR workload: 1784.7s for 33749.7s of oracle-bounded waveform input, RTF 0.0529. This includes all 33 audit decoder outputs, not only the selected condition; CPU ASR overlaps GPU spatial processing. It is not an isolated speed comparison or continuous-session RTF. No FLOP count is invented.

### Observation: a fully executed NSD-to-spatial component path

Research question: does the paper spatial processing order recover initial activity misses under the available qualified NSD checkpoint? Setup: all 6 dev/54 test recordings; frozen actual NSD outputs initialize unchanged author float64 WPE/cACGMM;90s/45s windows, posterior frequency/overlap means before a 0.2 threshold, and 0.5 NSD overlap gating. Figure 1(c) is the NSD→long-term spatial path. GSS+RC in Figure 1(b) is a separate initializer, not a required extra embedding-reclustering stage inside this path. This corrects an earlier imprecise remaining-work description. The actual NSD checkpoint is still not verified independent RTM.

Figure 1(d) channel fusion is also implemented as an arithmetic mean of native-time aligned channel probabilities before thresholding, with strict identity/support checks and independent execution of the unchanged author fusion function in tests. Seven actual channel-specific Kaldi/i-vector/NSD paths completed on one full development recording. This separate raw-input diagnostic has no preceding WPE and no adapted RTM; it does not replace the frozen NSD initialization used in the 60-recording experiment. Newly generated Kaldi intermediates are preserved with verified lossless gzip roundtrips and an explicit restoration command; original datasets are unchanged.

| Cohort | SC DER → pipeline DER | Recovered activity | Lost prior coverage |
| --- | --- | --- | --- |
| dev | 18.24% → 34.73% | 11 / 33 | 40 |
| test | 18.63% → 35.49% | 51 / 301 | 383 |

Quantitative evidence uses the unchanged 5% initial-miss and 50% recovery/damage thresholds with initial SC session identity mapping fixed. DER uses an independently optimal assignment at each stage, and all 60 new scores agree with native NIST output precision. Per-utterance records, exact speaker-time ledgers and conditional parent-cluster intervals are preserved. Interpretation is restricted to this qualified pipeline; the older SC-spatial predecessor differs in final VAD/reduction as well as initialization, so these results do not isolate an initializer effect or establish the published MCA accuracy.

![nsd_initialized_spatial_failure](../figures/nsd_initialized_spatial_failure.png)

All 54 LibriCSS test recordings: estimated SC, the qualified NSD branch (*), and that NSD output followed by the original long-term spatial model with MCA Eqs. 9–13. Left: zero-collar overlap-including DER, with stage-optimal speaker assignment. Right: initial SC identity mapping fixed; recovery is <5% to >=50% utterance coverage and damage is >=50% to <50%. No source/audio recovery is inferred. The NSD weights are not verified independent RTM. This pipeline differs from the prior SC-spatial predecessor in its final Eq. 11 reduction as well as initialization; no single-factor causal claim is made. Nine-parent bootstrap intervals are in the source summary.

![nsd_initialized_complementarity](../figures/nsd_initialized_complementarity.png)

Five component actions on the same 301 initial SC test misses, in unchanged utterance-ID order. The three channel settings belong to one statistical predecessor, NSD* is a qualified SC-checkpoint branch, and NSD*→spatial adds literal MCA spatial equations. All recovery decisions use the same initial session speaker mapping and >=50% coverage. The evaluation-label union is an analysis-only upper bound; it ignores cost and damage elsewhere. Hatched counts are recoveries unique among these five actions. This is not a seven-baseline comparison or a lexical recovery claim.

Complementarity evidence: among 301 identical initial test misses, the five component actions recover 150 in the GT-aware union versus 150 for observed best fixed channel7; oracle gap 0. Three actions are channel subsets of one predecessor, one is qualified NSD, and one is NSD→spatial. This is not five independent trained baselines, nor recovered speech/words. Unique recoveries and the full success matrix are saved. System-design implication: action diversity must demonstrate measured additional recoverability and acceptable damage; a different component name alone provides no such evidence. Alternative explanations include inherited missing identities, incomplete NSD checkpoint provenance and different posterior/VAD conventions.

Structural limit of this particular recovery contract: 95 initial misses have no initially mapped hypothesis identity, and none of the five inherited-slot actions recovers them. The corresponding fixed-identity upper bound is 206 of 301; 56 further misses remain unrecovered despite an available identity. This is a bound under the frozen mapping, not proof that the speech is acoustically unrecoverable or a bound on systems that create/reassign identities. It motivates separating identity discovery from same-slot activity repair in future experiments.

### Measured-cost replay and coverage damage

Setup: one action per recording at the same budget fractions, fixed actions, random 50 seeds, low-margin reprocessing, an audio-only channel-quality rule, and exact GT oracle choices. The quality proxy is mean per-channel 1 s energy P90/P10 contrast; it is not measured SNR. Every policy is charged the complete additional feature pass and its selected measured action costs. The dynamic oracle and best-fixed-action oracle both use GT recording selection, isolating action-choice headroom. Historical and new workloads were timed separately, with new spatial execution overlapping CPU ASR; comparative efficiency is therefore qualified, and no deployed latency claim is made.

![nsd_initialized_compute_recovery](../figures/nsd_initialized_compute_recovery.png)

Exploratory measured-cost replay over54 test recordings and five component actions. One whole-recording action is allowed. The quality heuristic chooses among 2/4/7 physical subsets using only 1 s temporal-energy contrast, not GT SNR; low-margin ordering reuses the frozen x-vector margin rule. Shared feature read/computation and measured heuristic selection are charged. Random bands are 5th–95th percentiles across 50 seeds. Right: observed nondominated grid choices, not all feasible policies. NSD* is a qualified checkpoint branch. Historical costs were measured in different runs, with new spatial execution overlapping CPU ASR; these curves are neither an isolated speed benchmark nor deployed end-to-end recovery. Oracle uses evaluation labels and known future costs.

![nsd_initialized_recovery_damage](../figures/nsd_initialized_recovery_damage.png)

All evaluated fixed, audio-quality, low-margin and random scheduling choices in the five-action replay, including harmful choices. Damage means an initially >=50%-covered utterance falls below 50% with the original SC identity mapping frozen. This coverage event is not a label for duplicate speech, acoustic hallucination or wrong words. The symlog axis is linear below 10. Repeated seed/budget points are not independent population observations.

Quantitative evidence: 704 policy/budget/seed rows. Maximum observed-grid action-choice oracle gap 8 utterances at budget fraction 0.3; full-budget gap 0. Quality choices: {'channel2': 23, 'channel7': 21, 'channel4': 10}. Coverage damage remains explicit even for policies that recover some initial misses. These rates cannot establish acoustic hallucination, duplicate speech, false lexical recovery or confidence calibration; those labels remain absent. The plots are an observed replay frontier, not every feasible schedule.

Verification at this earlier ASR follow-up: 122 unit tests, 5,023 original ASR scorer comparisons, 60 additional NIST recording comparisons, strict source/asset/output hashes, and explicit rejection of incomplete ASR training validation. Original optimization contracts are checked against their historical committed source; the only trainer delta is the new complete-session 0 validation gate. Full-original pretraining, independently trained RTM/MC/teacher, SpatialNet/PATSE supervised optimization and RAISE API routing remain unresolved. Source/commands: docs/original_asr_followup.md; evidence: results/logs/original_asr_followup_validation.json.

## RAISE durable execution and actual IMAGINE integration

This follow-up closes an execution-interface gap, not the full-agent benchmark. The prior parser rejected a complete four-candidate Qwen response solely because it used Python literal syntax. The paper does not mandate JSON. A bounded, non-executing literal parser now accepts complete descriptions while requiring object names to match the published choices in order. Missing, reordered, ambiguous and NONE candidates remain rejected. No prompt, answer key or candidate description is substituted.

| Actual execution | Result | Scope |
| --- | --- | --- |
| Strict-format prefix cohort | 3 / 3 fell back to DIRECT | Three previously exposed software inputs; retained |
| Structured producing fixture | 4 generated references; 5 Qwen audio inputs | Original 50 steps / CFG7 / 5 s generator |
| Final joint answer | 0 / 1 correct | Incorrect; not a benchmark accuracy estimate |
| Stage work / GPU allocation | 155.696 s / 10.874 GiB | Includes stage model loads and one failed attempt; excludes shared preflight/score overhead |
| Cached resumption | 22 files byte-identical | No repeated model/API stages |
| Full-agent MMAR + MMAU | 2,000 inputs prepared; 0 full-agent predictions | Actual preflight blocked by missing API authentication |

The joint model answers Heart rate monitor while the released fixture reference is Lie detector. This exposed integration fixture previously appeared in DIRECT/EXTRACT checks. The valid IMAGINE path does not establish a quality gain, acoustic hallucination, an original-paper result or a new research Observation. A missing-package failure is retained and was resolved by an explicit dependency-path launcher; the successful candidate stage survived resumption. Complete FLOAT waveforms, raw descriptions, all five-audio reasoning inputs, failed attempts, stage costs and original model identities are auditable.

Verification: 137 unit tests passed at that earlier stage. The full-cohort runner separates answer-free inference plans from post-completion grading, preserves published empty options, checks source/weight/output hashes on resume, and stops on network/OOM/backend failures. It does not convert such execution failures into algorithmic DIRECT fallback. Both full plans remain unexecuted. Original prompts, energy convention, SAM settings, additional LLM variants and the paper MMAU partition still limit fidelity. The other six baseline training/protocol requirements remain unchanged. Evidence: results/logs/raise_workflow_validation.json; commands and current primary-source release checks: docs/raise_full_workflow.md.

## Non-API implementation and reference-alignment follow-up

The user has deferred paid GPT-4o-mini routing and the dependent full RAISE benchmark. No OpenAI API request was made in this follow-up. Original seven-paper reproduction and full A-E remain incomplete; the following are verified additions, not replacements for missing training.

| Verified addition | Actual result | Limit |
| --- | --- | --- |
| Derived-cache archival | 120 files; 6.344 GB recovered | Exact decompressed SHA256; raw data unchanged |
| Reference timing audit | 1,103 dev windows; 5 fitted recordings | 0L calibration insufficient; no Test fitting |
| Independent reference check | 0 / 6 complete alignments accepted | No SI-SDR/SDR or invented source images |
| Full MC / cited MVDR | 61,086,340 parameters; 3 actual mask-loss updates | Oracle activity; software fixture, no joint NSD training |
| Current unit tests | 150 passed | Software correctness, not benchmark fidelity |

The timing model uses one common affine rate per recording and separate speaker delays. Calibration and validation windows alternate chronologically within each speaker and do not overlap. Five fitted recording rates span 14.13-16.16 ppm. On 464 matched validation windows, fixed-delay versus affine median absolute residuals are 28.393 and 1.565 samples; their 95th percentiles are 103.203 and 112.004 samples. The central error improves while the tail does not. Only 4 of 40 fitted speaker-recording pairs pass the frozen half-sample median/two-sample 95th-percentile limits; no recording passes completely. The 77 validation windows in the unfitted 0L recording enter neither comparison. This is one parent session and no population confidence interval is inferred. Apparent timing drift does not establish hardware-clock causation.

![libricss_reference_clock](../figures/libricss_reference_clock.png)

Development-only playback-reference timing audit using 1,103 disjoint solo windows from six LibriCSS mini-sessions in the same parent session. Alternating chronological windows within each speaker supply calibration or validation. One common affine timing rate and speaker-specific delays are fitted only on calibration windows. The 0L recording lacks sufficient qualifying calibration for at least one speaker and is not fitted. Panel (b) compares the same 464 validation windows in the other five recordings; 77 validation windows in 0L are excluded from both curves. The dashed line marks the two-sample 95th-percentile criterion; the additional per-speaker median criterion is half a sample. Four of 40 fitted speaker-recording pairs pass both criteria, but none of six recordings has a complete accepted reference alignment. A fitted timing rate is not an independently measured hardware clock rate. No waveform, model prediction or Test input was modified, and no SI-SDR/SDR is reported. There is one parent session; these curves are descriptive and have no population confidence interval.

The new MCA objective explicitly follows the printed mask-domain MAE in DCF-DS Eqs. 21-24 and MCA Eq. 5. Source/mixture ratios above one are retained; undefined zero denominators are rejected without an invented epsilon. On two 3-second intervals of the original NOTSOFAR sample, the complete 3-slot MC network takes three Adam updates with losses 0.487545, 0.464582, 0.450799. The activity input is oracle. Borderline activity frames are excluded from supervised losses. This is not joint NSD/MC training or an accuracy result. The noise-head gradient stays exactly zero under the printed speaker-mask objective; its unpublished supervision remains unresolved rather than silently adding a new loss.

Both real-input mask outputs pass through the unchanged numerical functions of the cited NOTSOFAR seven-channel MVDR. Exact frame alignment is checked before calling the original code. Original WTA, unnormalized SCM, reference channel 0 and numerical floors are retained. This implementation choice is auditable but does not establish the unreleased MCA configuration. The failed score-encoding and CUDA-determinism attempts, corrected run, full fixture checkpoint, raw spectra and hash evidence are retained. Commands, equation mappings and remaining requirements: docs/non_api_followup.md. Verification: results/logs/non_api_followup_validation.json.

## 9. Research implications / potential novelty

Background: multi-speaker processing combines source discovery, attribution, separation and lexical recognition; their failures and required inputs differ. Executed observations: the simple spatial probe degrades under overlap, feature complementarity is corpus-dependent, aggregate channel-subset headroom is small, and separation can change ASR adversely. The restricted action pilot has zero unlimited complementarity gain, mostly trigger-selection headroom at limited cost, and measurable timed-phrase damage. Motivation is therefore conditional: test whether actual missed utterances are recoverable by complementary actions and whether safe selective processing improves matched cost budgets. No final system novelty is established yet.

The additional attribution separates missing identity from absent activity: all nine completely missed SC speaker instances retain some solo speech, covering 79.03% of their combined solo duration. Five ArrayDPS samples expose a second distinction: mixture-reconstruction selection and lexical correctness disagree on four of ten segments. Finally, the unchanged QA author scorer can accept order-reversed options, so faithful use of a released scorer still needs an independent structural check. These scoped results motivate separate discovery, identity and lexical verification hypotheses; none alone establishes a new system or a causal mechanism.

The full qualified NSD follow-up adds a negative result: none of 301 initial test misses crosses the fixed 50% recovery threshold, 8 previously covered utterances are damaged, and DER rises 18.63% to 26.23%. Adding this action leaves the four-action unlimited union gap at zero. Conversely, the exploratory PhaseCoder contract yields 65 additional direction successes in a four-profile GT union, while the four-channel profile loses 73 directions previously correct with eight channels. These are different tasks. Neither result proves recoverable words or a deployable scheduling benefit; they support testing input-contract validity, action complementarity and damage together.

The completed local EEND-TA comparison provides a separate, positive activity-complementarity result across the two hybrid objectives: notsofar: union 9,598, best fixed 9,339, additional 259; libricss: union 663, best fixed 578, additional 85. Thus the earlier spatial-action pilot's zero gap does not generalize to every action pool. However, each diarizer uses its own GT session mapping for analysis; alpha=2 includes extra training, original pretraining is missing, and the actions also damage previously covered activity. No lexical recovery or matched-budget scheduling benefit is established. The accompanying DER/counting disagreement and uncalibrated existence probabilities motivate validating both the recovery trigger and recovered identity, rather than choosing either from DER alone.

A future design hypothesis is a candidate detector plus confidence/spatial-quality action selector and an evidence-consistency verifier. This is not an implemented Ours. Necessary evidence includes session-level low-activity misses, held-out per-action recovery success, a material dynamic-versus-best-fixed oracle gap after charging detector/feature/ASR costs, and a favorable correct-versus-damaged recovery frontier. If those gaps are small or harm dominates, a fixed policy with bypass may be the justified outcome.

Nearby work already studies low-activity speaker losses, slot limits, selective reruns and extra-speaker damage: Yamaguchi, arXiv:2611.19160v1 (14November2026). These themes alone are not novel. Spatially informed action choice would require independent matched cost/damage evidence beyond trigger selection; the present pilots do not establish that contribution. Source: https://arxiv.org/abs/2611.19160; detailed comparison in docs/asset_search.md.

## 10. Limitations / future experiments

Finish the highest-priority trained baseline before ranking methods. EEND architecture/trainer and original NSD/WPE/cACGMM components now execute, but original training and full MCA integration remain. Resolve unconfirmed details, acquire/train task-matched weights and run A immediately. Obtain PATSE details/DOA and resolve the measured-coordinate PhaseCoder label/amplitude ambiguities before treating angle-based B/C as original-paper evidence. Expand ArrayDPS beyond oracle short segments only after defining source-count and segmentation inputs; retain effective-code and paper-algorithm variants as distinct runs. Original RAISE generation/extraction components now execute with authorized weights; paid GPT routing and dependent full-agent evaluation are deferred at the user's request; all 1,000 MMAR and 1,000 public MMAU test-mini DIRECT questions have run under a fixed reconstructed prompt and disclosed 30 s frontend. No full A–E conclusion or seven-baseline reproduction claim is warranted by the current artifact.
