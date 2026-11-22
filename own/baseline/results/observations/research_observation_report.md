# Research Observation Report: Evidence, Hypotheses and Limits

Training-time audit, 22 November 2026. The published PhaseCoder encoder took 14 days plus 17 hours on eight TPU v5p accelerators. This study loads its released weights. The SpatialNet authors did not report a LibriCSS stopping epoch or total training time. The 100-epoch SMS-WSJ-Plus example cannot establish their LibriCSS compute budget. Both local million-update plans and the full synthetic-corpus expansion have been removed from automatic execution. The paired local MCA training comparison has a one-hour wall-clock ceiling; original held-out inference and scoring continue.

**Full original-paper reproductions verified: 0 of 7.** The experiments below measure three different outcomes: speaker activity on a timeline, exact recognition of a supplied utterance, and source-signal quality. Each comparison retains its own reference and denominator.

## 1. Experimental setup / dataset characteristics

The four local corpus adapters supplied 90,922 scored utterance records. Experiments use 54 held-out LibriCSS recordings, 129 NOTSOFAR test meetings, mono MCoRec participant rosters and 14 synchronized WOLF array recordings. Additional public corpora provide physical source directions, reference audio and original-domain evaluations. The speaker-directed replay study uses 65 calibration-speaker-disjoint dialogues with four physical placements each. Source groups and unavailable annotations are preserved in each ledger.

![dataset_characteristics](../figures/dataset_characteristics.png)

Empirical distributions of lexical utterance duration and overlap in the locally available development annotations. UEM governs scored overlap. These distributions describe annotation units, which differ across corpora; they are not speaker-miss measurements. All examples are real, and no model output is inferred.

Source-disjointness qualification for all LibriCSS results: the official session split shares430 source-utterance IDs and31 speakers between dev and test;946 test utterances reuse dev source IDs. Parent-session bootstrap intervals condition on this released corpus, not independent underlying speech or unseen-source generalization. Exact audit: results/metrics/libricss_source_reuse.json. No frozen settings or predictions were changed.

## 2. Baseline reproduction results

| Baseline | Current evidence | Missing reproduction work |
| --- | --- | --- |
| Beyond DER | Three local TA objectives and one EDA model, each with 150 epochs and 183 test recordings. Original-corpus transfers include AMI, VoxConverse, RAMC, AISHELL-4 and AliMeeting. | Original 80,000-hour pretraining, training details and complete original benchmark tables. |
| MCA-DCF-DS | 60 LibriCSS initializations, 25,026 adaptation mixtures, 7-channel MC training pilot, MVDR and a six-scene mask/covariance comparison. | Independent RTM model, original teacher and MC training, NOTSOFAR initialization and five-epoch adaptation with KD. |
| SpatialNet | 132,553 source FLACs verified. Native mixer checks and original Kaldi on 54 test utterances at 8, 100 and 1,000 updates. Separate live confidence policy on 54 additional utterances. Published trained audio scored on nine LibriCSS test examples and ten real REVERB examples. The complete 4,479-utterance LibriCSS test split was evaluated at 1,000 updates. | Completed Small and Large training and original task-specific tests. The million-update local budget is an explicit experimental choice. |
| PATSE | TIGER-Large with DOA conditioning, 28-update pilot. All 260 speaker-disjoint physical replays with measured delay conditioning. Matched Eq. 7 ASR on 260 recordings in completed overlap strata. | Original 50 h/6 h supervision and trained checkpoint, complete PT/FT and original LibriReplay and TEIDAN scores. |
| PhaseCoder | 95 official pretrained JAX tensors, 31 LOCATA recordings and 80 original RSL test recordings with verified microphone order. | Physical output-label and amplitude conventions, elevation range and original evaluation protocol. |
| ArrayDPS | Original prior, 400-step LOCATA evaluation on all 15 static multisource recordings. Five published SMS-WSJ examples independently rescored. | Original WSJ-derived test mixtures, reference images and remaining paper-to-code differences. |
| RAISE | Original Qwen DIRECT on 2,000 public questions. Four-reference IMAGINE and SAM-Audio EXTRACT component runs. | Original prompts, verifier settings and paid semantic router for complete agent evaluation. |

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
| Unit tests at this stage | 150 passed | Software correctness, not benchmark fidelity |

The timing model uses one common affine rate per recording and separate speaker delays. Calibration and validation windows alternate chronologically within each speaker and do not overlap. Five fitted recording rates span 14.13-16.16 ppm. On 464 matched validation windows, fixed-delay versus affine median absolute residuals are 28.393 and 1.565 samples; their 95th percentiles are 103.203 and 112.004 samples. The central error improves while the tail does not. Only 4 of 40 fitted speaker-recording pairs pass the frozen half-sample median/two-sample 95th-percentile limits; no recording passes completely. The 77 validation windows in the unfitted 0L recording enter neither comparison. This is one parent session and no population confidence interval is inferred. Apparent timing drift does not establish hardware-clock causation.

![libricss_reference_clock](../figures/libricss_reference_clock.png)

Development-only playback-reference timing audit using 1,103 disjoint solo windows from six LibriCSS mini-sessions in the same parent session. Alternating chronological windows within each speaker supply calibration or validation. One common affine timing rate and speaker-specific delays are fitted only on calibration windows. The 0L recording lacks sufficient qualifying calibration for at least one speaker and is not fitted. Panel (b) compares the same 464 validation windows in the other five recordings; 77 validation windows in 0L are excluded from both curves. The dashed line marks the two-sample 95th-percentile criterion; the additional per-speaker median criterion is half a sample. Four of 40 fitted speaker-recording pairs pass both criteria, but none of six recordings has a complete accepted reference alignment. A fitted timing rate is not an independently measured hardware clock rate. No waveform, model prediction or Test input was modified, and no SI-SDR/SDR is reported. There is one parent session; these curves are descriptive and have no population confidence interval.

The new MCA objective explicitly follows the printed mask-domain MAE in DCF-DS Eqs. 21-24 and MCA Eq. 5. Source/mixture ratios above one are retained; undefined zero denominators are rejected without an invented epsilon. On two 3-second intervals of the original NOTSOFAR sample, the complete 3-slot MC network takes three Adam updates with losses 0.487545, 0.464582, 0.450799. The activity input is oracle. Borderline activity frames are excluded from supervised losses. This is not joint NSD/MC training or an accuracy result. The noise-head gradient stays exactly zero under the printed speaker-mask objective; its unpublished supervision remains unresolved rather than silently adding a new loss.

Both real-input mask outputs pass through the unchanged numerical functions of the cited NOTSOFAR seven-channel MVDR. Exact frame alignment is checked before calling the original code. Original WTA, unnormalized SCM, reference channel 0 and numerical floors are retained. This implementation choice is auditable but does not establish the unreleased MCA configuration. The failed score-encoding and CUDA-determinism attempts, corrected run, full fixture checkpoint, raw spectra and hash evidence are retained. Commands, equation mappings and remaining requirements: docs/non_api_followup.md. Verification: results/logs/non_api_followup_validation.json.

## Development-fitted count confidence: transfer and limits

The unchanged locally trained EEND-TA models were executed on all 61 development recordings, yielding 183 new model-recording predictions. One positive temperature per model minimizes development binary NLL over the nine ordered existence ranks. No Test predictions or labels enter fitting. The fitted temperatures are applied to previously saved predictions from 129 NOTSOFAR and 54 LibriCSS recordings. This is an exploratory follow-up after earlier uncalibrated Test analyses, not a pristine holdout or the missing original pretraining. Paid RAISE API execution remains user-deferred.

| Dataset | Local objective | Temperature | Brier before / after | ECE before / after |
| --- | --- | --- | --- | --- |
| notsofar | Decoupled | 0.7303 | 0.1494 to 0.1584 | 0.1853 to 0.1880 |
| notsofar | Hybrid alpha=1 | 1.6522 | 0.3092 to 0.2645 | 0.3462 to 0.3101 |
| notsofar | Hybrid alpha=2 | 2.2791 | 0.3640 to 0.2956 | 0.3906 to 0.3281 |
| libricss | Decoupled | 0.7303 | 0.2593 to 0.2851 | 0.3284 to 0.3335 |
| libricss | Hybrid alpha=1 | 1.6522 | 0.1585 to 0.1401 | 0.2206 to 0.2311 |
| libricss | Hybrid alpha=2 | 2.2791 | 0.1891 to 0.1552 | 0.2342 to 0.2546 |

![beyond_der_development_calibration_transfer](../figures/beyond_der_development_calibration_transfer.png)

Development-fitted temperature calibration of nine ordered speaker-existence queries in three locally trained full-size EEND-TA models. Each scalar temperature is fitted only on 61 MCoRec/NOTSOFAR development recordings. Evaluation uses 129 NOTSOFAR meetings and 54 LibriCSS recordings (nine parent sessions); all corresponding raw predictions are unchanged. Negative changes are favorable. Top: paired Brier differences with 95% whole-parent bootstrap intervals (2,000 draws), retaining dependence among the nine queries and recordings within each parent. Bottom: descriptive ten-bin ECE differences without uncertainty bars. Baseline Brier deteriorates on both datasets despite improved development NLL; both hybrid models improve LibriCSS Brier while ECE worsens. Positive temperature preserves every 0.5 first-stop decision. These are count-rank confidence results, not speaker identity, utterance recovery or original-paper reproduction. Original pretraining is absent and the follow-up was designed after previous uncalibrated Test analyses.

The decoupled model improves development NLL but worsens Test Brier on both datasets. Its paired 95% whole-parent intervals for Brier change are [+0.007527,+0.010451] on NOTSOFAR and [+0.024720,+0.026875] on LibriCSS. Both hybrid models improve LibriCSS Brier while worsening ten-bin ECE. Confidence gains therefore depend on the metric and transfer condition in this local study. Positive temperatures preserve all 0.5 decisions: no first-stop count or activity output changes. These rank-event probabilities do not validate recovered words, source identity or false acoustic output.

Limitations: one training seed, missing original pretraining, model selection and calibration share Dev, previous Test analyses, and distribution/binning dependence. This suggests independently testing a future verifier against actual recovery correctness; it does not establish a new method or complete Experiment E. All 4,941 Test query events, paired parent-bootstrap intervals, exact inputs and successful execution receipts are retained. Commands and qualifications: docs/existence_calibration_followup.md. Verification: results/logs/existence_calibration_validation.json.

### Beyond DER speaker misses on local recordings with five to eight active speakers

| Dataset / split | Speaker-recordings | TA misses | Hybrid misses | Regained | New misses |
| --- | --- | --- | --- | --- | --- |
| libricss / test | 432 | 353 | 283 | 89 | 19 |
| mcorec / dev | 132 | 17 | 50 | 1 | 34 |
| notsofar / test | 356 | 312 | 201 | 118 | 7 |

A miss is less than 5% correctly attributed reference speaking time under the recording-level assignment. Regained speakers cross that threshold. The underlying speaker table also gives zero-recall counts and separates solo speech attributed to another identity, silence and overlap. The Table V corpus and pretraining used in the original publication differ from these local conditions.

## Identity alignment changes the estimated value of recovery

The machine-readable table results/tables/measured_task_performance.csv gives each cohort, metric, counting unit, confidence interval when available, timing scope and source artifact with SHA256. Missing cost fields mean unmeasured in that cohort. Percentages stored as fractions in the table are displayed as percentages in this report.

Research question. Do additional models cover utterances missed by the strongest fixed action? The cited LibriCSS initializer missed 301 of 4,479 reference utterances in 54 held-out recordings. A miss requires less than 5% correctly assigned activity. A recovery requires at least 50% coverage. All five actions use the same marked utterances.

| Action | Recovered with independent TA reference matching | Recovered with estimated ID alignment | Previously covered falling below 50% |
| --- | --- | --- | --- |
| SC + spatial | 150 | 150 | 7 |
| NSD + spatial | 51 | 51 | 383 |
| Decoupled TA | 9 | 3 | 3564 |
| Hybrid TA, α=1 | 18 | 11 | 3061 |
| Hybrid TA, α=2 | 25 | 14 | 3041 |

With independent session-wide reference matching for each TA output, the joint oracle covers 159 utterances and the strongest fixed action covers 150. The difference is 9 utterances, with a nine-parent bootstrap interval of 0.66 to 6.12 percentage points. With positive-overlap assignment between each TA output and the initial predicted streams, the joint oracle and the best single action each cover 150. This diagnostic uses whole recordings, including future audio. A speaker absent from the initial ID set would require a new identity.

Of 3,906 initially covered utterances, the SC spatial action reduces coverage below 50% for 7. The raw-channel recognizer correctly transcribes all words in 23 initially missed utterances when supplied reference boundaries. The separately stored word errors do not measure lexical recovery following these five actions. Potential design implication. Evaluate speaker insertion and identity verification before attributing an oracle gain to dynamic model selection. The official split reuses source utterances across partitions in 946 test occurrences.

![libricss_joint_activity_heatmap](../figures/libricss_joint_activity_heatmap.png)

Held-out LibriCSS reference utterances with less than 5% initial matched speaker activity. A colored cell indicates at least 50% matched coverage from the indicated output. Rows include two spatial component paths and three locally trained EEND-TA objectives. Each TA system uses session-wide reference matching. This diagnostic measures speaker-activity coverage. The separately decoded raw-channel transcripts are supplied in the source data.

Evidence files include results/recovery_oracle/libricss_estimated_alignment.csv, the alternative matched matrix in the same directory, and both summary files under results/metrics/libricss_joint_failure.

## Measured geometry and source recovery on complete LOCATA recordings

Research question. Does blind separation improve the source signal on a new real microphone array? Every static multi-source benchmark2 recording was processed with four original microphones in their acquisition order. Each run used one 400-step sample from the official ArrayDPS model, the physical source count, and the complete recording. Measured coordinates enter this analysis after blind inference. Four-source scenes extend the original evaluated speaker counts.

Extended STOI used the independent pre-playback VCTK signals with source-to-array registration from paired VAD boundaries. Among 39 sources in 13 evaluation recordings, mean eSTOI was 0.183 on channel zero and 0.101 on the separated image. The paired mean change was -0.081, with a recording-bootstrap 95% interval of [-0.102, -0.065]. One source improved. The two development recordings and five sources are stored separately. Shifting the reference by another −5 or +5 ms gave mean changes of -0.064 and -0.093. Geometry, source count, room, microphone response and domain may all contribute. This experiment cannot isolate a causal angle effect.

![locata_spatial_recovery](../figures/locata_spatial_recovery.png)

Change in extended STOI from reference microphone 0 after a single 400-step ArrayDPS run with four microphones. Each marker is one playback target in a LOCATA Task 2 evaluation recording. Target matching uses the reference signals for scoring. Co-located points may coincide. Dry-source registration uses the released voice activity label shifts. Angles describe the physical scene. Positive values indicate a higher objective intelligibility score. Markers within a recording are dependent.

The released SMS-WSJ author demonstration provides a complementary check. For 5 selected scenes, the published mono mixture and the published maximum-likelihood output score -0.04 and 16.31 dB mean permutation-invariant SI-SDR against the reference-microphone images. The author's PyTorch implementation and an independent scorer agree. The public player contains only one mixture channel. These selected outputs cannot establish full test-set performance or constitute local three-channel inference.

## A paired comparison with the locally trained PATSE model

We constructed 3,000 one-minute training and 360 validation scene specifications with original LibriSpeech speech, official DNS point noise and gpuRIR. All 40 speaker IDs named in LibriReplay evaluation were excluded before splitting the source pool. The first room of each split was rendered, giving 28 training windows and 22 validation windows. The complete TIGER-Large-initialized PATSE network received 28 supervised Adam updates on Eqs. 12–14. This small training cohort, the choice of the reference microphone, the activity rule and the room generator limit the interpretation of the transfer. The unpublished original 56 hours have not been recovered.

The same 39 LOCATA evaluation sources now also have complete PATSE output with measured oracle direction. Mean eSTOI changed by -0.0037 from the unprocessed mixture, with a recording-bootstrap 95% interval of [-0.0073, -0.0005]. PATSE alone improved 17 sources, ArrayDPS alone improved 1, both improved 0 and neither improved 21. A per-source oracle allowed to retain the raw signal yields +0.0044 mean eSTOI. Small positive changes may be sensitive to registration. These results measure acoustic quality and span a single room dataset. They do not establish a general advantage for a learned scheduler or the paper-trained PATSE extractor.

![locata_acoustic_complementarity](../figures/locata_acoustic_complementarity.png)

Paired changes in extended STOI for 39 sources across 13 static LOCATA evaluation recordings. Each point is one complete source signal. ArrayDPS uses one sample and an oracle source count. PATSE uses an oracle direction and a limited locally trained checkpoint. The right panel reports mean eSTOI with recording-bootstrap 95% intervals. The analysis oracle can retain the unprocessed signal for each source. These scores measure reconstruction against registered playback audio.

Supporting records include results/tables/locata_paired_extractors.csv, measured GPU time per target, output hashes, assigned speaker tracks, and the full registration offsets. The source coordinates are ground truth at inference for PATSE. ArrayDPS uses an oracle count and its unlabelled outputs are assigned for scoring.

### PATSE downstream recognition control on LibriReplay and TEIDAN

The public LibriReplay index lists 1,140 target rows across 456 replay recordings. The four angular configurations share each clean source. All 285 distinct clean playback sources from 114 sessions were transcribed once with Silero VAD and the full Whisper Large-v3 model. Pooled WER is 4.21% (1,278/30,329 words), session-bootstrap 95% interval [3.85%, 4.60%]. Time-based Silero recall and precision against the released clean activity annotations are 96.76% and 99.59%. VAD and decoding settings are declared local choices. We retained timed transcripts for three released PATSE output streams from a TEIDAN excerpt. Their release has no paired reference transcript. These are downstream controls and do not supply extracted-mixture WER on the complete paper benchmarks.

## WOLF central microphone array

The original WOLF corpus paper identifies a synchronized eight-microphone central array. In all 14 locally available games we verified eight numbered mono PCM members with matching 48 kHz headers and frame counts. The input adapter preserves every sample in the source files and adds an ordered eight-channel view. First and last analysis windows were compared sample by sample to each individual file. No metric microphone geometry is assumed.

At one second per minute, 532 array intervals support 14,896 microphone-pair measurements of phase concentration, signed level difference and GCC-PHAT. The principal spatial covariance eigenvalue fraction is also retained. Systematic sampling covers all games, including inactive intervals. Missing speaker-time and position labels prevent scoring DER, DOA error or feature effectiveness on this corpus.

![wolf_measured_array_pairs](../figures/wolf_measured_array_pairs.png)

Median inter-channel phase concentration and signed level difference for the synchronized central WOLF microphone array. One second was sampled every minute in each of the 14 available games. The 28 physical pairs retain numerical channel order. The triangular display avoids duplicate pairs. These statistics describe the recordings without speaker activity or direction labels.

### Original VCTK transcript verification on LOCATA

The corpus specifies VCTK playback but supplies no paired word labels. The full Edinburgh ZIP yielded 44,583 CRC-verified original transcript files. Dry-speech ASR proposed candidates. We verified the recordings independently using a frozen full-waveform correlation and coverage rule. Only 2 complete sentences from 2 of 44 tracks passed across 840 comparisons. Other transcripts remain unscored. Playback text hypotheses were never treated as references.

| Partition | Action | Sentences | Words | Word errors | Exactly correct |
| --- | --- | --- | --- | --- | --- |
| eval | arraydps | 2 | 12 | 12 | 0 |
| eval | patse | 2 | 12 | 12 | 0 |
| eval | playback | 2 | 12 | 0 | 2 |
| eval | raw | 2 | 12 | 12 | 0 |

Each action used the same registered reference sentence boundaries and the fixed Silero/Whisper Large-v3 configuration. The verified subset is too small and selectively retrieved to infer a corpus-wide recovery rate. Cases, original text and independently hashed matched speech files are retained in results/metrics/locata_acoustic_asr.

## Frozen Beyond DER transfer on both AMI microphone inputs

The same three previously trained local EEND-TA checkpoints were evaluated on all 16 held-out AMI meetings with their original distant microphone and headset mix. Each model uses the whole meeting, frozen thresholds and averaged weights. AMI did not supply training or development inputs. The independent NIST scorer checked all 96 outputs with zero collar and overlap included. The four independent meeting series provide limited uncertainty resolution. Feature and model RTF use shared GPU conditions.

| Input | Objective | DER | JER | First-stop exact | Count MAE | RTF |
| --- | --- | --- | --- | --- | --- | --- |
| Array1-01 | baseline | 209.4% | 78.0% | 11/16 | 0.31 | 0.0005 |
| Array1-01 | hybrid_alpha1 | 210.5% | 78.7% | 9/16 | 0.94 | 0.0005 |
| Array1-01 | hybrid_alpha2 | 159.0% | 84.5% | 3/16 | 1.88 | 0.0005 |
| Mix-Headset | baseline | 168.0% | 80.5% | 2/16 | 1.31 | 0.0005 |
| Mix-Headset | hybrid_alpha1 | 154.4% | 76.1% | 4/16 | 1.50 | 0.0005 |
| Mix-Headset | hybrid_alpha2 | 143.2% | 78.3% | 5/16 | 1.25 | 0.0005 |

![beyond_der_ami_microphones](../figures/beyond_der_ami_microphones.png)

Diarization error components of three locally trained EEND-TA objectives evaluated without adaptation on all 16 AMI test meetings with two original microphone inputs. Bars pool reference speaker time. Intervals resample four meeting series and are descriptive. An error exceeding 100% is possible when the estimated tracks add substantial false-alarm time. Original 80,000-hour pretraining is missing.

False-alarm time and confusion are counted per reference speaker-second. DER can exceed 100% when several erroneous streams remain active. The results establish transfer behavior of these local objectives and training data. Original pretraining and the complete author benchmark remain outstanding. The separate EDA transfer uses a fourth locally trained model. Full meeting scores, count decisions, references, checksums and turn-level errors are retained in results/metrics/beyond_der_ami.

## RSL2019 array geometry and original test-directory recordings

The corpus authors published an oriented photograph with labels for MIC1–4. The manufacturer supplies the corresponding EAGLE board. We extracted the four microphone component centres and checked the PCM order acoustically against all 24 permutations on 16 calibration and 20 separate check files. The documented order ranked first in both. Its held-out median absolute pair-delay error was 0.38 samples at 48 kHz. The second-ranked assignment had 3.39 samples error. This validates the order in the inspected recordings; the board provides nominal component positions, not a per-unit survey.

The original public archive contains a directory explicitly named test_data. We used the documented factory six-channel layout, selecting raw microphone columns 1–4 and excluding the processed output and playback reference. The measured results below cover 80 archive members. The original 95 checkpoint tensors and all three heads were used. These measurements use independent WebRTC activity and two fixed gain profiles. The exact PhaseCoder paper subset and bin decoding remain qualified.

| Gain | Active frames | Abstentions | Signed Acc@10 | Conditional MAE | Distance MAE |
| --- | --- | --- | --- | --- | --- |
| common_peak | 12220 | 371 | 77.4% | 13.31 degrees | 1.00 m |
| raw | 12220 | 1367 | 74.5% | 10.04 degrees | 2.06 m |

### Replaying the published Colab head decoder

All 80 source recordings used the same saved head probabilities, frame clock and activity mask as the signed-grid evaluation. The released notebook maps 37 directions to an unsigned grid with the endpoint excluded and displays an elevation class index. Its distance display assigns the last class to 6 m. The README describes this class as no source.

| Input gain | Active frames | Colab Acc@10 | Signed Acc@10 | Colab conditional angle MAE | Colab distance MAE on physical classes |
| --- | --- | --- | --- | --- | --- |
| common_peak | 12220 | 0.33% | 77.42% | 164.53° | 0.84 m |
| raw | 12220 | 0.18% | 74.53% | 167.45° | 1.80 m |

The angle conventions imply different reference orientations. The original benchmark label encoding and exact speech-frame mask remain unverified. Relative accuracy under these two displays does not identify the historical training convention.

The separately retained first four ordinary release recordings repeat one physical playback utterance. They cannot support an independent-speaker population estimate. Full class probabilities, spatial embeddings, VAD masks, source hashes, acquisition receipts and firmware documentation are retained.

## Confidence and damage when changing a direction estimate

Confidence sums the predicted probabilities of physical classes within 10 circular degrees of the emitted direction. Calibration uses emitted directions and records no-source decisions separately. The selection rules below always have access to both the original and common-gain outputs.

| Input | Emitted | Abstained | Mean confidence | Emitted Acc@10 | ECE | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| raw | 10853 | 1367 | 0.847 | 0.839 | 0.028 | 0.101 |
| common_peak | 11849 | 371 | 0.840 | 0.798 | 0.042 | 0.109 |

![rsl2019_confidence_and_damage](../figures/rsl2019_confidence_and_damage.png)

Left, reliability of the model probability mass within a circular 10-degree neighborhood of its emitted direction; no-source predictions are reported separately. Right, changes in correct directions when a fixed confidence rule chooses between the original PCM and common peak predictions. Every rule uses the same two saved model outputs and all active frames. No confidence threshold was fitted to these results. The source table includes the number of examples in each confidence bin and the recovered and damaged frame counts.

| Switch rule | Changed input | Newly correct | Newly incorrect | Net change (pp) |
| --- | --- | --- | --- | --- |
| bypass | 0 | 0 | 0 | +0.00 |
| switch all | 12220 | 630 | 276 | +2.90 |
| p ≥ 0.50 | 10538 | 431 | 171 | +2.13 |
| p ≥ 0.75 | 8795 | 196 | 88 | +0.88 |
| p ≥ 0.90 | 7239 | 79 | 23 | +0.46 |
| p ≥ 0.95 | 6301 | 58 | 9 | +0.40 |
| greater confidence | 8429 | 534 | 146 | +3.18 |

## Microphone subsets at a common level across the entire physical board

After the original PCM ablation, the same five retained channel combinations were evaluated at the common peak of their four-channel source. Every sensor retains its original relative level and clock. Four-channel decisions at common gain were checked against the original control.

| Mic labels | Raw Acc@10 | Common gain Acc@10 | Raw abstentions | Scaled abstentions | Gained | Lost |
| --- | --- | --- | --- | --- | --- | --- |
| 123 | 0.73% | 3.11% | 10310 | 4506 | 342 | 51 |
| 124 | 0.72% | 3.40% | 11078 | 5276 | 383 | 55 |
| 134 | 0.81% | 2.64% | 10847 | 5044 | 301 | 77 |
| 234 | 0.39% | 2.69% | 11185 | 5534 | 317 | 36 |
| 1234 | 74.53% | 77.42% | 1367 | 371 | 630 | 276 |

![rsl2019_channel_gain_interaction](../figures/rsl2019_channel_gain_interaction.png)

Original and common-gain azimuth accuracy for each physical microphone triplet and the four-microphone board. A single scalar per recording, determined from all four channels, is applied to every retained subset. All 12,220 active frames and native coordinates are shared between gain conditions. This follow-up was specified after the original-gain subset experiment.

## Cost of the original PhaseCoder input and prediction heads

The same 250 ms original input frames and the actual board coordinates are used at every microphone count. XLA estimates FLOPs after compilation. Seven warm synchronized runs measure elapsed CPU time on the shared host. Storage, voice detection and resampling fall outside these timings.

| Mic IDs | Batch | GFLOPs/frame | Median ms/frame | Temporary MiB/batch |
| --- | --- | --- | --- | --- |
| 12 | 1 | 0.896 | 4.33 | 1.25 |
| 12 | 16 | 0.896 | 6.17 | 19.96 |
| 123 | 1 | 1.406 | 5.56 | 1.91 |
| 123 | 16 | 1.406 | 7.48 | 30.59 |
| 1234 | 1 | 1.960 | 6.85 | 2.61 |
| 1234 | 16 | 1.960 | 14.09 | 41.76 |

## Physical microphone subsets with the released PhaseCoder encoder

Evaluate all six pairs, four triplets and the complete four-microphone array in the same 80 original recordings. Every subset uses raw PCM and the same 12,220 active frames. The released microphone-position function recomputes angles about the selected array centroid. Its output for each singleton was nonfinite on real speech.

| Mic labels | Acc@10 | Gained vs. four | Lost vs. four | Abstentions | Embedding cosine to full |
| --- | --- | --- | --- | --- | --- |
| 12 | 0.00% | 0 | 9107 | 12197 | 0.650 |
| 13 | 0.01% | 0 | 9106 | 12195 | 0.650 |
| 14 | 0.00% | 0 | 9107 | 12207 | 0.651 |
| 23 | 0.00% | 0 | 9107 | 12203 | 0.651 |
| 24 | 0.01% | 0 | 9106 | 12203 | 0.650 |
| 34 | 0.01% | 0 | 9106 | 12203 | 0.651 |
| 123 | 0.73% | 1 | 9019 | 10310 | 0.656 |
| 124 | 0.72% | 1 | 9020 | 11078 | 0.661 |
| 134 | 0.81% | 1 | 9009 | 10847 | 0.654 |
| 234 | 0.39% | 2 | 9061 | 11185 | 0.650 |
| 1234 | 74.53% | 0 | 0 | 1367 | 1.000 |

![rsl2019_native_channel_subsets](../figures/rsl2019_native_channel_subsets.png)

Signed-azimuth accuracy changes for all six microphone pairs, four triplets and the complete array on the 80 original RSL2019 test recordings. Each dot uses the same 12,220 active 250 ms frames and raw gain. Intervals resample nominal target positions with all four acoustic conditions retained. Channel numbers follow verified board labels. The released positional encoder produces nonfinite output for each singleton. The paper’s microphone-count ablation used a separate synthetic geometry set.

Four microphones supplied 9,107 correct frames, and the best fixed subset supplied 9,107. The per-recording and per-frame label-selected oracles supplied 9,107 and 9,111. Neither selection rule is an available inference policy. Sensor selection changes both the waveform input and its geometry encoding.

## Recorded interference and physical occlusion at matched target positions

The archive author’s test README identifies undisturbed laboratory playback, a phone playing babble at 90 degrees 0.75 m from the array, a cardboard obstruction at 0 degrees and 0.5 m, and a laptop 0.5 m away that changes angle with the target. The complete test directory contains 80 recordings. All comparisons retain both input gains, native microphone order, the same VAD and the same signed class decoder.

| Input gain | Disturbance | Recordings | Active frames | Acc@10 | Abstentions | Conditional MAE |
| --- | --- | --- | --- | --- | --- | --- |
| common_peak | Undisturbed | 20 | 3281 | 86.32% | 134 | 9.94° |
| common_peak | Phone babble | 20 | 2923 | 88.03% | 65 | 9.11° |
| common_peak | Cardboard | 20 | 3098 | 84.31% | 104 | 8.35° |
| common_peak | Laptop | 20 | 2918 | 49.49% | 68 | 26.43° |
| raw | Undisturbed | 20 | 3281 | 82.35% | 464 | 4.61° |
| raw | Phone babble | 20 | 2923 | 86.45% | 265 | 5.65° |
| raw | Cardboard | 20 | 3098 | 81.54% | 326 | 6.12° |
| raw | Laptop | 20 | 2918 | 46.33% | 312 | 24.56° |

![rsl2019_physical_condition_differences](../figures/rsl2019_physical_condition_differences.png)

Direction accuracy on the complete RSL2019 test directory using original PhaseCoder weights and the registered signed-angle diagnostic. Each difference compares a condition to undisturbed playback at the same nominal target azimuth and distance. Every matched position has equal weight. Intervals resample positions 4,000 times. The same native microphone ordering, raw-channel VAD and 250 ms model frame clock are used throughout. The corpus README identifies the three disturbances. Input gain is either original or jointly scaled over all microphones.

With common_peak input, 20 matched positions had disjoint target and phone tolerance regions. The model predicted a direction within 10 degrees of the phone on 0.40% of active frames with undisturbed speech and 1.13% with phone babble, averaged equally over target positions. The paired change was +0.74 percentage points (95% position interval +0.30 to +1.19).

With raw input, 20 matched positions had disjoint target and phone tolerance regions. The model predicted a direction within 10 degrees of the phone on 0.06% of active frames with undisturbed speech and 0.50% with phone babble, averaged equally over target positions. The paired change was +0.44 percentage points (95% position interval +0.20 to +0.68).

The phone activity clock, physical SNR, exact laptop angle and the original training label convention are unavailable. Directional coincidence alone does not identify which signal produced a prediction.

The WOLF authors describe a manually segmented reference minute. A gzip CRC-checked scan of all 14 local game archives (78.89 GB, 380 regular files) found 0 members outside the documented media and playback descriptor formats. The authors' current Zenodo deposit restricts its files. The one-minute reference could not be scored on the local release.

### Recovering original utterance references in LibriReplay

All 2,620 original LibriSpeech test-clean transcripts and FLACs were read from the MD5-verified OpenSLR archive. Of 285 distinct LibriReplay target streams, 135 had a unique exact full-text partition into original same-speaker sentences. Independent audio registration, retained energy and order tests verified 369 individual utterance instances spanning 332 distinct original utterances. This conservative subset omits truncated, ambiguous or overlapping boundaries; sources in repeated physical configurations are counted once here. Input clocks and boundaries are qualified for later lexical recovery scoring.

## Speaker counting on VoxConverse v0.3

All 232 official test recordings were evaluated with three frozen locally trained EEND-TA objectives. DER numerators were independently checked against NIST md-eval for all 696 recording/model conditions. The maximum absolute difference was 0.00000 seconds. Exact count uses the first stopping attractor, and DER pools reference speaker time. No training or model selection used this corpus.

| Speakers | Objective | n | DER | JER | Exact count | Count bias |
| --- | --- | --- | --- | --- | --- | --- |
| 1–8 | baseline | 171 | 417.2% | 80.1% | 8.2% | +0.34 |
| 1–8 | hybrid_alpha1 | 171 | 297.5% | 81.6% | 9.4% | -0.53 |
| 1–8 | hybrid_alpha2 | 171 | 295.4% | 82.5% | 9.9% | -0.82 |
| 5–8 | baseline | 85 | 420.0% | 86.6% | 14.1% | -1.74 |
| 5–8 | hybrid_alpha1 | 85 | 296.7% | 87.4% | 8.2% | -2.56 |
| 5–8 | hybrid_alpha2 | 85 | 293.7% | 88.1% | 8.2% | -2.86 |

![voxconverse_count_by_roster](../figures/voxconverse_count_by_roster.png)

First-stop speaker counting on the complete VoxConverse v0.3 test archive. The three EEND-TA checkpoints were trained on local meeting data and frozen before transfer. Counts above eight exceed the configured output capacity. Points are file-weighted means within each observed reference count; underlying recording counts are included in the accompanying table.

Intervals, per-recording speaker counts, miss/false-alarm/confusion durations and speaker activity classifications are retained separately. These source-domain test runs use local training, which limits comparisons with the published pretrained model.

## PATSE pilot on speaker-disjoint physical LibriReplay mixtures

Three separate recorded dialogues supplied empirical inter-microphone delays at each location and target slot. All nine calibration speakers were excluded from this measured test subset. For 616 target streams in 260 complete recordings (65 dialogues), the 28-update pilot reached 82.57% attributed WER and 82.03% cpWER. Single-channel single-output cpWER was 75.61%. Its reduced output capacity is included in the score. The four physical placements reuse the same source words.

![replay_patse_target_WER](../figures/replay_patse_target_WER.png)

Speaker-attributed word error by the angle between playback slots 0 and 1 and the advertised dialogue overlap. All target outputs in a recording share that configuration label. For each recording a locally supervised PATSE pilot uses phase profiles measured on separate calibration speakers and is decoded with fixed Silero VAD and Whisper Large-v3. Four physical recordings share the same source words. This is a diagnostic subset within the public LibriReplay test release.

The configuration label gives the separation between slots 0 and 1. A target-specific lookup using every actual roster member yields a different nearest-neighbour angle for 72 of 616 streams. The corrected comparison conditions on the nearest roster member. Simultaneous activity changes within a dialogue.

![replay_patse_nearest_angle](../figures/replay_patse_nearest_angle.png)

Each point pools reference words for a target at its recorded azimuth and the nearest other member of the actual playback roster. Error bars resample source dialogues. Panels use the publisher overlap brackets. Three-speaker placements give the third target a different nearest neighbour from the separation between slots 0 and 1. Directions describe loudspeaker locations throughout a dialogue. They need not correspond to sources active at the same instant. The partial checkpoint, room response and seating configuration limit causal interpretation.

The paper estimates target phase from physical coordinates. This original-domain test uses measured delay conditioning and independent pilot training. The protocol, waveform hashes, timed hypotheses and dialogue-bootstrap intervals are preserved.

### Lexical recovery and damage under fixed reference boundaries

| Overlap | Eligible | Clear boundaries | Recovered | Damaged | Raw WER | Target WER |
| --- | --- | --- | --- | --- | --- | --- |
| all | 848 | 147 | 9 | 16 | 19.2% | 22.9% |
| solo | 124 | 103 | 5 | 13 | 3.5% | 5.6% |
| overlap | 724 | 44 | 4 | 3 | 54.4% | 61.7% |

Source boundaries were verified against original LibriSpeech waveforms. The same whole-recording VAD/Whisper transcripts were scored for raw and extracted outputs. A raw stream in overlap may contribute text to two target rows. Ambiguous VAD boundaries are retained with an exclusion flag. Results include two clock-sensitivity settings and a separate solo-speech estimate.

## Audio-only counting against the MCoRec participant roster

Publisher-listed participant IDs and labelled speaking IDs matched in 81/81 training and development sessions, including 81 after clipping to the evaluation region. All four frozen models used only native mono speech. On the 67 held-out recordings, the comparison target is the publisher roster. Test speech-activity references are unavailable.

| Architecture / objective | Exact roster matches / 67 | Mean absolute difference | Signed difference |
| --- | --- | --- | --- |
| baseline | 12 | 1.31 | +0.09 |
| eda_baseline | 13 | 1.54 | -0.70 |
| hybrid_alpha1 | 15 | 1.27 | -0.40 |
| hybrid_alpha2 | 13 | 1.34 | -0.45 |

![mcorec_target_roster](../figures/mcorec_target_roster.png)

Audio-only first-stop counts versus publisher-listed target participants in all 67 available MCoRec evaluation recordings. Numbers under the roster size give recording counts. Each marker is the within-roster mean prediction. Lines connect observed strata. Test participant IDs lack time-stamped speech labels. Agreement with the participant roster is a different estimand from exact active-speaker count. The CSV retains all 268 session/model measurements.

## Tracking identifiable phrases across extracted speakers

The 8,252 four-word phrase placements come from source-verified utterances in 30 dialogues. Each phrase occurs once across all original reference texts for that dialogue. For each target stream we searched within ASR segments overlapping the translated source interval by at least 150 ms. The same rules were evaluated at three and five words.

| Raw phrase | Intended only | Intended + other | Other only | Absent |
| --- | --- | --- | --- | --- |
| Recognized | 115 | 2361 | 47 | 398 |
| Missing | 66 | 147 | 34 | 5084 |

![replay_wrong_stream_phrases](../figures/replay_wrong_stream_phrases.png)

Exact four-word phrases that occur once across the complete source texts for a dialogue and lie within acoustically verified original utterances. Each phrase is searched within native ASR segments overlapping its source utterance by at least 150 ms. Results are split by whether the raw-channel recognizer contains the phrase. The right speaker ID is the supplied target direction. Intervals resample dialogues. Overlapping phrases and repeated physical placements are dependent. Wrong-stream text and duplication measure transcription attribution. They cannot establish hallucinated acoustic content.

The frequent appearance of the same unique phrase on multiple outputs motivates checking cross-stream agreement when scoring recovery. In this experiment duplication may arise from cross-talk, limited target conditioning, or recognizer behavior. These are overlapping phrase instances on the same speech. The data do not distinguish which acoustic mechanism produced each transcript.

## What was added to each target transcript?

We enumerated all 60,330 four-word candidates inside decoded target segments. The source reference is consulted only after matching other predicted streams and the raw transcript. The target references cover all 65 dialogues. A match can occur at any time in the matching source text.

| Candidate absent from raw | Count | Only intended source | Only another source | Unmatched |
| --- | --- | --- | --- | --- |
| One output | 12440 | 644 | 216 | 11580 |
| Several outputs | 11970 | 913 | 1231 | 9826 |

![replay_candidate_source_support](../figures/replay_candidate_source_support.png)

All decoded four-word candidates on 616 target streams from 260 original recordings. Each sequence counts once in a target ASR segment. Source transcripts supply four mutually exclusive reference categories. Duplicate predictions require a matching phrase on another stream with at least 150 ms segment overlap. Raw presence uses the whole raw-channel transcript. Intervals resample all 65 source dialogues. Unmatched text need not represent generated sound.

Agreement between predicted streams alone was insufficient to verify target attribution. A four-word sequence absent from a source transcript can reflect a single ASR substitution or differences in tokenization. The number of unmatched word sequences does not estimate fabricated acoustic events.

## Timed two-pass ASR with confidence-based reprocessing

Original session-0 Kaldi lattices set a lower-quartile margin threshold on 544 development utterances. Each of the 54 held-out recordings contributed one new source utterance. The cohort excludes all development source IDs, all IDs from the earlier first-utterance experiment and repeats within the new cohort. Original utterance boundaries were supplied.

| Inputs | Reprocessed | Changed transcript | Fully recovered | Newly damaged |
| --- | --- | --- | --- | --- |
| 54 | 13 | 13 | 0 | 0 |

| System | Word errors | Words | WER |
| --- | --- | --- | --- |
| Raw reference mic | 345 | 1208 | 28.56% |
| Live confidence selection | 473 | 1208 | 39.16% |
| Reference upper bound on attempted outputs | 340 | 1208 | 28.15% |

The raw cohort phase including confidence took 17.3 s. Reading the synchronized arrays, running the 100-update Small separator, both-stream ASR, confidence comparison and output persistence brought the real CPU cohort wall time to 171.3 s, for 417.6 s of input and RTF 0.410. Scoring references were applied after output persistence. Concurrent machine load limits absolute time comparisons. The development threshold controls candidate admission and gives no hard compute limit.

![spatialnet_live_confidence_damage](../figures/spatialnet_live_confidence_damage.png)

Real two-pass LibriCSS ASR with oracle utterance boundaries. Original Kaldi sentence margins selected 13 of 54 source-disjoint utterances for seven-channel, 100-update SpatialNet reprocessing. The left panel contains all triggered utterances. The right compares exact utterance fractions on the complete cohort with development-only four-bin estimates, with intervals resampling nine parent sessions. A gap measures competing paths within that stream, and the one-path native sentinel can give an empty transcript a large margin.

The separate four-bin reliability table uses development exact-sentence labels and was also applied to selected test streams. It estimates sentence correctness. Follow-up evaluation with estimated boundaries and an independently trained separator is necessary for deployment conclusions.

### MagicData-RAMC test conversations

Three locally trained models processed the entire official test roster. All 43 waveforms and all 43 transcripts matched the complete OpenSLR distribution by SHA256. On the literal author RTTM conversion, pooled DER was baseline 324.5%, hybrid_alpha1 172.7%, hybrid_alpha2 139.1%. This conversion includes the G00000000 track for unattributed events.

### MagicData-RAMC participant and event-track scoring

The 43 original test dialogues contain two identified participants each. G00000000 labels 2,358 intervals with sound-event tags. The author preparer writes these rows to RTTM. The participant-only diagnostic removes the unattributed rows from the reference and scores the entire recording with identical model outputs.

| Local model | Reference | Count MAE | Exact / 43 | Pooled DER |
| --- | --- | --- | --- | --- |
| baseline | all annotation tracks | 1.56 | 0 | 324.53% |
| baseline | identified participants | 2.56 | 0 | 338.12% |
| hybrid_alpha1 | all annotation tracks | 1.65 | 1 | 172.65% |
| hybrid_alpha1 | identified participants | 1.58 | 0 | 179.47% |
| hybrid_alpha2 | all annotation tracks | 1.60 | 6 | 139.06% |
| hybrid_alpha2 | identified participants | 1.35 | 0 | 143.75% |

![ramc_reference_count_ta](../figures/ramc_reference_count_ta.png)

Speaker-count error on the same frozen model outputs for 43 MagicData-RAMC test dialogues. The author conversion retains each event row in the RTTM. Each dialogue has two identified participants and one shared label for unattributed events. Removing that label changes the reference inventory. Error bars show 95% recording-bootstrap intervals. Full-waveform DER under each reference is available in the source scores.

### MagicData-RAMC participant and event-track scoring

The 43 original test dialogues contain two identified participants each. G00000000 labels 2,358 intervals with sound-event tags. The author preparer writes these rows to RTTM. The participant-only diagnostic removes the unattributed rows from the reference and scores the entire recording with identical model outputs.

| Local model | Reference | Count MAE | Exact / 43 | Pooled DER |
| --- | --- | --- | --- | --- |
| eda_baseline | all annotation tracks | 1.56 | 0 | 328.38% |
| eda_baseline | identified participants | 2.56 | 0 | 342.09% |

![ramc_reference_count_eda](../figures/ramc_reference_count_eda.png)

Speaker-count error on the same frozen model outputs for 43 MagicData-RAMC test dialogues. The author conversion retains each event row in the RTTM. Each dialogue has two identified participants and one shared label for unattributed events. Removing that label changes the reference inventory. Error bars show 95% recording-bootstrap intervals. Full-waveform DER under each reference is available in the source scores.

### DIHARD III publisher evaluation sample

The publisher provides a matched 49.32-second mono FLAC, RTTM and speech labels for DH_EVAL_0002. The union of the original 31 speaker turns agrees with its speech labels. The four full-waveform scores used local EEND weights and matched NIST error times. The challenge UEM is unavailable for this sample.

| Local model | First-stop count | Reference speakers | Sample DER |
| --- | --- | --- | --- |
| baseline | 5 | 3 | 305.57% |
| hybrid_alpha1 | 1 | 3 | 54.62% |
| hybrid_alpha2 | 1 | 3 | 45.74% |
| eda_baseline | 4 | 3 | 245.23% |

The DIHARD III development catalog links to a DIHARD II example. The public NIST SRE 2000 sample has a Switchboard-2 header. Neither sample entered the corresponding target test score.

## Selective target processing on original LibriReplay recordings

All 260 physical arrays from 65 dialogues received the same raw Silero/Whisper first pass. Processing every supplied target with the 28-update PATSE model reduced cpWER edits on 120 recordings, increased them on 135 and tied on 5. Harmed recordings accumulated 6067 extra edits. The original release supplies the target directions and roster.

![replay_budget_word_errors](../figures/replay_budget_word_errors.png)

All 260 arrays from 65 held-out dialogues. Each action processes all supplied targets in one recording using a 28-update PATSE checkpoint and fixed Whisper/Silero decoding. Lines show exact recording-level cpWER edit counts under the same incremental stage-time budget. Random is the mean of 100 orders. The oracle uses reference words and a binary knapsack. The right panel sums added edits only on recordings where processing increased errors. All points represent offline timing replay with supplied target rosters. Full cost and per-recording values accompany the figure.

The ledger contains 1056.9 raw VAD/ASR stage-seconds, 6682.6 additional extraction and target decoding seconds, and 0.72 seconds for all channel-quality measurements. Each action is rounded up to 0.1 seconds for the exact binary knapsack. Confidence uses word density as a proxy. The oracle uses evaluation references. Conditional intervals resample dialogues while retaining the realized schedule. Schedules use measured time for budget admission. They do not measure a deployed scheduler, direction acquisition, or model startup.

## AISHELL-4 original Mandarin far-field test meetings

Three local EEND-TA checkpoints processed all 20 original held-out meetings. The evaluation retains overlap, scores the full recording with zero collar and uses the recorded eight-channel mean for the mono frontend. NIST md-eval independently verified all 60 meeting/profile conditions with a maximum component difference of 0.000000 seconds.

| Objective | Exact count / 20 | Pooled DER | Miss / FA / CF (%) | JER | Turns missed / total |
| --- | --- | --- | --- | --- | --- |
| baseline | 1 | 255.7% | 1.1 / 235.5 / 19.0 | 83.6% | 1783 / 10541 |
| hybrid_alpha1 | 4 | 387.0% | 0.3 / 376.0 / 10.7 | 82.2% | 487 / 10541 |
| hybrid_alpha2 | 0 | 491.9% | 0.3 / 486.3 / 5.3 | 81.1% | 136 / 10541 |

The publisher supplied the meeting annotations and native evaluation audio. These transfers use locally trained weights. Repeated speakers and recording rooms may reduce the number of independent comparisons. The archived per-turn predictions retain source speaker identities, overlap and timing.

## AliMeeting original Mandarin far-field test meetings

Three local EEND-TA checkpoints processed all 20 original held-out meetings. The evaluation retains overlap, scores the full recording with zero collar and uses the recorded eight-channel mean for the mono frontend. NIST md-eval independently verified all 60 meeting/profile conditions with a maximum component difference of 0.000001 seconds.

| Objective | Exact count / 20 | Pooled DER | Miss / FA / CF (%) | JER | Turns missed / total |
| --- | --- | --- | --- | --- | --- |
| baseline | 1 | 210.3% | 0.3 / 205.6 / 4.4 | 60.1% | 490 / 16358 |
| hybrid_alpha1 | 1 | 263.0% | 0.2 / 260.1 / 2.7 | 58.4% | 73 / 16358 |
| hybrid_alpha2 | 4 | 215.7% | 0.3 / 211.1 / 4.3 | 58.7% | 105 / 16358 |

The publisher supplied the meeting annotations and native evaluation audio. These transfers use locally trained weights. Repeated speakers and recording rooms may reduce the number of independent comparisons. The archived per-turn predictions retain source speaker identities, overlap and timing.

## Matched EEND-EDA and EEND-TA architecture comparison

Both decoupled objectives used the same 128 original local training recordings, 61 development recordings, seed and 150-epoch schedule. Each model averaged its ten best validation checkpoints. The test inputs have identical full recording and source identities. EDA inference fixes the frame permutation independently for each recording. Original large-scale pretraining is missing.

Independent NIST scoring verified 732 local TA and EDA recording/profile conditions. The maximum absolute time-component difference was 0.000001 seconds.

| Corpus | Architecture | Sessions | DER | JER | Exact first stop | Turn misses |
| --- | --- | --- | --- | --- | --- | --- |
| libricss | TA | 54 | 91.3% | 94.5% | 0 | 3812 |
| libricss | EDA | 54 | 99.8% | 99.8% | 0 | 4433 |
| notsofar | TA | 129 | 95.3% | 97.0% | 14 | 26231 |
| notsofar | EDA | 129 | 83.4% | 90.5% | 41 | 22444 |

![beyond_der_attractor_count](../figures/beyond_der_attractor_count.png)

First-stop count accuracy and absolute error for EEND-TA and EEND-EDA trained on the same 128 local recordings. Model selection used 61 development recordings. The two held-out panels use all 54 LibriCSS and 129 NOTSOFAR sessions. Uncertainty resamples parent sessions; original 80,000-hour pretraining is unavailable.

Per-utterance coverage is stored for both architectures, including losses of previously detected speech. Identity assignments for this retrospective comparison are independently matched to the session reference. Each reported difference has a parent-session bootstrap interval.

## Original NOTSOFAR simulation with source-aligned supervision

We acquired 12 predetermined three-second crops from six independent original 1000-hour release shards, using the authors’ train/validation partition. All seven PCM channels and three ground-truth slots retain their sample positions and scales. On all 12 crops, the sum of direct/early, late-reverberation and noise components agrees with the mixture within the quantization bound. The complete source archive spans 5.27 TB. Local receipts identify the byte range of every sample array from the pinned upstream revision.

The 61.1M-parameter Conformer separation component received six updates on three training scenes, using reference activity to condition the model. On six prespecified crops in three other scenes, mean absolute mask error fell from 0.4792 to 0.4115 over 1015 unambiguous frame centres. Fourteen slots contained labelled speech. After the cited seven-microphone MVDR, mean target SI-SDR was -7.10 dB compared with -6.50 dB on the raw reference microphone. Only 4/14 improved. Each target used its original direct/early image with fixed slot identity. The noise head has no supervised term under the printed formula. A six-update oracle-activity pilot does not establish full MCA performance or causality.

The clip-level loss, native waveform hashes, activity flags, per-slot output RMS and timing are retained under results/metrics/mca_original_simulation. Source registration and the original room responses are known for this simulation. RTM, joint NSD/MC training and adaptation/distillation remain open.

## Mask quality and the value of additional microphones

Research question. Does a wider microphone subset improve separation when uncertainty about target activity is held constant? Each comparison uses the same physical mixture, frame clock, reference microphone, ground-truth direct/early target image and exact set of 14 active target slots. We compute each method’s masks once on seven channels, then vary only the signal inputs to the beamformer. Oracle masks use the three released early images plus the residual signal.

| Mask source | 2 microphones | 4 microphones | 7 microphones | Best fixed → per-slot oracle |
| --- | --- | --- | --- | --- |
| learned | +0.02 dB | -0.22 dB | -0.60 dB | +0.02 → +0.11 dB |
| oracle | +4.71 dB | +9.62 dB | +12.07 dB | +12.07 → +12.10 dB |

![mca_original_sim_spatial_masks](../figures/mca_original_sim_spatial_masks.png)

Effect of beamformer channel count with the time-frequency masks held fixed on six three-second validation crops from three original NOTSOFAR simulation scenes. Filled diamonds show means over the same 14 active target slots and open circles show scene means. The right panel gives the empirical distribution of each slot’s full-array minus two-microphone SI-SDR. The learned separation component received six updates and reference activity. Oracle masks use the original source images. The small number of scenes limits population inference.

Interpretation. The seven-microphone configuration reproduced the cited implementation exactly. Increasing the aperture added more benefit with reference-derived masks. Under the six-update pilot the best fixed subset already recovered most of the attainable mean gain. This result supports testing mask or target verification before attributing poor performance to sensor count. Three simulated scenes, reference activity as model input, fixed subset geometry and undertraining limit the inference. This experiment measures acoustic target recovery and includes no ASR success criterion.

## Temporal context in mask estimation and spatial covariance

The same 33 active targets in 12 crops from 6 previously unused validation scenes were scored at the same microphone and on identical samples. The 3-second and 12.8-second transforms agreed exactly on their shared frame grid. All five actions used the original seven-channel recording, the six-update model where applicable, and known speaker activity.

| Changed operation | Paired SI-SDR change (dB) | Scene-bootstrap 95% interval | Targets improved |
| --- | --- | --- | --- |
| Learned mask context | +0.29 | +0.18 to +0.52 | 24 / 33 |
| Learned-mask SCM context | -0.18 | -0.36 to +0.00 | 19 / 33 |
| Reference-mask SCM context | -1.01 | -1.86 to -0.34 | 5 / 33 |

![mca_mask_and_covariance_context](../figures/mca_mask_and_covariance_context.png)

Effect of increasing context from 3 to 12.8 seconds on the same central target samples. The first comparison changes only learned mask context, the second extends the covariance with learned full-context masks, and the third extends the covariance with reference-derived masks. Six independently selected original NOTSOFAR validation scenes supply twelve crops. The seven-channel array, reference microphone and six-update MC weights are fixed. Intervals resample scenes, and activity conditioning uses original target labels.

Extending the learned mask context improved the mean on these targets. Extending the covariance window with the reference mask reduced mean SI-SDR. The speech mixtures and reference images vary over time. Six scenes and a model trained on three-second crops limit extrapolation to the original MCA system.

### Geometric conditioning on one independent physical replay dialogue

The physical microphone centres come from the manufacturer PCB. The array pose and channel correspondence were estimated on three separate calibration dialogues. Median leave-one-dialogue-out pair-delay errors were 0.140, 0.221 and 0.369 samples at 16 kHz. Near-square symmetry leaves several internal label/rotation combinations close in predicted delay.

| Action | Target / placement pairs | eSTOI at −5 ms | Registered eSTOI | eSTOI at +5 ms |
| --- | --- | --- | --- | --- |
| raw | 12 | 0.276 | 0.301 | 0.299 |
| geometry | 12 | 0.262 | 0.282 | 0.280 |
| empirical | 12 | 0.262 | 0.282 | 0.280 |

The four physical placements reuse all three source streams from one held-out conversation. The full-session cross-correlation with clean playback sets one timing shift for all actions. These twelve observations cannot support a population interval.

| Action | Reference words | cpWER |
| --- | --- | --- |
| raw_single | 1532 | 91.84% |
| geometry | 1532 | 85.77% |
| empirical | 1532 | 86.55% |

### SpatialNet original training speech integrity

Both original OpenSLR archives passed the publisher MD5 checks. A second local read checked the SHA256 of each of the 132,553 FLAC files. The one-, two- and three-source examples generated by the original mixer agree sample for sample across storage paths. The eighth and first periodic Small checkpoints were evaluated separately on the verified original mixer. Native gpuRIR allocation pressure interrupted subsequent batches. Each saved update can be resumed. Final model selection still requires the full training and development run.

## SpatialNet after the first supervised updates

Training and validation used disjoint original NOTSOFAR simulation scenes for a linear active-speaker-count readout. On 1,027 eligible validation frames, the reference log spectrum gave 519 exact counts, the initial representation 365 and the one-update representation 381. The three-scene fit and different feature dimensions limit comparisons.

![spatialnet_simulation_representation](../figures/spatialnet_simulation_representation.png)

Left, simultaneous-speaker count from a frozen linear probe fit on three training scenes and scored on three held-out scenes of the original NOTSOFAR simulation. The input is reference-microphone log magnitude or the frequency-averaged final SpatialNet representation. Points represent individual scenes and horizontal marks pool frames. Right, each line compares the same target with two or fewer active sources on the crop. Blind SpatialNet receives oracle output assignment. MCA receives oracle activity. These partially trained models cannot establish a ranking of converged systems.

Of 14 original source slots, 3 had no assignable stream under the two-output constraint. On the 5 targets from crops within capacity, the one-update blind separator changed SI-SDR by -18.21 dB. The six-update MCA path with reference activity changed it by -1.06 dB. Neither comparison estimates final model quality.

The eighth-update checkpoint processed the first published oracle-boundary utterance of each of 54 held-out LibriCSS recordings (9 parent sessions, 1,128 words). The same original BLSTM/Kaldi recognizer made 281 errors on the raw channel and 397 on the reference-selected best separated stream. WER increased from 24.91% to 35.20%. The paired parent-session bootstrap interval for the increase spans 6.47 to 14.41 percentage points. Eight updates and one utterance per recording limit interpretation.

The first regular checkpoint at update 100 had 388 separated-stream errors on the same 1128 reference words, or 34.40% WER. Raw WER remained 24.91%. The same native decoder, development setting, speech and stream selection were used. This exploratory comparison was scheduled after the eight-update evaluation and did not select a training epoch.

## Original EEND mixture generation at one to eight speakers

The cited EEND generator and renderer produced 8 original-derived recordings with 531 source placements and 1.292 hours of audio. Actual LibriSpeech clean 460-hour sources, the released MUSAN background recordings, original 16 kHz SLR26 impulse responses, the published speaker-dependent exponential pauses and the cited global-silence reduction were used. All source placements agreed sample for sample with the independent native renderer. Original training mixture identities, the full LibriSpeech 960-hour source pool and pretrained weights remain outstanding.

| Objective | Exact count / 8 | Mean count bias | Pooled DER |
| --- | --- | --- | --- |
| baseline | 1 | +0.50 | 206.67% |
| hybrid_alpha1 | 1 | -0.62 | 150.17% |
| hybrid_alpha2 | 2 | -0.50 | 170.86% |

Each preexisting local model was evaluated on the first 220 seconds of each scene, or the entire shorter recording. The 24 conditions underwent an independent NIST time-component check. Maximum discrepancy was 0.0000005 s. Each roster has a single scene. This is a diagnostic with a known acoustic clock and separate model training. There is insufficient replication to estimate a speaker-count trend.

A separate EEND-TA training process completed 3 BF16 updates with global batch 2, 220-second crops and a 100,000-step Noam warmup. The shared inference loader restored every parameter exactly. This checks the optimizer and checkpoint interface. Convergence and the paper's 2.5-million-update pretraining remain unverified.

## Matched localization recovery and damage under common gain

On 12 original RSL test recordings, 1,866 identical active 250 ms frames were evaluated twice. A common gain across physical microphones made 73 previously incorrect directions correct and lost 15 previously correct directions. Accuracy within 10 degrees changed by +3.11 percentage points. The paired recording bootstrap interval spans 2.12 to 4.16 points. Abstentions changed from 206 to 61.

These transitions use the same audio, reference direction, original checkpoint and frozen signed-bin decoder. Common gain preserves microphone phase differences. Static sources, repeated room conditions, the local activity detector and unresolved author level normalization limit generalization to moving or overlapping speakers.

![rsl_test_gain_transitions_first12](../figures/rsl_test_gain_transitions_first12.png)

Effect of a common waveform gain on the original PhaseCoder azimuth predictions over 12 RSL test recordings. Each line follows one recording on identical active 250 ms frames. The thick line pools frames. Bars report matched changes in correctness, with absolute counts above each bar. Abstentions count as errors. The signed-bin decoder and activity detector are qualified local choices.

## Matched localization recovery and damage under common gain

On 36 original RSL test recordings, 5,457 identical active 250 ms frames were evaluated twice. A common gain across physical microphones made 348 previously incorrect directions correct and lost 165 previously correct directions. Accuracy within 10 degrees changed by +3.35 percentage points. The paired recording bootstrap interval spans 2.50 to 4.21 points. Abstentions changed from 571 to 129.

These transitions use the same audio, reference direction, original checkpoint and frozen signed-bin decoder. Common gain preserves microphone phase differences. Static sources, repeated room conditions, the local activity detector and unresolved author level normalization limit generalization to moving or overlapping speakers.

![rsl_test_gain_transitions_pre_reset36](../figures/rsl_test_gain_transitions_pre_reset36.png)

Effect of a common waveform gain on the original PhaseCoder azimuth predictions over 36 RSL test recordings. Each line follows one recording on identical active 250 ms frames. The thick line pools frames. Bars report matched changes in correctness, with absolute counts above each bar. Abstentions count as errors. The signed-bin decoder and activity detector are qualified local choices.

## Matched localization recovery and damage under common gain

On 80 original RSL test recordings, 12,220 identical active 250 ms frames were evaluated twice. A common gain across physical microphones made 630 previously incorrect directions correct and lost 276 previously correct directions. Accuracy within 10 degrees changed by +2.90 percentage points. The paired recording bootstrap interval spans 2.29 to 3.49 points. Abstentions changed from 1367 to 371.

These transitions use the same audio, reference direction, original checkpoint and frozen signed-bin decoder. Common gain preserves microphone phase differences. Static sources, repeated room conditions, the local activity detector and unresolved author level normalization limit generalization to moving or overlapping speakers.

![rsl_test_gain_transitions_whole](../figures/rsl_test_gain_transitions_whole.png)

Effect of a common waveform gain on the original PhaseCoder azimuth predictions over 80 RSL test recordings. Each line follows one recording on identical active 250 ms frames. The thick line pools frames. Bars report matched changes in correctness, with absolute counts above each bar. Abstentions count as errors. The signed-bin decoder and activity detector are qualified local choices.

## Compute profiles on actual stimuli

| Path | Device | Input | Counted GFLOPs | Measured RTF | GPU MiB |
| --- | --- | --- | --- | --- | --- |
| ArrayDPS | cuda | LOCATA, 400 steps | 195,637.37 | 6.7126 | 2049.4 |
| beyond_der | cuda | 30 s input | 7.12 | 0.0008 | 64.7 |
| mca_separator | cuda | 3 s input | 26.89 | 0.0143 | 295.2 |
| patse | cuda | 4 s input | 149.35 | 0.1340 | 661.6 |
| spatialnet_small | cuda | 3 s input | 90.74 | 0.0392 | 204.9 |
| PhaseCoder | cpu | 250 ms, four physical microphones | 1.96 | 0.0238 | — |

PyTorch counts cover its registered operator formulas. The operation ledger explicitly inventories omitted kernels, including nonlinearities and FFTs. PhaseCoder uses the XLA compiler cost estimate for the original JAX feature and model graph. Allocated CUDA memory excludes external library pools. The input durations, tasks and counting backends differ. Measurements were made with concurrent system load and cannot supply an isolated end-to-end scheduling comparison.

Two fresh uninstrumented ArrayDPS runs used the same original recording, model, seed and 400 steps. The two matched reference-image source correlations were 0.819 and 0.765 after removing gain and optimizing permutation. The operation count describes the instrumented run. Runtime describes its separately identified native counterpart. The experiment does not establish the numerical cause.

A separate backend repeat enabled deterministic PyTorch/cuDNN execution and the cuBLAS deterministic workspace. The decoded float32 samples across all four original output streams were bitwise identical. Container hashes also include non-audio RIFF metadata.

## Exact lexical recovery with uncertain word boundaries

On 128 real four-channel recordings in 32 registered dialogues, 352 source-verified utterance placements had original reference words. Raw and target hypotheses used the same full Whisper Large-v3 decoder. The primary clock translates original playback boundaries by 30 ms. We retain both the frozen segment-midpoint rule and bounds on exact recognition allowing any order-preserving assignment of boundary words. Complete interior ASR segments retain every word.

| Overlapping instances | Action | Certain–possible recoveries | Certain–possible damages |
| --- | --- | --- | --- |
| 348 | empirical | 1–23 | 1–27 |

![replay_word_recovery_damage_first32](../figures/replay_word_recovery_damage_first32.png)

Exact-transcript recovery and damage after target extraction on 32 registered original replay dialogues. Numerators and condition-specific denominators are shown above the bars. Bars score matching original words on utterances with unambiguous segment boundaries for every compared action. A missing denominator is labeled explicitly. Overlap uses the original playback activity. Four physical placements repeat each available source utterance. Intervals at alternative clock offsets and dialogue-cluster intervals are in the source table.

![replay_verified_word_cases](../figures/replay_verified_word_cases.png)

The only timing-certain lexical recovery and damage in this 32-dialogue cohort. The left target regains “how brown”. The right target loses “cried the professor”. Top rows show min/max PCM amplitude and the STFT magnitude of the same real reference microphone. The timeline compares released target/other-speaker activity with Silero segmentation of the raw and extracted audio. Dashed lines mark the acoustically registered original utterance. Word-level times are unavailable. Time zero is local to each panel.

Each bar uses the matched subset with unambiguous boundaries. A denominator of one cannot estimate population risk. The table also covers instances with ambiguous boundaries. Its ranges express temporal ambiguity. Speaker recurrence, repeated placements, target directions supplied and partial source verification limit generalization.

## Exact lexical recovery with uncertain word boundaries

On 260 real four-channel recordings in 65 registered dialogues, 848 source-verified utterance placements had original reference words. Raw and target hypotheses used the same full Whisper Large-v3 decoder. The primary clock translates original playback boundaries by 30 ms. We retain both the frozen segment-midpoint rule and bounds on exact recognition allowing any order-preserving assignment of boundary words. Complete interior ASR segments retain every word.

| Overlapping instances | Action | Certain–possible recoveries | Certain–possible damages |
| --- | --- | --- | --- |
| 724 | empirical | 4–74 | 3–90 |
| 724 | geometry | 4–77 | 3–90 |

![replay_word_recovery_damage_whole](../figures/replay_word_recovery_damage_whole.png)

Exact-transcript recovery and damage after target extraction on 65 registered original replay dialogues. Numerators and condition-specific denominators are shown above the bars. Bars score matching original words on utterances with unambiguous segment boundaries for every compared action. A missing denominator is labeled explicitly. Overlap uses the original playback activity. Four physical placements repeat each available source utterance. Intervals at alternative clock offsets and dialogue-cluster intervals are in the source table.

Each bar uses the matched subset with unambiguous boundaries. A denominator of one cannot estimate population risk. The table also covers instances with ambiguous boundaries. Its ranges express temporal ambiguity. Speaker recurrence, repeated placements, target directions supplied and partial source verification limit generalization.

### Registered replay cohort with physical phase conditioning

All 260 original replay recordings and 616 targets have physical Eq. 7 results under the fitted array pose. With the same 28-update checkpoint and Whisper/Silero decoding, attributed WER is 82.84% and cpWER is 82.26%. Calibration speakers are disjoint. The single-output raw control shares every source recording.

![replay_geometric_target_WER](../figures/replay_geometric_target_WER.png)

Speaker-attributed word error by the angle between playback slots 0 and 1 and the advertised dialogue overlap. All target outputs in a recording share that configuration label. For each recording a locally supervised PATSE pilot uses native geometric phase from an independently fitted microphone-array pose and is decoded with fixed Silero VAD and Whisper Large-v3. Four physical recordings share the same source words. This is a diagnostic subset within the public LibriReplay test release.

![replay_geometric_nearest_angle](../figures/replay_geometric_nearest_angle.png)

Each point pools reference words for a target at its recorded azimuth and the nearest other member of the actual playback roster. Error bars resample source dialogues. Panels use the publisher overlap brackets. Three-speaker placements give the third target a different nearest neighbour from the separation between slots 0 and 1. Directions describe loudspeaker locations throughout a dialogue. They need not correspond to sources active at the same instant. The partial checkpoint, room response and seating configuration limit causal interpretation.

## Word recognition on the SpatialNet authors’ published outputs

The lab’s 110 public WAVs include a seven-channel mix and four trained output tracks for each of ten LibriCSS examples. All 10 mixtures matched one original utterance across the full sample clock and each microphone. The weakest quarter-by-channel correlation was 0.9999998. A further 1 complete secondary utterance was verified within a mixture. Published tracks were decoded with the original LibriCSS BLSTM and Kaldi.

| Output and choice | Examples | Words | Edit errors | WER | New / lost exact vs. demo mix |
| --- | --- | --- | --- | --- | --- |
| Original mix | 9 | 295 | 112 | 37.97% | 0 / 0 |
| Published mix | 9 | 295 | 112 | 37.97% | 0 / 0 |
| 1,000-update Small, oracle | 9 | 295 | 108 | 36.61% | 0 / 0 |
| Published Small, oracle | 9 | 295 | 20 | 6.78% | 3 / 0 |
| Published Large, oracle | 9 | 295 | 23 | 7.80% | 2 / 0 |
| Published Small, sentence margin | 9 | 295 | 118 | 40.00% | 1 / 0 |
| Published Large, sentence margin | 9 | 295 | 123 | 41.69% | 1 / 0 |

![spatialnet_published_stream_recognition](../figures/spatialnet_published_stream_recognition.png)

Native LibriCSS BLSTM/Kaldi recognition on every source-verified anchor in the public SpatialNet demonstration. Markers compare the published mixture channel zero, the local 1,000-update Small and the authors’ trained Small/Large outputs. Separated systems use the lower-error stream given the anchor reference. Grey shading marks the development recording. The authors selected the examples, all at 40% nominal overlap. These points do not estimate the full corpus error rate.

| Size | Margin selects other output | Switches with more word errors | Switches with other-speaker phrase | Other-only phrases, margin / oracle |
| --- | --- | --- | --- | --- |
| large | 4 | 4 | 3 | 20 / 0 |
| small | 4 | 4 | 3 | 22 / 0 |

An other-only phrase is a sequence of four decoded words absent from the complete target reference and present in the transcript of another speaker whose utterance overlaps the anchor. The supporting words lack independent timestamps inside partially overlapping utterances. Phrase matches provide evidence of speaker-content competition within these examples.

Nine test anchors and one development anchor all come from the highest nominal overlap condition. The authors selected the examples. Trained-system output files support this direct rescoring. The released audio does not expose the inference checkpoint, exact processing time or performance on unselected recordings.

## Acoustic verification of the target output on published recordings

| Model | Voice comparison | Words | Edits | ASR margin edits | Reference choice edits | Raw fallbacks |
| --- | --- | --- | --- | --- | --- | --- |
| large | mixture | 295 | 23 | 123 | 23 | 0 |
| large | earlier enrollment | 295 | 41 | 123 | 23 | 1 |
| small | mixture | 295 | 20 | 118 | 20 | 0 |
| small | earlier enrollment | 295 | 38 | 118 | 20 | 1 |

![spatialnet_published_target_verification](../figures/spatialnet_published_target_verification.png)

Target word error rates on nine author-selected LibriCSS test anchors (295 words, seven parent sessions). Thin curves are paired utterances. The bold curve pools their words. Acoustic similarity compares each output with the raw input or two seconds of earlier isolated speech using frozen ECAPA-TDNN. The past-voice condition is supplied the target identity and reference enrollment timing and bypasses one anchor without enrollment. Reference choice is the lower-edit output. All four policies use the same two author outputs per model.

The frozen SpeechBrain VoxCeleb ECAPA-TDNN received mono waveforms and no recognition hypotheses. One choice used the raw mixture at the supplied target interval. The other was given the target speaker and two seconds of earlier isolated speech from a separate source utterance, when available. With no enrollment the latter returned the raw channel. Both score ledgers were sealed before joining transcripts.

All nine test anchors are from seven parent sessions. Shorter or quieter concurrent speakers may be disfavored by similarity to the mixture. The two original trained models could only be tested on the released demonstrations. This exploratory result conditions on author-selected targets and previously inspected ASR performance.

### Transcript consistency on 54 LibriCSS test utterances

At 1,000 optimizer updates the same raw and separated BLSTM/Kaldi transcripts gave 281 raw word edits, 314 fixed stream-zero edits, 310 edits when choosing the most similar transcript to the raw channel, and 289 edits when the reference selected the stream. There were 1,128 target words and 14 ties in the transcript agreement rule. The policy produced 0 newly exact utterances and damaged 0 previously exact utterances. Among-stream agreement uses no reference words. It sees the original utterance boundaries. Per-utterance decisions and separate cause/condition tables are in spatialnet_transcript_consistency/first.

### Transcript consistency on 4479 LibriCSS test utterances

At 1,000 optimizer updates the same raw and separated BLSTM/Kaldi transcripts gave 25550 raw word edits, 28061 fixed stream-zero edits, 27647 edits when choosing the most similar transcript to the raw channel, and 26504 edits when the reference selected the stream. There were 96,585 target words and 1293 ties in the transcript agreement rule. The policy produced 56 newly exact utterances and damaged 83 previously exact utterances. Among-stream agreement uses no reference words. It sees the original utterance boundaries. Per-utterance decisions and separate cause/condition tables are in spatialnet_transcript_consistency/all.

![spatialnet_full_transcript_consistency](../figures/spatialnet_full_transcript_consistency.png)

All 4,479 supplied test utterances from 54 LibriCSS recordings, with reference overlap measured on each utterance. Dots choose between both 1,000-update SpatialNet streams by minimum distance to the raw microphone transcript. Diamonds choose the lower-edit stream using the target reference. Paired 95% intervals resample the parent sessions. The frozen recognizer and supplied segment boundaries are shared. An oracle-selected output is an upper bound on output choice.

### Voice-based output selection on 54 test utterances

| Selection rule | All word edits | Newly exact | Previously exact lost |
| --- | --- | --- | --- |
| Current raw voice | 314 | 0 | 0 |
| Development voice or raw bypass | 300 | 0 | 0 |
| Raw transcript similarity | 310 | 0 | 0 |

Every float in each reconstructed two-stream signal matched its original decoder input by SHA256. The 54 supplied utterances had 1,128 words, 281 raw edits and 289 edits with reference-guided assignment. For 30 utterances a known target speaker had an independent two-second development enrollment whose source ID was absent from the entire test set. The enrollment condition bypassed the others. Acoustic comparison used 12.9 shared-stage CPU seconds. Separation and ASR have additional measured costs.

On exactly the 30 enrollment-eligible utterances, raw, mixture-voice, development-voice and reference-best edits were 138, 151, 157 and 139. Label availability and local training duration limit interpretation.

### Publisher verification of the Mandarin test redistribution

The full 15,470,673,657-byte OpenSLR distribution was decompressed to the gzip checksum. All 43 test audio files and 43 transcripts are byte-identical to the frozen test-only release used to score 129 recording/model combinations. These comparisons verify source identity independently of the model inference. The original object SHA256 is 65d2ff24cc3cd1312d70a008387abea81fd24aa82ac52b18cd1f8630107dc3e5.

## Time-constrained word recognition on NOTSOFAR dev meetings

2 meetings used one recorded microphone and the frozen cross-corpus BLSTM/Kaldi recognizer. Its timed best path matched the independently retained word transcript for every chunk. The diarizers received the same microphone recording. Every recognized token was retained for each assignment. The control with reference activity sees annotated speaker identities and times. Native ASR and alignment used 55.0 CPU wall seconds over 0.20 hours of audio.

| Assignment | Timed reference words | cpWER | Timed tcpWER | Organizer tcpWER |
| --- | --- | --- | --- | --- |
| single_stream | 2927 | 101.40% | 102.43% | 102.39% |
| reference_activity | 2927 | 73.21% | 74.99% | 75.03% |

The timed analysis uses actual reference word intervals with the CHiME8 normalizer applied per token. The organizer column uses the unchanged NOTSOFAR calc_wer with all original turn text, its normalizer and a five-second collar. The two denominators may differ. Some normalized tokens share the same interval. Three lexical test turns have no official word times. Per-utterance word coverage, insertions, assignments and scoring receipts are retained. The local recognizer and single-device selection limit comparisons with official challenge systems.

## Time-constrained word recognition on NOTSOFAR test meetings

129 meetings used one recorded microphone and the frozen cross-corpus BLSTM/Kaldi recognizer. Its timed best path matched the independently retained word transcript for every chunk. The diarizers received the same microphone recording. Every recognized token was retained for each assignment. The control with reference activity sees annotated speaker identities and times. Native ASR and alignment used 3978.7 CPU wall seconds over 13.34 hours of audio.

| Assignment | Timed reference words | cpWER | Timed tcpWER | Organizer tcpWER |
| --- | --- | --- | --- | --- |
| single_stream | 187970 | 111.79% | 114.35% | 114.36% |
| baseline | 187970 | 105.04% | 110.43% | 110.46% |
| hybrid_alpha1 | 187970 | 111.32% | 114.26% | 114.27% |
| hybrid_alpha2 | 187970 | 110.77% | 113.90% | 113.91% |
| eda_baseline | 187970 | 101.85% | 108.82% | 108.86% |
| reference_activity | 187970 | 75.16% | 76.56% | 76.57% |

The timed analysis uses actual reference word intervals with the CHiME8 normalizer applied per token. The organizer column uses the unchanged NOTSOFAR calc_wer with all original turn text, its normalizer and a five-second collar. The two denominators may differ. Some normalized tokens share the same interval. Three lexical test turns have no official word times. Per-utterance word coverage, insertions, assignments and scoring receipts are retained. The local recognizer and single-device selection limit comparisons with official challenge systems.

![notsofar_word_attribution](../figures/notsofar_word_attribution.png)

One fixed microphone and cross-corpus BLSTM/Kaldi recognizer per NOTSOFAR test meeting. The same continuous-time best-path words were assigned to speaker streams using four local 150-epoch diarizers, no diarizer, or supplied reference activity. Every interval retains its Kaldi 10 ms frame clock. Paired conditions use a 5 s tcpWER collar and word-wise CHiME8 normalization. Error bars resample meetings. The reference-activity profile has oracle timing and labels.

## Intermediate SpatialNet checkpoints on the complete original LibriCSS development session

All six original recording conditions from session0 use their released utterance boundaries, seven microphone channels and the same raw-development language-model setting. Every local checkpoint is matched to its saved training protocol. Separation and original BLSTM/Kaldi decoding run on the CPU. The separated score permits a reference-based choice of output stream.

| Updates | Turns | Reference words | Raw WER | Two-stream WER | Fully recovered | Damaged |
| --- | --- | --- | --- | --- | --- | --- |
| 1000 | 544 | 10798 | 24.96% | 24.68% | 18 | 10 |
| 2100 | 544 | 10798 | 24.96% | 23.49% | 14 | 5 |

These checkpoints come from intermediate training updates. Session0 is one independent development session, with six recording conditions. Original utterance hypotheses, per-stream errors and checksums are saved for every batch.

![spatialnet_dev_checkpoint_words_paired](../figures/spatialnet_dev_checkpoint_words_paired.png)

Word error rate on all 544 released LibriCSS session0 development utterances using the original BLSTM/Kaldi decoder. All conditions share the raw-development language-model weight and insertion penalty. For each multichannel checkpoint the reference selects one of two actual output streams. Word counts weight the aggregate. The six recording conditions share one parent session.

All conditions use the same raw-development decoder settings. Each overlap condition is one recording of the same parent session. The condition and utterance tables preserve reference-word denominators and counts of previously correct utterances lost.

Between 1,000 and 2,100 updates, 169 utterances had fewer word edits and 122 had more. There were 12 newly exact and 11 previously exact utterances lost. Selecting the lower edit count separately for every utterance after seeing its reference would avoid another 190 edits relative to the stronger fixed checkpoint on this development session.

## Where reference speakers lose access to the decoder

For each initial miss, intersect its exact scoring interval with the 10 ms frames on which the corresponding estimated identity was selected. Replay original posterior thresholding on each device. A response with less than half a turn of available frames cannot pass the registered 50% activity criterion.

| Outcome | All turn/device instances | Without overlap | With overlap |
| --- | --- | --- | --- |
| Unmapped identity | 6856 | 289 | 6567 |
| No selected window | 5149 | 50 | 5099 |
| Under 50% support | 252 | 3 | 249 |
| Sufficient support, missed | 8396 | 258 | 8138 |
| Recovered | 284 | 168 | 116 |

![notsofar_nsd_enrollment_support](../figures/notsofar_nsd_enrollment_support.png)

Disposition of turns missed by spectral clustering before the released single-channel NSD refinement, using the cluster identity mapping fixed on each device. Window support measures the union of original 10 ms frames on which the identity was supplied to the decoder. Each original turn is evaluated on two physical devices. The five outcomes partition initial misses. The confidence intervals resample all devices of each meeting together 4,000 times.

## Missed-turn recovery across two physical arrays

The same 19,331 reference turns in 80 meetings are scored against the Plaza spectral-clustering identities. The Rockfall arrays use predicted cluster overlap to associate their streams with Plaza. Both captures use one physical channel. Alternative actions can also use the released DCF neural diarizer.

| Action | Recovered | Unique | Previously covered, now lost |
| --- | --- | --- | --- |
| plaza_nsd | 114 | 43 | 67 |
| rock_sc | 606 | 18 | 1543 |
| rock_nsd | 719 | 74 | 1390 |

![notsofar_sc_array_complementarity](../figures/notsofar_sc_array_complementarity.png)

Activity recovery with the Plaza spectral clusters as a fixed initial speaker inventory. Rockfall clusters are matched to Plaza predictions using full-recording overlap without reference identities. Refining a cluster retains its enrollment identity. All methods use one original channel per array. A reference turn is initially missed below 5% coverage and recovered at 50% coverage. Damage counts previously covered turns that fall below 50%. The oracle can keep the initial prediction. Unique recovery is a subset of each recovered count.

Per-turn reference-based action selection covers 780 of 10,268 initial misses. The best single action covers 719. Choosing an action using the correct answer gives an offline upper bound. Its score assumes access to both captures, and its cost does not represent an online selector.

## Diarization refinement on all 160 official challenge arrays

All 80 meetings contribute two original microphone arrays. On channel zero of each array, the native spectral clustering output supplies estimated enrollment to the available NSD checkpoint. All predicted activity intervals were scored against the same original references with no collar and overlap included. The native interval totals agreed with NIST scoring on every recording.

| System | DER | Miss | False alarm | Confusion | Mean device JER |
| --- | --- | --- | --- | --- | --- |
| SC_initialized_NSD | 46.31% | 30.04% | 6.33% | 9.94% | 49.91% |
| spectral_clustering | 44.03% | 33.13% | 1.73% | 9.17% | 49.05% |

![notsofar_initializer_full](../figures/notsofar_initializer_full.png)

Change in diarization errors after the released NSD component refines a spectral-clustering initialization. The same microphone channel is retained in both conditions for each of 160 recordings across 80 official NOTSOFAR challenge meetings. Negative differences indicate fewer errors. Scores include overlap with zero collar. Intervals resample complete meetings 4,000 times, retaining both arrays per meeting. The available NSD weight comes from the single-channel DCF release.

| Reference activity | Misses before | Recovered, fixed ID | Covered before | Damaged, fixed ID |
| --- | --- | --- | --- | --- |
| all | 20937 | 284 | 15726 | 125 |
| zero overlap | 768 | 168 | 3546 | 13 |
| any overlap | 20169 | 116 | 12180 | 112 |

The fixed-identity counts use the original clustering-to-reference association for both outputs. Each utterance can appear on two physical devices. The released initialization checkpoint and transfer corpus differ from the trained MCA study.

### How many missing words can a speaker-assignment change appear to recover?

Among 25,186 eligible reference utterances, 24,843 had at least one missing or substituted reference word under the local decoupled TA. The best single local activity profile restored all reference words in 98 of these turns. The profile union covered 134. Every candidate starts with identical recognized words and the full-session reference permutation for its own profile is available during scoring. This measures attribution sensitivity. Insertions remain in separate time-stamped records and do not contribute to the coverage indicator.

![notsofar_identity_word_coverage](../figures/notsofar_identity_word_coverage.png)

Word coverage gained or lost relative to the locally trained decoupled TA on 129 held-out NOTSOFAR meetings. Every action sees the same raw-channel Kaldi words. A covered reference utterance has all of its timed reference words correctly aligned under the 5 s tcpWER assignment. Insertions have their own ledger and are excluded from this coverage definition. Each profile receives a session-wide reference permutation only during scoring. Ref. activity additionally supplies reference timing and speaker labels during word assignment.

## Unassigned words and the meaning of speaker recovery

The four local diarizers saw the same 129 recordings. The ASR path and every recognized word time were identical. The anchored rule preserves the baseline lexical permutation and links each alternative stream to the original predictions by maximum positive activity overlap. The assigned-only rule additionally withholds speaker credit from words that overlap no estimated track.

| Scoring rule | Initially covered | Initially incomplete | Best fixed gains | Union gains |
| --- | --- | --- | --- | --- |
| anchored | 343 | 24843 | 196 | 231 |
| attributed_only | 30 | 25156 | 196 | 218 |

![notsofar_word_identity_alignment](../figures/notsofar_word_identity_alignment.png)

Reference turns gaining or losing complete timed-reference-word coverage on 129 NOTSOFAR meetings. Every action uses the same original microphone and Kaldi words. Rematch uses a separate optimal speaker permutation per action. Fixed ID uses overlap between predicted activities and freezes the baseline lexical assignment, including its unassigned stream. Assigned only also prevents unsupported words from receiving a speaker identity. Each rule uses its own baseline. Extra hypothesis words are counted separately.

All baseline word errors and all baseline per-turn indicators under the anchored rule reproduced the independent native timed-word scorer. A gain means all reference words in the turn are correctly aligned under this rule. Insertions have a separate time-stamped ledger. Session-wide identity links use future audio. Removing the fallback ID changes the initial set of covered turns.

### Observed SpatialNet training throughput

A single uninterrupted Small training process completed 2,020 optimizer updates in 109.40 minutes between logged steps 20 and 2040. Across 101 successive 20-step intervals, the median was 3.19 seconds per update, with 10th and 90th percentiles of 2.76 and 3.86. Timing includes source access, mixture simulation, backpropagation and intermediate checkpointing. The local Large checkpoint has eight updates and no corresponding steady-state interval. The published LibriCSS stopping epoch and training duration remain unverified.

## Dereverberation on original SpatialNet demonstration speech

| Condition | Public recordings | Raw SRMR | WPE | WPD | SpatialNet-Small | SpatialNet-Large |
| --- | --- | --- | --- | --- | --- | --- |
| near | 5 | 3.66 | 6.43 | 7.42 | 8.12 | 7.70 |
| far | 5 | 3.81 | 5.58 | 5.64 | 7.74 | 7.79 |

![spatialnet_published_reverb](../figures/spatialnet_published_reverb.png)

SRMR on all ten near/far REVERB examples released by the SpatialNet authors. Gray lines connect six published outputs from the same example. Dark points show the five-example condition mean. The original unnormalized time-domain SRMR method is run with the open MATLAB implementation by the metric authors. Its numerical comparison to the challenge answer sheet is retained. No dry reference, reference transcript or full split identity is assumed.

All 60 single-channel public output files were scored at their native 16 kHz. The open source SRMR implementation by the metric authors matched its MATLAB reference to 1e-8. Against the original organizer’s ten 8 kHz validation inputs converted to 16 kHz, the largest absolute difference from the challenge answer sheet was 0.0757. These are reference-free SRMR values on selected outputs. The model’s multichannel input and dry speech references for these ten real recordings are unavailable on the demonstration page.

## Acoustic recovery on the same validation source images

Five three-second validation crops from three independent NOTSOFAR simulation scenes contain at least two active sources each. Raw, processed and direct/early target speech share microphone zero, 8 kHz bandwidth and the exact scored interval. The fixed choices used the released 400-step blind prior, a six-update MC separator with MVDR and the 1,000-update two-stream SpatialNet.

| Cohort / threshold | Sources | ArrayDPS 4 | ArrayDPS 7 | MCA | SpatialNet | Union |
| --- | --- | --- | --- | --- | --- | --- |
| all / 0.0 dB | 13 | 5 | 7 | 5 | 0 | 10 |
| all / 1.0 dB | 13 | 4 | 5 | 0 | 0 | 7 |
| all_systems_emit / 0.0 dB | 10 | 5 | 6 | 3 | 0 | 8 |
| all_systems_emit / 1.0 dB | 10 | 4 | 4 | 0 | 0 | 6 |

![notsofar_matched_extractor_sources](../figures/notsofar_matched_extractor_sources.png)

Change from raw microphone zero on the same 8 kHz direct/early source image for every method. Black dividers separate five real samples of the released NOTSOFAR simulator, drawn from three validation scenes. A plus denotes gain above 1 dB. A cross denotes a target unassigned by the two-output model. The published 400-step ArrayDPS prior receives active source count, MCA receives oracle activity, and SpatialNet has two outputs after 1,000 local updates. This is a matched supplementary transfer, with distinct degrees of supervision.

MCA received time-varying source activity, whereas ArrayDPS received the active source count. Blind-system scores use one-to-one reference assignment for analysis. Three sources have no independent SpatialNet output on account of its two-stream capacity. The seven-microphone ArrayDPS invocation extends the microphone conditions tested in the paper. A positive SI-SDR change establishes acoustic improvement on that source image. No words or missed speaker identities are inferred from it.

## Original word recognition as SpatialNet training progresses

| Updates | Words | Raw WER | Separated WER | Recovered exact | Newly damaged |
| --- | --- | --- | --- | --- | --- |
| 8 | 1128 | 24.91% | 35.20% | 0 | 1 |
| 100 | 1128 | 24.91% | 34.40% | 0 | 1 |
| 1000 | 1128 | 24.91% | 25.62% | 0 | 0 |

![spatialnet_partial_learning](../figures/spatialnet_partial_learning.png)

Original BLSTM/Kaldi word error on the first supplied utterance in each of 54 LibriCSS test recordings, 1,128 words in total. Points pair the same recordings and raw channel with reference-selected two-stream outputs at three intermediate optimizer updates. Intervals resample nine parent sessions. Update number is categorical. Training and original-paper performance remain incomplete.

The three checkpoints share the same training trajectory. Raw and separated speech pass through the original BLSTM and Kaldi decoder. Each comparison takes the reference-best of the two separator outputs. The training recipe contains one million planned updates. These measurements establish how an early conclusion changes with training on these utterances.

### Every supplied LibriCSS test utterance at 1,000 updates

| Condition | Utterances | Words | Raw WER | Separated WER | New exact | Lost exact |
| --- | --- | --- | --- | --- | --- | --- |
| all | 4479 | 96585 | 26.45% | 27.44% | 85 | 83 |
| source absent from dev | 3533 | 76949 | 26.87% | 27.98% | 64 | 69 |
| source repeated from dev | 946 | 19636 | 24.84% | 25.31% | 21 | 14 |
| initial SC miss | 301 | 3076 | 59.59% | 58.39% | 2 | 1 |
| initial SC miss and source absent from dev | 242 | 2626 | 58.83% | 58.30% | 2 | 1 |

The original speaker-activity initializer defines its own 301 misses. The ASR here receives the correct boundaries for every utterance, including those misses. Exact word recovery in this table is conditional on having those boundaries. The combined separation/decoder group wall time was 5099.2 s and the peak tracked PyTorch GPU allocation was 274 MiB. The same recording can have overlapping utterance inputs.

## Steering choice under the same word references and time budget

Each row uses all four placements of every included source dialogue. The two actions use identical checkpoint weights, target rosters and decoding settings. The no-action choice preserves the same raw transcript. Counts across the overlap rows form a partition. The pooled row, when present, contains those same recordings.

| Overlap (%) | Dialogues | Words | Raw cpWER | Empirical delay | Eq. 7 geometry | Paired difference, 95% (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| 0-25 | 21 | 14,616 | 64.76% | 82.07% | 82.28% | +0.01 to +0.41 |
| 25-50 | 19 | 16,796 | 72.31% | 79.55% | 79.59% | -0.48 to +0.56 |
| 50-75 | 12 | 15,044 | 80.36% | 83.97% | 83.93% | -0.49 to +0.47 |
| 75-100 | 13 | 17,520 | 83.73% | 82.71% | 83.37% | -0.07 to +1.33 |
| all | 65 | 63,976 | 75.61% | 82.03% | 82.26% | -0.05 to +0.53 |

Across 65 dialogues (all overlap), allowing both steering actions plus bypass saved 2177 raw word edits. The better single steering action with reference-based bypass saved 1958. Their difference of 219 edits measures the extra value of choosing between steering methods after already allowing bypass. Ordering uses measured per-recording stage time rounded up to 0.1 seconds. Initial direction estimation, startup and the cost of obtaining ground truth are outside the replay.

![replay_steering_budget_all](../figures/replay_steering_budget_all.png)

Paired steering comparison on 65 calibration-speaker-disjoint LibriReplay dialogues (260 physical recordings), overlap condition all. Reference oracles can bypass extraction and maximize word-edit savings at the same measured stage-time budget. The two single-action oracles reveal how much additional value comes from choosing between steering methods. Fixed orders use the original audio SHA. The same partial checkpoint, Whisper recognizer and raw first pass are shared. Budgets exclude obtaining the supplied target directions and use retrospectively measured stage times.

The three-way common boundary rule admitted 147 of 848 source-verified utterance placements. Among 69 initially inexact cases, empirical steering alone recovered 0, geometry alone 0, and both recovered 9. For the 78 initially exact cases, empirical steering damaged 16 and physical geometry damaged 15. The recording-level cpWER analysis does not require source-utterance boundaries.

## Which spatial cues support counting and separation?

A frozen 1,000-update Small model processed two three-second crops from each original NOTSOFAR simulation scene on seven microphones. We fitted linear count probes on three training scenes, then evaluated nine disjoint validation scenes. Paired reconstruction used microphone-zero direct and early images in crops containing at most two active sources.

| Intervention | Refit count accuracy | Fixed count accuracy | SI-SDR change vs intact |
| --- | --- | --- | --- |
| full | 40.48% | 40.48% | +0.00 dB |
| remove IPD | 38.34% | 34.10% | -0.08 dB |
| remove ILD | 23.63% | 19.22% | +0.72 dB |
| remove cross band | 43.16% | 19.01% | -4.85 dB |
| remove narrow band | 35.31% | 37.48% | -10.29 dB |

![spatialnet_frozen_cue_ablation](../figures/spatialnet_frozen_cue_ablation.png)

Paired changes from the intact 1,000-update SpatialNet-Small on seven physical microphone channels in the original NOTSOFAR simulation. The left panel uses 11 reference-assigned source images across 4 validation scenes with one or two active targets. The right panel uses 2,903 labeled frames in nine validation scenes. Count probes were fitted on three separate training scenes. Intervals are 95% paired scene-bootstrap percentiles. Disabling residuals and modifying inter-channel cues at inference tests checkpoint sensitivity.

Removing level differences lowered refitted count accuracy while improving mean SI-SDR against the intact checkpoint. The intact model still averaged a negative gain against raw microphone zero. The two outcomes have different reference sets. Effects are conditional on this training stage, this probe and these simulation scenes. Feature removal at inference changes the input distribution.

## Does a channel subset favor a particular speaker?

The underlying 54 LibriCSS recordings and three full-recording subset runs are identical across rows. The earlier speaker-ID assignment and coverage thresholds remain fixed. Speaker choice is local to each recording. An earlier-turn analysis uses only turns ending before the current onset, but it still requires verified outcomes and ground-truth identities.

| Selection scope | Recovered / 301 | Covered turns lost | Distinct runs | Charged run time (min) |
| --- | --- | --- | --- | --- |
| development fixed | 150 | 7 | 54 | 50.7 |
| test fixed oracle | 150 | 7 | 54 | 50.7 |
| recording oracle | 150 | 1 | 44 | 36.5 |
| recording speaker oracle | 150 | 0 | 58 | 44.3 |
| utterance oracle | 150 | 0 | 72 | 50.3 |
| earlier verified turns | 135 | 14 | 103 | 82.8 |

![libricss_speaker_channel_choice](../figures/libricss_speaker_channel_choice.png)

Channel-subset actions on all 4,479 LibriCSS test utterances using a fixed session speaker mapping. Recovery requires at least 50% coverage after an initial miss below 5%. Damage crosses below 50% from an initially covered turn. Test-fixed, recording, speaker and utterance choices are retrospective upper bounds for recovery with damage as a tiebreaker. Earlier verified turns use privileged prior outcomes of the same speaker. Subset actions process complete recordings.

There were 127 speaker-recordings with an initial miss. Of these, 58 had at least two. In repeated-miss groups the number with a strictly best measured subset was {'channel7': 17}. Speakers in different recordings are separate units. These counts describe within-recording variation, not a persistent microphone preference for an individual.

### A common compute budget for sharing subset runs

At the largest registered budget the best fixed subset with oracle recording choice recovered 150 initially missed turns. Allowing a different subset per recording recovered 150. Allowing a distinct subset or bypass for each speaker in a recording recovered 150, and utterance-level choice recovered 150. Every purchased full-recording action is charged once. Current and future reference outcomes are reserved for these analytical upper bounds.

![libricss_shared_subset_budget](../figures/libricss_shared_subset_budget.png)

Reference-based replay of 54 LibriCSS test recordings and 301 initial utterance misses. Multiple-choice optimization purchases any subset of the three measured full-recording runs. Every purchased run is charged in full once. Recovery is maximized first, damage minimized second and charged time minimized third. The two fine-grained oracles can choose bypass on individual speakers or turns and need reference information. Retrieval and speaker assignment for an online system are outside these oracle costs.

## Continuous word attribution on recovered NOTSOFAR meetings

All 22 aligned and scored meetings present at the recovery-time audit contribute 4,728 annotated utterances. The same original Kaldi word hypotheses entered both reference conventions. Meeting-level confidence intervals reflect sampling across this processing-order prefix.

![notsofar_verified_word_scores](../figures/notsofar_verified_word_scores.png)

Speaker-attributed word error on all 22 intact NOTSOFAR test meetings at the interruption. Identical continuous Kaldi words enter six speaker-assignment conditions. The local timing evaluation uses individual reference word times. The separate organizer evaluation uses the official turn-normalization and scoring code. Both constrained metrics use a 5 s collar. Intervals resample meetings. The supplied reference activity uses oracle labels and the prefix was selected by processing order.

| Assignment | Previously uncovered turns now covered | Previously covered turns now lost |
| --- | --- | --- |
| baseline | 0 | 0 |
| eda_baseline | 5 | 13 |
| hybrid_alpha1 | 3 | 7 |
| hybrid_alpha2 | 3 | 7 |
| reference_activity | 120 | 26 |
| single_stream | 3 | 7 |

Coverage requires all reference words in a turn to match. The native ledgers keep insertions at their observed time. The reference-activity condition supplies reference timings and identities. Corpus-wide results use only the separate 129-meeting completion receipt.

## Interference, noise and late reflections on matched targets

Released simulation components permit separate energy measurements for 13 targets from 3 original scenes. Each energy ratio uses the target direct/early image and the identical scoring window at microphone zero. The vertical outcome compares seven and four microphones for the official sampler.

| Condition | Measured targets | Observed range | Descriptive rank correlation with 7 minus 4 mics |
| --- | --- | --- | --- |
| snr_dB | 13 | -14.51 to 17.84 | -0.52 |
| sir_dB | 13 | -31.21 to 9.67 | 0.08 |
| early_late_dB | 13 | 1.36 to 17.99 | -0.70 |
| overlap_ratio | 13 | 0.00 to 1.00 | -0.12 |

![notsofar_target_acoustic_conditions](../figures/notsofar_target_acoustic_conditions.png)

Each marker represents one target in the matched five released NOTSOFAR simulation crops. The vertical axis compares the same 400-step ArrayDPS sampler with seven and four microphones. Positive values favor seven. Energy ratios use the direct/early target reference and the released noise, summed reverberant signals of other speakers, or the target’s late component at microphone zero, measured on the same scored 8 kHz window as SI-SDR. Overlap is the fraction of annotated active target time with at least two active speakers. A scene can contribute multiple correlated targets. No RT60 labels or causal estimates are inferred from these ratios.

The individual targets share source rooms and overlapping crops. These descriptive associations leave the causal effects of SNR, reverberation, geometry and sampler variability unresolved.

## Separately supervised NSD teacher for the adaptation experiment

Annotated solo-speech intervals from original NOTSOFAR arrays supply controlled speaker labels for a locally reconstructed teacher. The same source intervals and mixing offsets apply on every channel. Each session has native Kaldi features, actual speaker i-vectors and a stored simulation recipe. The teacher training recipe, training volume and initial checkpoint are local choices.

| Split | Meeting mixtures | Simulated hours | Eight-second windows |
| --- | --- | --- | --- |
| train | 72 | 1.875 | 1648 |
| dev | 36 | 0.905 | 797 |

| Epoch | Train BCE | Dev BCE | Model updates |
| --- | --- | --- | --- |
| 1 | 0.12799 | 0.07660 | 824 |
| 2 | 0.05443 | 0.06619 | 824 |
| 3 | 0.03723 | 0.06432 | 824 |

| LibriCSS split | Adaptation sessions | Before DER | After DER |
| --- | --- | --- | --- |
| dev | 6 | 25.06% | 22.56% |

With the original speaker-slot assignment fixed, adaptation recovered 5 of 33 initially missed turns and damaged 8 of 477 initially covered turns. The 101,940 training windows took 3981.6 s and used at most 4.32 GiB of allocated GPU memory. Training-only RTF was 1.099. The first development recording's final epoch briefly shared the GPU with a count probe; detailed scope is in the timing ledger.

Adaptation changed missed speaker time by +9.24 pp, false alarms by -8.72 pp and speaker confusion by -3.03 pp. Each denominator is total reference speaker time.

![mca_KD_dev_all_error_change](../figures/mca_KD_dev_all_error_change.png)

Native NIST-checked diarization error components on 6 LibriCSS dev recording(s). The same speaker discovery, physical audio, threshold and scoring region are used before and after five recording-specific adaptation epochs with a separately trained local teacher. Left, components sum to pooled DER using reference speaker-seconds. Right, signed change per component. A lower total can coexist with more missed speaker time. Recording-specific training and evaluation here form transductive adaptation. One recording provides no between-recording uncertainty estimate.

Individual DER increased in 5 of 6 recordings. The median recording-level difference was +2.46 percentage points. Each five-epoch optimizer ran for 637.9–680.7 seconds.

![libricss_adaptation_by_condition_dev](../figures/libricss_adaptation_by_condition_dev.png)

Original LibriCSS overlap and silence conditions before and after recording-specific adaptation with a locally trained teacher. Each condition pools its reference speaker time. The same native estimated identity inventory, frame grid and NIST reference are used before and after. All five training epochs are included per recording. The six development conditions share one parent session.

| LibriCSS split | Adaptation sessions | Before DER | After DER |
| --- | --- | --- | --- |
| test | 1 | 68.84% | 6.74% |

With the original speaker-slot assignment fixed, adaptation recovered 0 of 1 initially missed turns and damaged 0 of 55 initially covered turns. The 17,450 training windows took 664.0 s and used at most 4.32 GiB of allocated GPU memory. Training-only RTF was 1.101. The first development recording's final epoch briefly shared the GPU with a count probe; detailed scope is in the timing ledger.

Adaptation changed missed speaker time by +5.00 pp, false alarms by -66.72 pp and speaker confusion by -0.38 pp. Each denominator is total reference speaker time.

![mca_KD_test_first_error_change](../figures/mca_KD_test_first_error_change.png)

Native NIST-checked diarization error components on 1 LibriCSS test recording(s). The same speaker discovery, physical audio, threshold and scoring region are used before and after five recording-specific adaptation epochs with a separately trained local teacher. Left, components sum to pooled DER using reference speaker-seconds. Right, signed change per component. A lower total can coexist with more missed speaker time. Recording-specific training and evaluation here form transductive adaptation. One recording provides no between-recording uncertainty estimate.

Independent local optimization supplies soft targets for a qualified test of the published distillation equations. The author-trained teacher and independent RTM model are still unverified. Speaker priors and their discovery limits are inherited from the published single-channel precursor.

### Organizer ASR inference time on paired arrays

The original Whisper Large-v3 recognizer and word alignment took 0.38 hours for 2.14 input hours on 20 devices from 10 meetings. The measured ASR real-time factor was 0.178. Peak GPU allocation was 6.90 GiB. These times exclude target adaptation, checkpoint loading, queue waits and separated-stream recognition.

At this prefix's measured throughput, the remaining 14.53 input hours would take 2.59 ASR hours. The first ten meetings in roster order may differ from later meetings.

## How much of a synthetic adaptation corpus provides full training windows?

Per-device Eq. 14 recipes generated 8.00 audio hours across 2 original arrays (dev/scores). Mixtures long enough for the native eight-second window and representable as unscaled PCM16 accounted for 1.98 hours. This depends on the declared segment grouping, the initial speaker inventory and the native clock. It does not identify the authors’ effective training duration.

![notsofar_pseudolabel_support_dev_scores](../figures/notsofar_pseudolabel_support_dev_scores.png)

Adaptation supervision from 2 physical NOTSOFAR devices in 2 meeting(s). Each point represents one device recording. Left, the share of rendered time in whole mixtures with a complete native eight-second training window and a representable reference channel. Short mixtures remain in the duration denominator. Right, the share of time in the sampled source intervals that was actually exclusive speech from the assigned identity, scored after generation. Both depend on this reconstruction's fragment sampling and overlap schedule.

Full five-epoch adaptation completed on 2 devices with usable windows. On 2,927 organizer reference words, tcpWER changed from 83.74% to 82.47%. DER changed from 57.00% to 52.33%. With the original speaker IDs fixed, 15 of 332 initial misses were recovered and 1 of 156 initially covered utterance/device instances were damaged.

## Native NSD channel averaging on physical NOTSOFAR microphones

On 2 devices in 2 meetings (dev/scores), full-array averaging changed NIST-checked DER from 57.00% to 56.86% and organizer tcpWER from 83.74% to 83.64%. Speaker embeddings and filterbanks were extracted separately from each microphone. All variants retain the same channel-zero spectral-clustering prior and identical Whisper words. Under the original identity map, averaging recovered 0 of 332 initially missed utterance/device instances and damaged 0 of 156 previously covered instances. Device observations from a shared meeting have dependent references.

![notsofar_nsd_fusion_dev_scores](../figures/notsofar_nsd_fusion_dev_scores.png)

Native multichannel NSD probability fusion over 2 arrays in 2 NOTSOFAR meeting(s). Each horizontal segment measures the change from microphone zero in percentage points. Every microphone has its own acoustic features and i-vectors, with the same speaker slots established from microphone zero. All subsets receive the same original Whisper word sequence. DER uses all scored speaker time and tcpWER uses the organizer’s five-second collar. Each point pools the arrays in this cohort.

## Which missed turns did each native processing action recover?

Across 496 distinct reference turns and 496 turn/device instances (dev/scores), 332 instances were missed by the initial diarizer. The development-selected adapted action recovered 15 and damaged 1 previously covered turns. Hindsight choice across all 15 actions recovered 15. Of those, 0 also newly covered every reference word on the correct speaker stream. Unmatched recognized words are retained with their own timestamps. The number of independent meetings is 2.

![notsofar_native_action_matrix_dev_scores](../figures/notsofar_native_action_matrix_dev_scores.png)

Paired activity recovery over 332 initially missed utterance/device instances from 2 NOTSOFAR meeting(s). Each heatmap column is a reference turn on one device, sorted by meeting, device and utterance ID. Vertical rules separate devices. All actions share the initial speaker assignment. The right panel counts losses among previously covered turns to the left of zero and recoveries to the right. A miss covers less than 5% of a reference turn and a recovery covers at least 50%. Unchanged Whisper words are aligned separately in the associated per-turn tables.

## Recognizing the beamformed speaker streams

On 2 original devices, actual adaptive NSD probabilities conditioned the local three-second MC separator. Each estimated speaker stream passed through the cited MVDR and a new organizer Whisper Large-v3 decode. On 2,927 reference words, organizer tcpWER changed from 82.47% for raw microphone words assigned using adaptive NSD to 114.49% for recognized separated audio. Under fixed initial speaker identities, 16 turns newly covered all reference words and 4 previously fully covered turns lost at least one. 3 initial diarization misses gained all reference words. The MC weights have six supervised updates on independent public simulation crops.

## Matched speaker-stream recognition after joint training

| Condition | Word errors | Reference words | Organizer tcpWER |
| --- | --- | --- | --- |
| Raw attributed mic. | 2414 | 2927 | 82.47% |
| Six updates | 3351 | 2927 | 114.49% |
| Joint training | 3405 | 2927 | 116.33% |

With unmodified estimated speaker windows on 2 device(s) in 2 meeting(s), the early MC alone newly covered all words in 4 turns, the jointly trained MC alone in 7, and both in 12. A retrospective per-turn union covered 23. Applying joint MC to all turns damaged 3 previously fully covered turns. Each stream received new recognition. Four versus eight attention heads and the different training and initialization conditions prevent attribution to optimizer updates alone.

![notsofar_paired_word_recovery_dev_scores](../figures/notsofar_paired_word_recovery_dev_scores.png)

Matched organizer recognition on dev/scores. Left, tcpWER pools edit operations over all reference words per physical device. Right, count underlying turn/device instances where a separator newly covered all reference words on the fixed identity compared with the attributed raw microphone. Extra hypothesis words are scored separately. Shared and exclusive successes partition the retrospective union. The six-update and 20-epoch MC variants also differ in head count and training input. Devices from the same meeting share reference speech.

## Where did newly recognized extra words occur?

![notsofar_separated_word_risk_dev_scores](../figures/notsofar_separated_word_risk_dev_scores.png)

Unmatched recognized words on 2 NOTSOFAR device recording(s) from 2 meeting(s). Reference speaking intervals and the initial speaker assignment are held fixed. The left panel uses word midpoints outside all annotated turns, the middle panel uses midpoints with only other reference speakers active, and the right panel counts unmatched words temporally overlapping an identical token on another stream. Categories can overlap. The published source table also reports a 250 ms tolerance and unmapped words. These diagnostics do not establish acoustic hallucination or verbatim duplication.

Raw input produced 832 unmatched words under the fixed speaker assignment. Of these, 19 had midpoints outside all reference speech and 0 overlapped the same word on another speaker stream. These indicators have different denominators from official tcpWER errors and can overlap.

Separated input produced 1,681 unmatched words under the fixed speaker assignment. Of these, 36 had midpoints outside all reference speech and 954 overlapped the same word on another speaker stream. These indicators have different denominators from official tcpWER errors and can overlap.

## A previously correct turn after re-recognition

![notsofar_separated_word_case_dev_scores](../figures/notsofar_separated_word_case_dev_scores.png)

First previously fully covered reference turn losing a word after new recognition, ordered by recording and start time among retained matched target waveforms. MTG_30860, mc_plaza_0, reference Peter, utterance MTG_30860:69. The raw microphone covered 21 of 21 reference tokens and the re-decoded beamformed stream covered 20. Dashed rules mark the reference interval. Equal waveform and spectrogram scales show the original levels. Timeline word intervals retain original timestamps and text in the accompanying CSV. This is a selected illustration of damage under the fixed speaker mapping.

## Can waveform agreement identify extra words?

![notsofar_word_acoustic_calibration_dev_scores](../figures/notsofar_word_acoustic_calibration_dev_scores.png)

Word-level insertion reliability in dev/scores for 1,964 normalized recognized tokens from 1 eligible NOTSOFAR meeting(s) with multiple estimated streams. Points show populated fixed-width probability bins. The logistic model uses synchronized waveform correlations and relative level fitted on development recordings. The outcome is an alignment insertion under fixed speaker identities. The source table supplies bin counts; this figure cannot identify semantic hallucinations.

On 1,964 scored tokens from 1 eligible meeting(s), 1,149 were fixed-identity insertions. Brier loss was 0.2012 for the acoustic model and 0.2428 for a constant development prevalence. At the frozen probability of 0.5, the model flagged 975 insertions and 439 other words. The comparison class includes correctly matched words and substitutions. Single-stream recordings have no interstream correlation. Development results reuse the fitting data.

In a post-hoc sensitivity check, silent competing outputs were omitted from the maximum when another competing output remained audible. All 1,964 original probabilities matched. This scored 1,964 of 1,964 words with a Brier loss of 0.2012, versus 0.2428 for the frozen constant.

## Independent personal microphones on the same recognized words

![notsofar_personal_microphone_dev_scores](../figures/notsofar_personal_microphone_dev_scores.png)

Post-scoring physical microphone comparison on dev/scores. Lines connect medians from each original device, grouped by fixed-identity word alignment. Other decoded words include substitutions. Each word uses the same timestamp in the separated stream and raw microphone. The displaced reference is a timing control. Wearer microphones can contain other voices. The assigned wearer uses the reference identity mapping. The unit is a word/device instance.

Personal microphones were matched to utterances using the publisher’s wearer assignment. On 3,226 of 3,230 word/device instances from 2 meeting(s), the raw and beamformed signals had measurable correlations with all candidate wearers. Each word’s acoustic support was measured at the recognized time and again two seconds later. The source table separates fixed-identity extra words from other decoded words, including substitutions. These microphones were reserved for offline analysis. Room bleed, clock offset and repeated speech qualify the association.

## How much of a synthetic adaptation corpus provides full training windows?

Per-device Eq. 14 recipes generated 8.01 audio hours across 2 original arrays (test/scores_first_pair). Mixtures long enough for the native eight-second window and representable as unscaled PCM16 accounted for 7.73 hours. This depends on the declared segment grouping, the initial speaker inventory and the native clock. It does not identify the authors’ effective training duration.

![notsofar_pseudolabel_support_test_scores_first_pair](../figures/notsofar_pseudolabel_support_test_scores_first_pair.png)

Adaptation supervision from 2 physical NOTSOFAR devices in 1 meeting(s). Each point represents one device recording. Left, the share of rendered time in whole mixtures with a complete native eight-second training window and a representable reference channel. Short mixtures remain in the duration denominator. Right, the share of time in the sampled source intervals that was actually exclusive speech from the assigned identity, scored after generation. Both depend on this reconstruction's fragment sampling and overlap schedule.

Full five-epoch adaptation completed on 2 devices with usable windows. On 2,862 organizer reference words, tcpWER changed from 55.07% to 47.87%. DER changed from 43.17% to 34.74%. With the original speaker IDs fixed, 71 of 238 initial misses were recovered and 31 of 262 initially covered utterance/device instances were damaged.

## Native NSD channel averaging on physical NOTSOFAR microphones

On 2 devices in 1 meetings (test/scores_first_pair), full-array averaging changed NIST-checked DER from 43.17% to 43.30% and organizer tcpWER from 55.07% to 54.79%. Speaker embeddings and filterbanks were extracted separately from each microphone. All variants retain the same channel-zero spectral-clustering prior and identical Whisper words. Under the original identity map, averaging recovered 0 of 238 initially missed utterance/device instances and damaged 0 of 262 previously covered instances. Device observations from a shared meeting have dependent references.

![notsofar_nsd_fusion_test_scores_first_pair](../figures/notsofar_nsd_fusion_test_scores_first_pair.png)

Native multichannel NSD probability fusion over 2 arrays in 1 NOTSOFAR meeting(s). Each horizontal segment measures the change from microphone zero in percentage points. Every microphone has its own acoustic features and i-vectors, with the same speaker slots established from microphone zero. All subsets receive the same original Whisper word sequence. DER uses all scored speaker time and tcpWER uses the organizer’s five-second collar. Each point pools the arrays in this cohort.

## Which missed turns did each native processing action recover?

Across 268 distinct reference turns and 536 turn/device instances (test/scores_first_pair), 238 instances were missed by the initial diarizer. The development-selected adapted action recovered 71 and damaged 31 previously covered turns. Hindsight choice across all 15 actions recovered 74. Of those, 5 also newly covered every reference word on the correct speaker stream. Unmatched recognized words are retained with their own timestamps. The number of independent meetings is 1.

![notsofar_native_action_matrix_test_scores_first_pair](../figures/notsofar_native_action_matrix_test_scores_first_pair.png)

Paired activity recovery over 238 initially missed utterance/device instances from 1 NOTSOFAR meeting(s). Each heatmap column is a reference turn on one device, sorted by meeting, device and utterance ID. Vertical rules separate devices. All actions share the initial speaker assignment. The right panel counts losses among previously covered turns to the left of zero and recoveries to the right. A miss covers less than 5% of a reference turn and a recovery covers at least 50%. Unchanged Whisper words are aligned separately in the associated per-turn tables.

## Recognizing the beamformed speaker streams

On 2 original devices, actual adaptive NSD probabilities conditioned the local three-second MC separator. Each estimated speaker stream passed through the cited MVDR and a new organizer Whisper Large-v3 decode. On 2,862 reference words, organizer tcpWER changed from 47.87% for raw microphone words assigned using adaptive NSD to 144.27% for recognized separated audio. Under fixed initial speaker identities, 50 turns newly covered all reference words and 28 previously fully covered turns lost at least one. 19 initial diarization misses gained all reference words. The MC weights have six supervised updates on independent public simulation crops.

## Matched speaker-stream recognition after joint training

| Condition | Word errors | Reference words | Organizer tcpWER |
| --- | --- | --- | --- |
| Raw attributed mic. | 1370 | 2862 | 47.87% |
| Six updates | 4129 | 2862 | 144.27% |
| Joint training | 4317 | 2862 | 150.84% |

With unmodified estimated speaker windows on 2 device(s) in 1 meeting(s), the early MC alone newly covered all words in 10 turns, the jointly trained MC alone in 32, and both in 40. A retrospective per-turn union covered 82. Applying joint MC to all turns damaged 22 previously fully covered turns. Each stream received new recognition. Four versus eight attention heads and the different training and initialization conditions prevent attribution to optimizer updates alone.

![notsofar_paired_word_recovery_test_scores_first_pair](../figures/notsofar_paired_word_recovery_test_scores_first_pair.png)

Matched organizer recognition on test/scores_first_pair. Left, tcpWER pools edit operations over all reference words per physical device. Right, count underlying turn/device instances where a separator newly covered all reference words on the fixed identity compared with the attributed raw microphone. Extra hypothesis words are scored separately. Shared and exclusive successes partition the retrospective union. The six-update and 20-epoch MC variants also differ in head count and training input. Devices from the same meeting share reference speech.

## Where did newly recognized extra words occur?

![notsofar_separated_word_risk_test_scores_first_pair](../figures/notsofar_separated_word_risk_test_scores_first_pair.png)

Unmatched recognized words on 2 NOTSOFAR device recording(s) from 1 meeting(s). Reference speaking intervals and the initial speaker assignment are held fixed. The left panel uses word midpoints outside all annotated turns, the middle panel uses midpoints with only other reference speakers active, and the right panel counts unmatched words temporally overlapping an identical token on another stream. Categories can overlap. The published source table also reports a 250 ms tolerance and unmapped words. These diagnostics do not establish acoustic hallucination or verbatim duplication.

Raw input produced 217 unmatched words under the fixed speaker assignment. Of these, 20 had midpoints outside all reference speech and 0 overlapped the same word on another speaker stream. These indicators have different denominators from official tcpWER errors and can overlap.

Separated input produced 2,808 unmatched words under the fixed speaker assignment. Of these, 79 had midpoints outside all reference speech and 2104 overlapped the same word on another speaker stream. These indicators have different denominators from official tcpWER errors and can overlap.

## A previously correct turn after re-recognition

![notsofar_separated_word_case_test_scores_first_pair](../figures/notsofar_separated_word_case_test_scores_first_pair.png)

First previously fully covered reference turn losing a word after new recognition, ordered by recording and start time among retained matched target waveforms. MTG_32000, mc_plaza_0, reference Ron, utterance MTG_32000:4. The raw microphone covered 3 of 3 reference tokens and the re-decoded beamformed stream covered 0. Dashed rules mark the reference interval. Equal waveform and spectrogram scales show the original levels. Timeline word intervals retain original timestamps and text in the accompanying CSV. This is a selected illustration of damage under the fixed speaker mapping.

## Can waveform agreement identify extra words?

![notsofar_word_acoustic_calibration_test_scores_first_pair](../figures/notsofar_word_acoustic_calibration_test_scores_first_pair.png)

Word-level insertion reliability in test/scores_first_pair for 1,036 normalized recognized tokens from 1 eligible NOTSOFAR meeting(s) with multiple estimated streams. Points show populated fixed-width probability bins. The logistic model uses synchronized waveform correlations and relative level fitted on development recordings. The outcome is an alignment insertion under fixed speaker identities. The source table supplies bin counts; this figure cannot identify semantic hallucinations.

On 1,036 scored tokens from 1 eligible meeting(s), 617 were fixed-identity insertions. Brier loss was 0.3699 for the acoustic model and 0.2410 for a constant development prevalence. At the frozen probability of 0.5, the model flagged 261 insertions and 265 other words. The comparison class includes correctly matched words and substitutions. Single-stream recordings have no interstream correlation. Development results reuse the fitting data.

In a post-hoc sensitivity check, silent competing outputs were omitted from the maximum when another competing output remained audible. All 1,036 original probabilities matched. This scored 4,787 of 4,836 words with a Brier loss of 0.3127, versus 0.2441 for the frozen constant.

## Independent personal microphones on the same recognized words

![notsofar_personal_microphone_test_scores_first_pair](../figures/notsofar_personal_microphone_test_scores_first_pair.png)

Post-scoring physical microphone comparison on test/scores_first_pair. Lines connect medians from each original device, grouped by fixed-identity word alignment. Other decoded words include substitutions. Each word uses the same timestamp in the separated stream and raw microphone. The displaced reference is a timing control. Wearer microphones can contain other voices. The assigned wearer uses the reference identity mapping. The unit is a word/device instance.

Personal microphones were matched to utterances using the publisher’s wearer assignment. On 4,781 of 4,836 word/device instances from 1 meeting(s), the raw and beamformed signals had measurable correlations with all candidate wearers. Each word’s acoustic support was measured at the recognized time and again two seconds later. The source table separates fixed-identity extra words from other decoded words, including substitutions. These microphones were reserved for offline analysis. Room bleed, clock offset and repeated speech qualify the association.

### Inventory of the original NOTSOFAR simulation shards

| Split | Native archives | Distinct scenes | Audio hours at 16 kHz |
| --- | --- | --- | --- |
| train | 800 | 46,463 | 680.66 |
| val | 199 | 10,395 | 155.13 |

All 999 TAR archives supplied their original utterances.map member. The two splits share 0 scene IDs. Durations come from the archived sample counts. These figures describe the public train and validation release. The exact correspondence to the 1,000 plus approximately 700 simulation hours reported by Niu et al. is unresolved. The trained subset is reported separately.

### Near-field training sources and published room simulation

Across the original 72 training meetings, 1,957 annotated turns from 12 wearers had no simultaneous annotated speaker. They cover 1.298 hours of distinct source segments. The author team’s native dynamics generated 58,443 room schedules spanning 700.007 hours by reusing those segments. Exact historical NF-Sim rosters and per-room seeds are unavailable.

Verified waveform receipts currently cover 336 registered room(s), 14,545.94 seconds. Every measured room has seven microphone channels and a synchronized early image for each speaker. The documented circular-array simulator provides synthetic directions. These directions do not label the source recordings.

All 310 corresponding original training microphones passed full-file LFS verification before their 1,957 source clips were extracted and checked sample by sample.

### Frozen PhaseCoder heads on 60 native RSL test recordings

| Gain | Active frames | Azimuth abstentions | Acc@10° | Conditional MAE |
| --- | --- | --- | --- | --- |
| common_peak | 9123 | 258 | 76.32% | 13.55° |
| raw | 9123 | 987 | 73.34% | 10.49° |

Raw PCM and a common gain across physical channels were scored on matched active windows. Acc@10 includes no-source predictions as errors; angular MAE covers non-abstaining windows. The two denominators answer different questions. This archive-order cohort and the local signed decoding convention are reported separately from the paper benchmark.

## Mono MCoRec development recordings with timed references

![mcorec_development_turn_misses](../figures/mcorec_development_turn_misses.png)

Utterance misses on all 25 MCoRec development meetings under a 5% mapped-activity recall threshold. The no-overlap stratum has 13 turns in 7 meetings, and the any-overlap stratum has 8,522 turns in 25 meetings. Intervals resample the eligible meetings within each stratum. Four models take only native mono audio. These development meetings contributed to checkpoint selection. The public test split lacks timed reference speech.

| Model | Meetings | DER | Mean session JER | First-stop MAE |
| --- | --- | --- | --- | --- |
| baseline | 25 | 70.44% | 50.17% | 0.80 |
| hybrid_alpha1 | 25 | 61.38% | 64.78% | 2.00 |
| hybrid_alpha2 | 25 | 63.04% | 63.49% | 2.04 |
| eda_baseline | 25 | 56.44% | 56.89% | 1.64 |

![mcorec_development_count_vs_der](../figures/mcorec_development_count_vs_der.png)

Each frozen model is compared with the baseline TA within the same 25 MCoRec development meetings. Diamonds are pooled DER differences or mean absolute first-stop count-error differences. Lines are 95% intervals from 4,000 paired meeting bootstrap samples. The two panels use different units. Positive differences indicate greater error. These meetings contributed to checkpoint selection.

All 100 model-session combinations were checked independently with NIST md-eval. The native mono microphone was the only model input. For each mapped reference turn we separately recorded misses, reference overlap and confusion. These 25 development sessions contributed to checkpoint selection. Timed references were absent for the 67 official test sessions. Within the development scoring regions only 13 utterances across seven meetings had no overlap, compared with 8,522 overlapping utterances across 25 meetings. The no-overlap rate therefore has limited precision.

## Author-produced streams on the same English conversation

![patse_author_activity](../figures/patse_author_activity.png)

A common Silero VAD was applied to the three released speaker streams for each method on the same TEIDAN English conversation excerpt. The bars show the share of the common output duration with zero to three active streams. Publisher display names and file slots are preserved individually. These data describe between-output disagreement on one selected excerpt. Independent activity and word references are unavailable.

The publisher released the four-channel mixture and 15 mono outputs for one TEIDAN excerpt. The same VAD was applied for 97.344 seconds. The three PATSE outputs exactly reproduced the previous VAD boundaries. We preserved both the HTML speaker display name and the WAV filename slot because the page interchanges A and C. The excerpt has no independent reference transcript or speaker activity. Simultaneous detections can reflect true overlapping speech, leakage or segmentation error.

## Effect of substituting near-field training rooms

![mca_near_field_training_sources](../figures/mca_near_field_training_sources.png)

Both 12.8-second training branches used the same model initialization and 240 updates. The second replaced six original training crops with six independent native rooms rendered from verified near-field training microphones. Points show paired SI-SDR changes against identical direct-plus-early source targets in held-out original simulations. The interval resamples whole scenes. Room diversity and source-domain composition both change.

Both source rosters produced 240 joint optimizer updates with identical initialization, original validation features and oracle enrollment. Six of the twelve original training windows were replaced with equal-length seven-channel near-field rooms. Positive near-field activity came from organizer-timed words. Unlabeled gaps inside an annotated turn were excluded from loss. Across 36 held-out targets from 6 scenes the SI-SDR contrast was +0.0005 dB (95% scene bootstrap -0.0006 to +0.0017). The limited source pool and room substitution change speaker and acoustic diversity together.

## Joint separation training at both published window lengths

![mca_joint_window_training_quality](../figures/mca_joint_window_training_quality.png)

All models receive the same 12.8-second held-out simulator windows, oracle source enrollment, native-window NSD probabilities and seven-channel MVDR. The two reconstructed training branches have the same architecture, training scene roster and update count. The longer branch also supervises more time per update and uses overlapping NSD windows. Dots identify scene means. Intervals resample scenes, keeping their target slots together.

Both branches completed 20 epochs and 240 updates on the same training roster. The longer branch used every 12.8-second window and propagated the mask loss through overlapping native NSD outputs. The minimum measured mask-to-activity gradient norm was 3.07e-08. At identical 12.8-second inference on 36 held-out target images, 12.8-second minus three-second training gave -0.000 dB SI-SDR (scene-bootstrap interval -0.001 to +0.000). Longer contexts expose more speech per update. These local training branches share oracle enrollment.

## Training the diarizer and multichannel separator together

The reconstructed NSD and three-slot MC Conformer completed 240 joint optimizer updates in 20 epochs on 12 windows from the official simulation. The separation loss backpropagated through the predicted activity. The smallest recorded gradient norm for this path was 4.41e-08. Across 12 eligible held-out windows, mask MAE changed from 0.4726 to 0.2910 and activity BCE from 0.7042 to 0.1810. Enrollment uses source-isolated original speech and a reference-based prior. This small-corpus experiment and the six-update separator used in the separate meeting ASR study have different weights.

![mca_joint_training_heldout_sources](../figures/mca_joint_training_heldout_sources.png)

Matched native seven-channel simulation with 33 active target images. The first contrast compares identical network architectures and enrollment before and after joint NSD and MC training. The second replaces the trained NSD probabilities by the supplied source activity using the same trained Conformer and MVDR. Both conditions receive ideal enrollment. Points show scene means and pooled source means; horizontal segments are 95% scene-bootstrap intervals. Each window's raw and enhanced signals share the sample clock of the original microphone-zero early speech image.

## EEND-EDA on the paired original AMI microphones

| Input | Meetings | TA DER | EDA DER | TA count MAE | EDA count MAE |
| --- | --- | --- | --- | --- | --- |
| Array1-01 | 16 | 209.40% | 288.22% | 0.31 | 0.81 |
| Mix-Headset | 16 | 167.99% | 161.77% | 1.31 | 0.56 |

The two local 150-epoch models were compared on identical publisher audio and RTTM turns. Each acoustic input used a full-session forward pass, an estimated first-stop count, overlap-inclusive scoring and an independent NIST check. The same EDA frame-permutation seed was used for both microphones. The initial cohort was selected by local audio availability. The full roster covers four AMI meeting series.

### When did AMI false alarms occur?

![ami_false_alarm_by_concurrency](../figures/ami_false_alarm_by_concurrency.png)

Reference concurrency at false-alarm time across 16 original AMI meetings and four meeting series. False-alarm speaker seconds equal the positive difference in the numbers of active hypotheses and references. Each physical microphone condition and frozen model is scored separately, with zero collar and overlap included. Bar widths pool speaker seconds. Tables retain exact first-stop subsets and series-level bootstrap intervals.

Each of the 128 native meeting, microphone and model combinations was split at every reference and prediction boundary in the original scoring region. Summing the attributed speaker time separately for misses, false alarms and confusion reproduces the native scores. A surplus prediction during solo speech adds a false-alarm speaker second even when it overlaps a correctly identified speaker.

## Equal-update Small and Large on the same 54 utterances

The released Large and Small modules each received eight native full-pool optimizer updates. The same original BLSTM/Kaldi decoded their outputs at the frozen development setting. On 1,128 words from nine parent sessions, raw WER was 24.91%, Small WER was 35.20% and Large WER was 39.98%. The paired parent bootstrap interval for Large minus Small spans +3.02 to +6.97 percentage points. Small alone transcribed 1 entire utterances correctly and Large alone transcribed 0. Training is at its initial stage and the reference transcript chooses the better output stream.

## Device-dependent missed turns on the original NOTSOFAR evaluation set

The organizer assigned two physical arrays to each of the 80 CHiME-8 evaluation meetings. All 1,120 channel files and all 80 transcripts were matched to the local release. Four frozen local diarizers used the original frontend and estimated their own speaker counts. NIST independently scored all 640 model/device conditions.

| Model | Turns | Misses on Plaza | Rockfall covers Plaza miss | Plaza covers Rockfall miss | Missed by both |
| --- | --- | --- | --- | --- | --- |
| baseline | 19331 | 16920 | 332 | 219 | 16170 |
| eda_baseline | 19331 | 14575 | 206 | 658 | 14053 |
| hybrid_alpha1 | 19331 | 6971 | 432 | 1130 | 5944 |
| hybrid_alpha2 | 19331 | 8004 | 567 | 2165 | 6808 |

![notsofar_original_paired_devices](../figures/notsofar_original_paired_devices.png)

Four locally trained diarizers on both organizer-selected microphone arrays in all 80 CHiME-8 NOTSOFAR evaluation meetings. Left, Rockfall minus Plaza change in diarization error with paired 95% meeting-bootstrap intervals. Right, turns with less than 5% mapped activity recall on one device and at least 50% recall on the other. Each array supplies a seven-channel mean to the frozen mono frontend. The same physical speech and reference labels occur on both devices. The two Rockfall device identifiers vary by meeting. Coverage is evaluated after a separate session-level assignment per device.

The same speakers, words and meeting times are observed on both devices. Placement and hardware vary together. The analysis measures mapped speaker activity on each device. It cannot establish lexical recovery or isolate the effect of microphone hardware.

## Cross-device recovery with a fixed speaker identity

Rockfall output streams are linked to Plaza streams using positive temporal overlap between their predictions across the complete recording. Previously undiscovered Plaza identities cannot enter this linked output. Ground truth determines how each Plaza identity is scored and which turns meet the recovery thresholds.

| Profile | Scoring assignment | Initial misses | Recovered | Previously covered | Lost |
| --- | --- | --- | --- | --- | --- |
| baseline | independent | 16920 | 332 | 706 | 358 |
| baseline | predicted | 16920 | 116 | 706 | 268 |
| eda_baseline | independent | 14575 | 206 | 3055 | 1291 |
| eda_baseline | predicted | 14575 | 3 | 3055 | 1105 |
| hybrid_alpha1 | independent | 6971 | 432 | 7061 | 2080 |
| hybrid_alpha1 | predicted | 6971 | 88 | 7061 | 1681 |
| hybrid_alpha2 | independent | 8004 | 567 | 7655 | 3384 |
| hybrid_alpha2 | predicted | 8004 | 160 | 7655 | 2950 |

![notsofar_cross_device_identity](../figures/notsofar_cross_device_identity.png)

Same 80 NOTSOFAR meetings and four locally trained diarizers. A Plaza turn is missed below 5% mapped activity recall and covered at 50% or higher. Left, the fraction of Plaza misses covered by Rockfall. Right, the fraction of covered Plaza turns falling below 50% after replacement. Squares match each device independently to the reference. Circles link Rockfall predictions to existing Plaza output IDs using only their temporal overlap; the Plaza reference mapping is fixed for scoring. Error bars on recovery resample paired meetings. The analysis uses complete recording timelines.

The source table also splits turns by overlap, first appearance and total speaker activity below ten seconds. Yamaguchi (arXiv:2611.19160v1, November 2026) studied lost speakers and selective short-window reruns of an eight-slot model. Here the intervention changes the physical recording device for the same words and meeting, and measures the consequences of linking output identities. This exploratory comparison uses no held-out confirmation cohort.

## Original organizer speech recognition on unseparated device audio

The organizer's Whisper Large-v3 configuration and native word timing were applied to 2 unseparated microphone inputs from 2 meetings (dev/scores). The original large-v3 weight has a published SHA256. The released organizer dependency list specifies a Git URL without a commit. This run uses the September 2024 release, English transcription, beam size five and a two-second hallucination-silence threshold.

| Speaker assignment | Word errors | Reference words | Organizer tcpWER |
| --- | --- | --- | --- |
| reference_activity | 1468 | 2927 | 50.15% |
| single_stream | 2856 | 2927 | 97.57% |

| Same input and reference | Devices | Words | Kaldi errors | Whisper errors |
| --- | --- | --- | --- | --- |
| reference_activity | 2 | 2927 | 2196 | 1468 |
| single_stream | 2 | 2927 | 2997 | 2856 |

The common-backend comparison varies the recognizer and its decoding/segmentation together. Reference-activity assignment requires ground truth. Local EEND scores depend on the locally trained diarizers. The organizer separation pipeline and the paper-trained MCA separator have distinct inputs.

## Original organizer speech recognition on unseparated device audio

The organizer's Whisper Large-v3 configuration and native word timing were applied to 2 unseparated microphone inputs from 1 meetings (test/scores_first_pair). The original large-v3 weight has a published SHA256. The released organizer dependency list specifies a Git URL without a commit. This run uses the September 2024 release, English transcription, beam size five and a two-second hallucination-silence threshold.

| Speaker assignment | Word errors | Reference words | Organizer tcpWER |
| --- | --- | --- | --- |
| baseline | 3392 | 2862 | 118.52% |
| eda_baseline | 3356 | 2862 | 117.26% |
| hybrid_alpha1 | 3376 | 2862 | 117.96% |
| hybrid_alpha2 | 3358 | 2862 | 117.33% |
| reference_activity | 1358 | 2862 | 47.45% |
| single_stream | 3439 | 2862 | 120.16% |

| Same input and reference | Devices | Words | Kaldi errors | Whisper errors |
| --- | --- | --- | --- | --- |
| reference_activity | 1 | 1431 | 970 | 685 |
| single_stream | 1 | 1431 | 1799 | 1697 |

The common-backend comparison varies the recognizer and its decoding/segmentation together. Reference-activity assignment requires ground truth. Local EEND scores depend on the locally trained diarizers. The organizer separation pipeline and the paper-trained MCA separator have distinct inputs.

## Spectral initialization and NSD on the organizer microphone

The cited spectral clustering initializer generated speaker identities on 2 recordings from 2 NOTSOFAR meetings (dev/scores). The available pretrained NSD branch was run on native 10 ms features and the same physical channel. Each condition assigned the same native Whisper words to predicted speaker streams. Separate NIST scoring includes overlap with zero collar.

| Activity model | DER | Mean JER | Count MAE | Organizer tcpWER | Timed tcpWER | Stage RTF |
| --- | --- | --- | --- | --- | --- | --- |
| SC_initialized_NSD | 57.00% | 85.97% | 4.50 | 83.74% | 83.74% | 0.232 |
| spectral_clustering | 54.89% | 85.52% | 4.50 | 83.60% | 83.57% | 0.213 |

Both hypotheses use fully estimated enrollment. The standalone DCF branch has unverified independent RTM training history. Seven-channel posterior fusion, adapted separation and the original trained multichannel network are distinct experiments. For paired arrays, meeting-level resampling keeps both views of the same conversation together.

## Spectral initialization and NSD on the organizer microphone

The cited spectral clustering initializer generated speaker identities on 2 recordings from 1 NOTSOFAR meetings (test/scores_first_pair). The available pretrained NSD branch was run on native 10 ms features and the same physical channel. Each condition assigned the same native Whisper words to predicted speaker streams. Separate NIST scoring includes overlap with zero collar.

| Activity model | DER | Mean JER | Count MAE | Organizer tcpWER | Timed tcpWER | Stage RTF |
| --- | --- | --- | --- | --- | --- | --- |
| SC_initialized_NSD | 43.17% | 42.09% | 0.00 | 55.07% | 55.03% | 0.201 |
| spectral_clustering | 42.73% | 42.38% | 0.00 | 59.15% | 59.12% | 0.183 |

Both hypotheses use fully estimated enrollment. The standalone DCF branch has unverified independent RTM training history. Seven-channel posterior fusion, adapted separation and the original trained multichannel network are distinct experiments. For paired arrays, meeting-level resampling keeps both views of the same conversation together.

## Seven-channel refinement on the same estimated speakers

The dev/scores cohort contains 2 assigned arrays from 2 meetings. Applying native WPE and cACGMM to the qualified NSD activity gave DER 62.35% and organizer tcpWER 82.41% (2,412 errors over 2,927 words). The unchanged native reference-channel transcript is assigned to the resulting speaker activity. Recorded stage RTF was 0.283, including source interleaving verification. The paired arrays share speech and references.

## Seven-channel refinement on the same estimated speakers

The test/scores_first_pair cohort contains 2 assigned arrays from 1 meetings. Applying native WPE and cACGMM to the qualified NSD activity gave DER 70.91% and organizer tcpWER 54.89% (1,571 errors over 2,862 words). The unchanged native reference-channel transcript is assigned to the resulting speaker activity. Recorded stage RTF was 0.276, including source interleaving verification. The paired arrays share speech and references.

## Speaker-count questions on actual MMAU speech clips

The publisher annotates 29 MELD questions in the Counting subcategory of MMAU test-mini. Qwen2-Audio received the question and its choices. The four frozen EEND models predict a first-stop count from the identical mono samples. The primary analysis uses clips that fit the complete 30-second frontend. The source ledger also records longer clips and nonnumeric DIRECT answers.

| Full-clip input | Clips | Distinct audio | Exact | Undercount | Overcount | Numeric MAE |
| --- | --- | --- | --- | --- | --- | --- |
| DIRECT | 25 | 25 | 12 | 13 | 0 | 0.68 |
| baseline | 25 | 25 | 1 | 0 | 24 | 2.24 |
| eda_baseline | 25 | 25 | 2 | 1 | 22 | 1.60 |
| hybrid_alpha1 | 25 | 25 | 1 | 19 | 5 | 1.48 |
| hybrid_alpha2 | 25 | 25 | 3 | 20 | 2 | 1.40 |

![mmau_matched_speaker_counts](../figures/mmau_matched_speaker_counts.png)

All fully retained MMAU test-mini speech Counting clips. Left, strict numeric answer from Qwen2-Audio DIRECT given the choices. Right, unconstrained first-stop counts from four locally trained EEND models on the identical audio prefix. Connecting lines identify models across discrete annotated counts. Rare count strata have few examples; the source table gives each denominator. Longer clips are reported separately with full-clip labels.

The counting labels come from the official multiple-choice benchmark. Source and episode relationships beyond identical audio hashes are unknown. Speaker identities, reference activity and timed overlap are unavailable for these questions. The RAISE semantic router was outside this comparison.

## Native processing time across host conditions — libricss

| Host regime | Groups | Input hours | Stage hours | Pooled RTF | Median latency (s) | 95th percentile (s) |
| --- | --- | --- | --- | --- | --- | --- |
| before_restart | 38 | 5.98 | 0.92 | 0.154 | 86.2 | 140.2 |
| quota_transition | 1 | 0.20 | 0.04 | 0.226 | 161.7 | 161.7 |
| guarded | 16 | 3.19 | 0.45 | 0.141 | 102.3 | 116.4 |

![libricss_spatialnet_runtime_regimes](../figures/libricss_spatialnet_runtime_regimes.png)

Fixed 1,000-update SpatialNet, two-stream CPU ASR and completed native clocked groups. RTF divides processing-group wall time by source duration. Points from before and after the kernel panic experienced different host concurrency and different recording content. The transition group spans the CPU quota change. These are measured operational distributions. They cannot identify the causal effect of the resource limit. Acquisition and downstream research scoring are excluded.

## Native processing time across host conditions — notsofar

| Host regime | Groups | Input hours | Stage hours | Pooled RTF | Median latency (s) | 95th percentile (s) |
| --- | --- | --- | --- | --- | --- | --- |
| before_restart | 22 | 2.27 | 0.17 | 0.073 | 25.5 | 35.5 |
| guarded | 107 | 11.06 | 0.94 | 0.085 | 31.2 | 42.4 |

![notsofar_kaldi_runtime_regimes](../figures/notsofar_kaldi_runtime_regimes.png)

Continuous mono recognizer, Kaldi alignment and completed native meeting groups. RTF divides processing-group wall time by source duration. Points from before and after the kernel panic experienced different host concurrency and different recording content. The transition group spans the CPU quota change. These are measured operational distributions. They cannot identify the causal effect of the resource limit. Acquisition and downstream research scoring are excluded.

## Execution interruption and recovery evidence

The Linux EFI crash dump recorded a system-wide out-of-memory kernel panic on 22 November 2026. The host rebooted at 05:15 KST. At 05:10 the host had 5.72 GiB available and 99.98% of swap was used. Persistent checkpoints and hypotheses survived. The RAM-backed copy of 132,553 source FLACs disappeared.

| On disk after restart | Count |
| --- | --- |
| PATSE physical-steering recordings | 225 |
| SpatialNet test utterances | 2886 |
| NOTSOFAR meeting receipt paths | 23 |
| NOTSOFAR receipts with verified CTM and protocol | 22 |

The replacement executor admits one workload at a time, caps the entire group at 24 GiB of memory and 512 MiB of swap, and checks host reserves during execution. Completed stages have native receipts. Logs from interrupted stages are historical. The complete Linux evidence and execution controls are in docs/host_recovery.md.

On resumed PATSE room 71 the session, all 32 windows, noise and RIR hashes, SNR and gain match the pre-restart trace. Mean training loss per window differed by +0.007907. The earlier unsaved weights for that room are unavailable. The restored 70-room parent and resulting 71-room checkpoint are separately identified.

### Observation 20 — Speaker identity matching changes the estimated gain from action choice

**Research Question:** Can a second action recover additional utterances given only existing identities?

**Experimental Setup:** Five actions on 54 original LibriCSS recordings. Recovery requires at least 50% activity coverage after less than 5% initial coverage.

**Quantitative Evidence:** Of 301 initially missed utterances, independent reference matching gives 159 covered by the union and 150 by the best fixed action. Mapping new outputs to existing predicted identities gives 150 for both.

**Supporting Figure / Table:** libricss_joint_activity_heatmap and libricss_estimated_alignment.csv.

**Interpretation:** Part of the measured action complementarity depends on access to the reference identity assignment.

**Why Existing Methods Are Insufficient:** A method restricted to the initial speaker inventory cannot introduce a completely absent speaker identity.

**Implication for New System Design:** Evaluate identity discovery and remapping separately from selecting a separator. Treat their failure rates as distinct design constraints.

**Limitations / Alternative Explanations:** Five actions, nine parent sessions and shared source recordings. Activity coverage does not determine lexical correctness. Test-time matching using complete recordings also uses future speech.

### Observation 21 — Full reprocessing raises word errors despite recoverable recordings

**Research Question:** Can a fixed partial target extractor help individual recordings while worsening the complete corpus?

**Experimental Setup:** All 260 original four-channel recordings in 65 calibration-speaker-disjoint dialogues. A common Silero/Whisper first pass, 28-update PATSE and reference-assigned cpWER.

**Quantitative Evidence:** Processing all targets reduces edit counts on 120 recordings, increases them on 135, and adds 4,109 edits overall. At 25% of incremental stage time the raw, word-density and reference-oracle policies have cpWER 75.61%, 75.39% and 73.21%.

**Supporting Figure / Table:** replay_budget_word_errors and results/metrics/replay_processing_budget/recordings.csv.

**Interpretation:** Some recordings contain recoverable material; indiscriminate processing consumes compute and can increase errors.

**Why Existing Methods Are Insufficient:** The fixed extractor provides no decision about when to retain the input. The simple density rule captures only a fraction of the conditional headroom.

**Implication for New System Design:** Compare any proposed scheduler with bypass and identical-cost fixed processing. Evaluate whether its inference-time signal forecasts both gains and damage.

**Limitations / Alternative Explanations:** Partial training, supplied directions, repeated placements and offline warm stage timings. The oracle sees references and actual action costs. Complexity, hardware contention and omitted acquisition costs limit deployment conclusions.

### Observation 22 — A correct phrase can appear on several extracted streams

**Research Question:** When recognizable words survive separation, do they stay exclusive to the requested target?

**Experimental Setup:** Original four-word phrases appearing once across a dialogue were anchored to independently verified utterances. Native ASR segments had to overlap the source interval by at least 150 ms.

**Quantitative Evidence:** Of 2,921 phrase placements recognized on raw audio, 115 appeared only on the intended output, 2,361 on the intended and other outputs, and 47 exclusively on another output. The estimated duplicated-on-intended-and-other fraction is 80.8% with a dialogue-bootstrap interval of 75.5–85.8%.

**Supporting Figure / Table:** replay_wrong_stream_phrases and results/metrics/replay_phrase_attribution/phrases.jsonl.gz.

**Interpretation:** Recognizing the right words on one stream can coexist with substantial cross-stream duplication.

**Why Existing Methods Are Insufficient:** Any lexical recovery criterion that only asks whether one output contains a phrase will count some duplicated output as successful.

**Implication for New System Design:** Test a verification rule that checks whether a recovered phrase is exclusive to the intended speaker and retain bypass when attribution is uncertain.

**Limitations / Alternative Explanations:** The n-grams overlap. Only acoustically verified source intervals contribute. Acoustic cross-talk and incidental recognizer text have not been independently separated; acoustic hallucination is unadjudicated.

### Observation 23 — The effect of changing the attractor reverses across corpora

**Research Question:** Does an EDA attractor consistently improve on the TA attractor under identical local training?

**Experimental Setup:** Both decoupled-objective models trained for 150 epochs. Selection used ten development-ranked weights and froze both models before deployment on LibriCSS and NOTSOFAR.

**Quantitative Evidence:** EDA minus TA DER was +8.49 points on 54 LibriCSS recordings and -11.99 points on 129 NOTSOFAR meetings. EDA covered 2,608 previously missed NOTSOFAR utterances and lost 145 previously covered ones.

**Supporting Figure / Table:** beyond_der_attractor_count and results/metrics/beyond_der_local/analysis_eda/summary.json.

**Interpretation:** Changing the attractor changed both the sign of the aggregate effect and which reference turns retained activity.

**Why Existing Methods Are Insufficient:** A single average gain obscures failure on LibriCSS. Model architecture cannot compensate uniformly for training and recording-domain differences.

**Implication for New System Design:** Evaluate future discovery and recovery policies across microphone, roster and activity distributions with independent identity scoring.

**Limitations / Alternative Explanations:** Models use local training. Independent reference-based session assignments define activity recovery. Neither source-domain causality nor lexical recovery follows from these comparisons.

### Observation 24 — A higher recognizer margin can select an empty transcript

**Research Question:** Can the original sentence confidence choose a useful stream without the reference transcript?

**Experimental Setup:** A lower-quartile rule on 544 development utterances triggered real two-pass processing. Fifty-four independent test source utterances contributed one waveform per recording. The 100-update SpatialNet and original Kaldi decoder supplied both streams.

**Quantitative Evidence:** Of 13 switched outputs, 12 increased word errors and 1 reduced them. Two selected streams returned no words. Overall errors changed from 345 to 473 over 1,208 words. A reference oracle over the very same attempted outputs would produce 340 errors.

**Supporting Figure / Table:** spatialnet_live_confidence_damage and results/metrics/spatialnet_selective_asr/scored_utterances.jsonl.

**Interpretation:** Kaldi measures competition among sentence paths inside one lattice. A stream containing only one surviving path can have an extremely high margin even when its transcript is empty.

**Why Existing Methods Are Insufficient:** Sorting outputs by that margin alone permits a low-information path to replace an audible utterance. Thirteen interventions incurred additional compute for one edit-count improvement.

**Implication for New System Design:** Test independent speech-preservation or cross-stream attribution checks before using a confidence increase to replace a raw transcript.

**Limitations / Alternative Explanations:** The cohort uses supplied utterance boundaries, local partial weights and a shared machine. Two empty outputs establish an observed failure case. They do not explain all twelve deteriorations.

### Observation 25 — Mask and covariance windows have different effects

**Research Question:** Does increasing temporal context benefit both stages of the same beamformer?

**Experimental Setup:** Three-second and 12.8-second inputs shared identical central STFT frames, seven microphones, physical reference and target time samples. Six independent original NOTSOFAR scenes supplied 33 active target instances.

**Quantitative Evidence:** Changing only mask-estimation context gave +0.29 dB (scene-bootstrap 95% interval +0.18 to +0.52). Changing only covariance duration with reference masks gave -1.01 dB (-1.86 to -0.34). The learned-mask covariance effect was -0.18 dB (-0.36 to +0.00).

**Supporting Figure / Table:** mca_mask_and_covariance_context and results/metrics/mca_long_context/source_actions.jsonl.

**Interpretation:** The shared central waveform removes changes in the scored speech segment as an explanation for this comparison. Extra mask context and extra covariance samples affected different operations.

**Why Existing Methods Are Insufficient:** One fixed time window for all operations offers no independent control over mask context and covariance stationarity.

**Implication for New System Design:** Compare adaptive covariance duration against a fixed short reference while holding the mask-estimation context and evaluation samples fixed.

**Limitations / Alternative Explanations:** Six scenes, reference speaker activity and a six-update separator trained on three-second windows. The data do not identify a unique physical mechanism or the optimum window in a fully trained model.

### Observation 26 — Trained output streams can be intelligible yet assigned to the wrong target

**Research Question:** Which choice matters more on these original samples: separator size or target-stream assignment?

**Experimental Setup:** All ten author-published seven-channel LibriCSS mixtures were matched to original physical waveforms. Nine test anchors contain 295 target words. The same original decoder processed both outputs of each trained separator. One development example and one independently verified secondary utterance are separate.

**Quantitative Evidence:** The raw input had 112 edits. Reference-guided output choice gave 20 edits for Small and 23 for Large. Selecting the higher sentence margin instead gave 118 and 123 edits. Each model switched outputs on 4/9 anchors, and 3 of those switches contained a phrase unique to an overlapping speaker’s transcript. An oracle allowed to choose between both sizes and bypass achieved 19 edits.

**Supporting Figure / Table:** spatialnet_published_stream_recognition, spatialnet_author_demos/scored.jsonl and spatialnet_author_demos/phrase_support.jsonl.

**Interpretation:** Both trained models produced an output with good target words on these examples. In several cases the margin selected a stream with text supported by the competing speaker. Sentence confidence describes the recognition of that stream and provides no direct target identity.

**Why Existing Methods Are Insufficient:** Even with high-quality separation, selecting a stream from sentence confidence alone discarded much of the available target recognition. The additional oracle gain from changing separator size was one edit once target identity was supplied.

**Implication for New System Design:** Evaluate target-speaker verification and a safe fallback independently of action scheduling. Measure their relative contributions while retaining both decoded streams.

**Limitations / Alternative Explanations:** All examples were selected by the authors at 40% nominal overlap. No inference checkpoint or per-model compute was available. Four-word support lacks independent word times on partly overlapping turns. The comparison supplies anchor boundaries and does not establish a population effect.

### Observation 27 — Level cues affect two objectives differently in an intermediate SpatialNet

**Research Question:** Does suppressing inter-channel level difference change count accuracy and source reconstruction in the same direction?

**Experimental Setup:** At 1,000 local updates, preserve all physical microphone phases and replace the seven channel magnitudes with the reference magnitude. Train count probes on three scenes and score nine other scenes. Use the capacity-matched source subset for SI-SDR.

**Quantitative Evidence:** Count accuracy fell from 40.48% to 23.63% on 2,903 frames. The paired change had a 95% scene-bootstrap interval of -24.51 to -9.34 pp. Across 11 sources in 4 scenes, the mean acoustic change was +0.72 dB (+0.11 to +1.45).

**Supporting Figure / Table:** spatialnet_frozen_cue_ablation, frame_predictions.csv and source_scores.csv in results/metrics/spatialnet_representation_ablation.

**Interpretation:** A cue carrying information for counting also shifted the separation output unfavorably on these capacity-matched source images.

**Why Existing Methods Are Insufficient:** A single acoustic gain score cannot describe how much speaker-count information the representation retains.

**Implication for New System Design:** Measure speaker-presence errors and waveform recovery jointly when evaluating feature or channel selection.

**Limitations / Alternative Explanations:** Nine validation scenes for counting and four for the acoustic contrast. Removing cues after training changes the input distribution. The checkpoint is intermediate, the separator has two outputs and the probe is linear.

### Observation 28 — The oracle gains more from bypass than from switching steering methods

**Research Question:** At the full recorded budget, how many additional word edits can be avoided by adding the second steering method after allowing bypass?

**Experimental Setup:** Hold constant the 28-update PATSE checkpoint, four microphones, 65 source dialogues, 260 acoustic recordings and Whisper Large-v3. Score the raw, empirical and physically steered outputs on 63,976 reference words across placements.

**Quantitative Evidence:** Empirical processing on every recording gave 82.03% cpWER, geometric processing 82.26% and raw 75.61%. Empirical steering with oracle bypass avoided 1958 edits relative to raw. Adding physical steering to these choices avoided a further 219 edits. Among 69 initially inexact placements with clear boundaries, 9 were recovered by both and none exclusively by either.

**Supporting Figure / Table:** replay_steering_budget_all and results/metrics/replay_steering_choice/all/recordings.csv.

**Interpretation:** The benefit of retaining the raw transcript exceeded the marginal value of the additional steering action. Exact recovery on the unambiguous subset showed little complementarity between these two steering rules.

**Why Existing Methods Are Insufficient:** Uniformly processing every meeting produced additional word errors on this checkpoint. A chooser between two processed outputs alone cannot retain an already-correct raw result.

**Implication for New System Design:** Include unchanged input as an explicit action. Evaluate confidence-guided bypass before introducing a more expensive steering selector.

**Limitations / Alternative Explanations:** Extraction uses known target directions and an intermediate model. Source placements repeat the same dialogue. The lexical subset excludes ambiguous boundaries. Measured runtimes span two host-load regimes, and oracle choices use references.

### Observation 29 — Finer channel selection preserved existing activity without increasing recovery

**Research Question:** Do different speakers need different microphone subsets to recover a missed turn?

**Experimental Setup:** Use the same fixed speaker assignment on 4,479 test turns from 54 LibriCSS recordings. Purchase complete two-, four- or seven-channel actions at their measured wall times. Compare the 11 registered budgets.

**Quantitative Evidence:** The maximum additional recall count from speaker-level choice over recording-level choice was 0 at any budget. Each recovered 150 of the 301 misses at the largest budget. Without a budget constraint the development-fixed policy damaged 7 previously covered turns and speaker-wise hindsight damaged 0. Earlier verified turns recovered 135 and damaged 14.

**Supporting Figure / Table:** libricss_shared_subset_budget, libricss_speaker_channel_choice and speaker_channel_budget/purchase_ledger.jsonl.

**Interpretation:** On these inputs, finer-grained reference knowledge changed which correct turns survived. The additional flexibility yielded no extra recovered turns over a recording-level oracle.

**Why Existing Methods Are Insufficient:** The fixed seven-channel action damages a small number of previously covered turns. Even using privileged earlier outcomes of the same speaker failed to reproduce the hindsight result.

**Implication for New System Design:** Measure preservation as a distinct design objective before investing in per-speaker scheduling for extra recall.

**Limitations / Alternative Explanations:** Three nested subsets and one spatial refinement, nine parent sessions and supplied identity/coverage. A new separation action or a different geometry could change the result. Benefits at word level require independent evaluation.

### Observation 30 — The better array subset depended on the target source image

**Research Question:** Does a full microphone array dominate on the same acoustic target?

**Experimental Setup:** Run the official ArrayDPS prior for 400 steps on five released simulator crops from three validation scenes. Compare four and seven physical microphones using the same reference microphone, sample clock, 8 kHz bandwidth and known source count.

**Quantitative Evidence:** More than 1 dB of SI-SDR improvement occurred on 4/13 targets for four microphones and 5/13 for seven. The four-microphone action was the only successful action on 2 targets and seven microphones were uniquely successful on 3. Their union reached 7/13.

**Supporting Figure / Table:** notsofar_matched_extractor_sources and notsofar_matched_extractors/sources.jsonl.

**Interpretation:** A fixed full-array action left improvements available on a smaller physical subset. Which action succeeded depended on the target and mixture for this comparison.

**Why Existing Methods Are Insufficient:** One sample of the blind separator with a known source count could not deliver the better output for every target.

**Implication for New System Design:** Treat target-specific acoustic verification as a hypothesis to test across independent scenes and repeated sampler seeds.

**Limitations / Alternative Explanations:** Only three validation scenes, one sampler trial per input, retrospective one-to-one source assignment and an acoustic threshold. Microphone count, subset geometry and stochastic variability are confounded. This pilot gives no estimate of additional words recovered in a meeting.

### Observation 31 — Switching microphones recovered some missed activity and damaged previously covered turns

**Research Question:** When the same conversation is recorded twice, how many existing speaker identities retain useful coverage on the other device?

**Experimental Setup:** Compare the two assigned seven-channel arrays for each of the 80 original NOTSOFAR meetings. Four local EEND models use the same thresholds and seven-channel mean frontend. Link output speakers by predicted activity overlap over the complete meeting. A miss has less than 5% mapped coverage and a recovery reaches 50%.

**Quantitative Evidence:** For the hybrid TA with α=2, 8,004 of 19,331 Plaza reference turns were missed. The Rockfall recording covered 567 of these under separate reference rematching and 160 with predicted links. With predicted links, switching every turn dropped 2,950 of 7,655 previously covered turns below 50%.

**Supporting Figure / Table:** notsofar_cross_device_identity and notsofar_device_identity/conditions.csv.

**Interpretation:** The physical recording changes activity coverage on the same speech. An aggregate DER comparison omits the opposite transitions of individual turns.

**Why Existing Methods Are Insufficient:** Changing the input device for every speaker also changes coverage of speakers that the initial device captured. Recovering a missing identity requires additional evidence if the initial output roster lacks that speaker.

**Implication for New System Design:** Test selection and identity verification jointly using original multichannel audio. Quantify preserved turns and words alongside gains on the missing ones.

**Limitations / Alternative Explanations:** Hardware and placement change together. Predicted identity linking uses future audio. The measurements concern locally trained diarizers and activity coverage. The effect on lexical accuracy and online selection needs separate testing.

### Observation 32 — Activity recovery and reference-word recovery on matched devices

**Research Question:** Do channel selection, spatial clustering and native adaptation recover the same turns and their reference words?

**Experimental Setup:** Compare 13 microphone subsets, WPE/cACGMM and five-epoch KD with the same channel-zero identity assignment and Whisper output, over 268 distinct turns in 1 meeting(s), test/scores_first_pair. A miss has under 5% activity coverage, a recovery reaches 50%.

**Quantitative Evidence:** The development-selected action recovered 71 of 238 missed turn/device instances and damaged 31 of 262 initially covered instances. A per-turn oracle reached 74. In 5 initially missed instances, an action both recovered activity and newly covered all normalized reference words. Only the channel family succeeded on 1, spatial clustering alone on 2, and adaptation alone on 69.

**Supporting Figure / Table:** notsofar_native_action_matrix_test_scores_first_pair with initial_misses.csv.gz and device-level turn_actions.csv.gz.

**Interpretation:** The fixed identity map exposes transitions hidden by independent per-action speaker permutations. Recovery of activity places a smaller requirement on the system than full reference-word coverage.

**Why Existing Methods Are Insufficient:** A channel or activity intervention can change who receives a recognized word, but it cannot add lexical content missing from a frozen recognizer output.

**Implication for New System Design:** Measure both activity and word recovery before choosing between an attribution repair and a new recognition pass. The per-turn action union bounds additional activity gains for these specific measured interventions.

**Limitations / Alternative Explanations:** Whole-recording transductive processing, a local teacher and an exploratory cohort. Duplicate device captures share reference speech. A fully covered reference turn can still have extra inserted words; their times are saved separately. Noise and separation effects on a second recognition pass require independent measurements.

### Observation 33 — Joint training restored separation quality to the microphone level on the held-out crops

**Research Question:** Does improving the printed joint training objective produce a better waveform than the reference microphone?

**Experimental Setup:** Train the NSD and MC modules together for 20 epochs on 12 aligned windows from six original simulation scenes. Score 33 active source images from 12 windows in 6 other scenes with the same seven microphones, native source slot and MVDR.

**Quantitative Evidence:** Relative to the raw microphone, mean SI-SDR changed from -3.690 dB at initialization to -0.009 dB. The paired improvement was +3.68 dB (95% scene-bootstrap interval +2.74 to +4.61). Replacing learned activity with reference activity on the trained separator changed mean SI-SDR by -7.6e-07 dB.

**Supporting Figure / Table:** mca_joint_training_heldout_sources and results/tables/mca_joint_training_heldout_sources.csv.

**Interpretation:** The improvement over initialization eliminated most of the loss caused by the untrained separation path. The average waveform quality after training was close to the original microphone.

**Why Existing Methods Are Insufficient:** Development mask loss and an improvement against initialization alone would miss the absence of a mean gain over the input. Supplying perfect activity produced almost identical outputs for this checkpoint.

**Implication for New System Design:** Retain raw audio as a candidate action, measure improvement against it per source, and test whether the separator actually changes its output when activity changes.

**Limitations / Alternative Explanations:** Six independent validation scenes, oracle source enrollment and 240 optimizer updates. Correlated target slots share mixture windows. These data provide neither an asymptotic training result nor a conclusion about the authors’ unavailable model.

### Observation 34 — Extra words often matched another physical wearer more closely

**Research Question:** Do fixed-identity extra words show different physical speaker association in the same decoded stream?

**Experimental Setup:** Analyze an original held-out meeting on two seven-channel arrays. Collect the four independent wearable microphones after scoring and match identities from the publisher transcription. Compare peak absolute normalized waveform correlation at word time with the assigned and all other wearers.

**Quantitative Evidence:** On 4,781 of 4,836 word/device instances, the assigned wearer had the largest correlation for 253/2,758 inserted words and 1,251/2,023 other decoded words. Each device shows the direction of this association separately in the source table.

**Supporting Figure / Table:** notsofar_personal_microphone_test_scores_first_pair and notsofar_wearer_reference/test/scores_first_pair/words.csv.gz.

**Interpretation:** Many extra tokens occurred in acoustic intervals with a stronger match to another physical microphone. A transcript insertion on a fixed speaker stream can coexist with real speech elsewhere in the meeting.

**Why Existing Methods Are Insufficient:** A recognizer confidence or output-to-output similarity cannot directly tell which person wore the microphone carrying the strongest acoustic match.

**Implication for New System Design:** Test whether microphone-array measurements available at inference can approximate this offline speaker-attribution evidence while preserving correct words.

**Limitations / Alternative Explanations:** One independent meeting with repeated physical captures. The reference identity is assigned offline, wearable microphones also pick up other voices, and other decoded words include substitutions. Association does not adjudicate acoustic hallucination. An independent meeting-level confidence interval cannot be estimated.

### Observation 35 — Most distant-microphone false-alarm speaker time occurred during solo speech

**Research Question:** Can a correct total meeting speaker count coexist with excessive simultaneous activity?

**Experimental Setup:** Split all 128 overlap-inclusive scored outputs from 16 AMI meetings at native annotation and hypothesis boundaries. Reconcile the durations with the independent NIST-checked scores. Bootstrap whole meeting series.

**Quantitative Evidence:** For the baseline TA distant microphone, solo speech accounted for 67.1% of false-alarm speaker time (four-series 95% interval 57.6–71.7%). In the 11 meetings with an exact first-stop count, multiple hypotheses were active during 95.6% of reference solo time.

**Supporting Figure / Table:** ami_false_alarm_by_concurrency and results/failure_analysis/beyond_der_ami_concurrency/count_pairs.csv.gz.

**Interpretation:** The model frequently activated extra streams while a single reference speaker was talking. Measuring silence errors alone would miss this contribution.

**Why Existing Methods Are Insufficient:** A single count for an entire meeting provides no constraint on how many output streams stay active at a given moment.

**Implication for New System Design:** Evaluate a frame-level overlap or cardinality check separately from a global speaker-count estimator, retaining separate false-alarm and miss accounting.

**Limitations / Alternative Explanations:** Frozen locally trained models, four meeting series and meeting-specific microphone conditions. An exact total count does not establish identity accuracy. No causal effect of a proposed verification module was tested.

### Observation 36 — Lower development DER coincided with a larger speaker-count error

**Research Question:** Do changes in duration-weighted diarization error predict changes in global speaker-count accuracy on mono recordings?

**Experimental Setup:** Compare frozen 150-epoch local EDA and TA checkpoints on the same 25 MCoRec development recordings. Score all reference activity, including overlap, with zero collar. Compare each estimated first-stop count with the number of speakers active inside that recording’s scoring region.

**Quantitative Evidence:** EDA minus baseline TA was -14.00 percentage points in pooled DER (paired 95% interval -17.22 to -11.44) and +0.84 speakers in count MAE (interval +0.60 to +1.00). Each component of the underlying DER scores matched the independent NIST scorer.

**Supporting Figure / Table:** mcorec_development_count_vs_der and results/metrics/mcorec_development_diarization/paired_model_differences.csv.

**Interpretation:** On this cohort the lower-error diarizer by duration made larger mistakes about how many people spoke.

**Why Existing Methods Are Insufficient:** Selecting a model using pooled DER alone would favor the model with worse speaker-count MAE in this comparison.

**Implication for New System Design:** Measure both reference-time attribution and session-level counts when choosing a candidate-detection model. Track short speakers separately before drawing a recovery conclusion.

**Limitations / Alternative Explanations:** These development recordings contributed to checkpoint selection. Public MCoRec test data do not supply timed references. Local training, frequent overlap, and the architectures’ different attractors limit generalization.

### Observation 37 — Speaker credit for unassigned words changed the apparent recovery damage

**Research Question:** How much of the initially correct speaker-attributed word coverage relies on assigning a person to a stream of words with no predicted speaker activity?

**Experimental Setup:** Use identical continuous Kaldi words and timestamps on 129 held-out NOTSOFAR meetings. Preserve the initial local TA assignment for evaluation and link each alternative to its activity by predicted overlap. Compare retaining and withholding speaker credit from the unassigned stream. Reconcile the ordinary baseline word errors for every meeting.

**Quantitative Evidence:** The initial TA left 88,981 of 106,353 recognized words without overlapping speaker activity (83.7%). The optimal lexical permutation associated this stream with a true speaker in 129 meetings. Excluding this association reduced initially word-covered turns from 343 to 30 of 25,186. TA hybrid α=1 gained 196 turns under each rule. It lost 326 previously covered turns under the original anchor and 13 under assigned-only credit.

**Supporting Figure / Table:** notsofar_word_identity_alignment and results/recovery_oracle/notsofar_fixed_word_identity/meeting_word_errors.csv.

**Interpretation:** A retrospective permutation can give words from the fallback stream a speaker identity. That choice changes the pool of turns available to lose during reprocessing.

**Why Existing Methods Are Insufficient:** An aggregate speaker-attributed error or coverage score alone cannot distinguish a word supported by estimated speaker activity from a word credited through a fallback-stream permutation.

**Implication for New System Design:** Retain an explicit unassigned state and report identity-supported gains, losses and insertions separately when evaluating selective recovery.

**Limitations / Alternative Explanations:** This is a post-hoc diagnostic of four local diarizers, one Kaldi backend and a five-second scoring collar. Whole-session matching is retrospective. The strict count is a separate diagnostic from the organizer metric. A newly appearing reference speaker outside the initial identity set cannot be recovered under this matching rule.

### Observation 38 — The neural diarizer reduced missed speech and increased total diarization error

**Research Question:** When a neural activity model refines spectral clusters, how much missed speaker time is recovered and what happens to previously correct attributions?

**Experimental Setup:** Compare the spectral-clustering enrollment with its released single-channel DCF NSD refinement on the same input in 80 official NOTSOFAR evaluation meetings. Each meeting contributes two distinct microphone arrays. Match NIST component scores for every device, and keep the initial enrollment identity for the paired turn analysis.

**Quantitative Evidence:** Miss changed by -3.10 percentage points, false alarm by +4.60, confusion by +0.77, and DER by +2.28 (95% meeting-bootstrap interval +1.84 to +2.77). Among paired turn/device instances, recovery crossed the registered coverage threshold for 168/768 initial misses without overlap and 116/20,169 with overlap. In total, 125/15,726 previously covered instances lost coverage.

**Supporting Figure / Table:** notsofar_initializer_full and results/failure_analysis/notsofar_initializer_full/per_utterance.csv.gz.

**Interpretation:** The reduction in missed speaker time was smaller than the increases in false-alarm and confusion time. Retaining the enrolment identity yielded fewer turn recoveries during overlap despite a much larger pool of initial misses there.

**Why Existing Methods Are Insufficient:** Refining the activity of existing cluster identities leaves no direct mechanism for introducing a speaker omitted by the initialization. More predicted activity can also create false alarms.

**Implication for New System Design:** Evaluate a candidate-generation stage separately for newly appearing speakers and for refinements to known speakers. Measure the cost in extra speaker time alongside the fraction of previously missed turns recovered.

**Limitations / Alternative Explanations:** The two arrays capture the same reference speech. This analysis uses a released single-channel DCF component, a cross-corpus evaluation and thresholds on activity. It does not measure lexical recovery, infer causality from the overlap strata, or evaluate the unavailable authors’ full MCA model.

### Observation 39 — A second physical array provided complementary activity but switching could damage more turns than it recovered

**Research Question:** Across two microphones and two diarization stages, does a single fixed action recover all the missed turns that any individual action can recover?

**Experimental Setup:** Use the same first channel of each physical array throughout 80 NOTSOFAR meetings. Anchor scoring to the initial Plaza spectral clusters. Associate Rockfall cluster identities with Plaza through whole-recording prediction overlap. Reuse this association after the neural refinement.

**Quantitative Evidence:** Among 10,268 initially missed turns, the best fixed action recovered 719, while the union covered 780. The difference of 61 turns is 0.59 percentage points of recall (paired meeting-bootstrap 95% interval 0.40 to 0.83). Switching all turns to the best fixed action lost coverage on 1,390 of 8,040 previously covered turns.

**Supporting Figure / Table:** notsofar_sc_array_complementarity and results/recovery_oracle/notsofar_sc_array/per_utterance.csv.gz.

**Interpretation:** Each action recovered turns that the other two missed, but the union added relatively little recall beyond the best fixed action. Unconditional switching incurred losses on the original correct turns.

**Why Existing Methods Are Insufficient:** A higher recovery count on preselected misses omits losses elsewhere. Even selecting with evaluation labels leaves most of the initial misses outside the candidate set.

**Implication for New System Design:** Compare the benefit of candidate discovery with the smaller measured headroom from switching these existing candidates. Include preservation of previously correct activity in policy evaluation.

**Limitations / Alternative Explanations:** A single channel on each physical array, fixed initial identity inventory, offline alignment and an activity threshold. Word recovery, online ID association and the cost of acquiring a second array were not evaluated here.

### Observation 40 — Many missed turns could not meet the recovery criterion with their original enrollment

**Research Question:** Did the neural diarizer receive the relevant speaker as a candidate over enough of the missed turn?

**Experimental Setup:** Reconstruct the selected identity supports and positive decisions from the native posterior arrays for 38,662 turn/device instances in 80 NOTSOFAR challenge meetings. Keep the original mapping from clusters to reference identities. Validate the recovered coverage against the preceding per-turn score.

**Quantitative Evidence:** Of 20,937 initial misses, 6,856 had no mapped cluster, 5,149 had a mapped identity with zero selected support, and 252 had positive support below 50%. Together these are 58.5% of initial misses. Another 8,396 had sufficient support yet remained below the coverage threshold. Only 284 crossed it.

**Supporting Figure / Table:** notsofar_nsd_enrollment_support and results/failure_analysis/notsofar_nsd_support/per_utterance.csv.gz.

**Interpretation:** The frozen enrollment and window selector excluded enough frames to rule out recovery in more than half the cases. Even when the relevant identity was available, many overlapped turns remained missed.

**Why Existing Methods Are Insufficient:** Changing the posterior threshold on the available slots cannot introduce an omitted identity or activate it in a window with zero support. Support alone does not guarantee detection.

**Implication for New System Design:** Measure candidate recall before the activity network and distinguish proposed changes to discovery, window selection and final activity decisions.

**Limitations / Alternative Explanations:** The mapping is fixed retrospectively for scoring. A cluster assigned to another person can contain some of the reference voice. These mutually exclusive diagnostics concern an activity criterion and two correlated device captures of the same speech.

### Observation 41 — Laptop obstruction coincided with a large loss of direction accuracy at matched positions

**Research Question:** Which recorded changes in the acoustic environment coincide with a loss of direction accuracy at the same target positions?

**Experimental Setup:** Score the complete source archive’s 80 original RSL2019 test recordings with the released PhaseCoder weights and a fixed signed-angle decoder. Use the corpus README to associate each condition with the 20 target azimuth–distance pairs. Average equally over matched positions and resample whole positions.

**Quantitative Evidence:** On original PCM, undisturbed mean Acc@10 was 82.41% versus 47.71% with the laptop (difference -34.70 points, 95% interval -47.94 to -22.53). The laptop difference with common gain was -35.43 points. For raw input, cardboard changed accuracy by -0.33 points (interval -6.44 to +4.68); phone babble changed it by +4.21 points.

**Supporting Figure / Table:** rsl2019_physical_condition_differences and results/metrics/phasecoder_rsl_test/original_conditions/recording_counts.csv.

**Interpretation:** The largest observed change was associated with the laptop recordings and persisted under common gain. The available babble recordings did not show a lower mean angular accuracy under either gain setting.

**Why Existing Methods Are Insufficient:** A direction estimate evaluated only on undisturbed recordings does not quantify reliability when a physical object affects the array observation.

**Implication for New System Design:** Measure spatial reliability under represented obstruction types before using a direction to select a speaker or a channel. Whether this diagnostic predicts real multi-speaker recovery requires a separate experiment.

**Limitations / Alternative Explanations:** Single target, one array design, corpus VAD proxy and local angular-coordinate mapping. The laptop angle varied, its exact pose and attenuation are unknown, and takes are separate recordings. This contrast cannot isolate obstruction geometry, identify the acoustic cause or establish an ASR benefit.

### Observation 42 — Confidence reduced damage when deciding between two direction estimates

**Research Question:** Does the relative confidence of two native outputs help identify which changes to accept?

**Experimental Setup:** Compare raw and common-peak PhaseCoder predictions on 12,220 active 250 ms frames from 80 RSL2019 test recordings. The score for an emitted direction sums its probability mass within 10 circular degrees. A fixed relative-confidence rule accepts the scaled output when its score exceeds the original, treating an abstention as having zero acceptance confidence.

**Quantitative Evidence:** Always switching corrected 630 and damaged 276 previously correct direction decisions. Switching on greater confidence corrected 534 and damaged 146. Requiring an absolute score of at least 0.95 corrected 58 and damaged 9. The source table records every threshold, its denominator and its recording-level bootstrap interval.

**Supporting Figure / Table:** rsl2019_confidence_and_damage and results/metrics/phasecoder_rsl_test/confidence/policies.csv.

**Interpretation:** Relative confidence preserved many initially correct directions that an unconditional switch would lose. Requiring a very high absolute score also discarded many possible gains.

**Why Existing Methods Are Insufficient:** Absolute confidence in one output alone does not identify whether another existing output already points in the correct direction.

**Implication for New System Design:** Evaluate paired confidence and the cost of rejecting a candidate when designing verification. Test any analogous speaker-identity or ASR policy directly with independent meeting data.

**Limitations / Alternative Explanations:** Exploratory analysis of two already computed outputs at one fixed angle convention. This measures single-target localization, with no reduction in the cost of producing both estimates. It does not validate an ASR or diarization policy.

### Observation 43 — Removing a physical microphone left very little localization recovery headroom on this array

**Research Question:** Can a smaller physical channel subset recover direction estimates missed by the complete array?

**Experimental Setup:** Run all six two-microphone pairs, four triplets and the complete four-microphone board on the same 12,220 original-PCM active frames. Verify the complete-array azimuth, distance, elevation and embedding against saved original outputs for each of 80 recordings. Use the released positional encoding for each retained geometry.

**Quantitative Evidence:** Full-array Acc@10 was 74.53%, compared with 0.39–0.81% for triplets. The four-channel head abstained on 1,367 frames; the triplets abstained on 10,310–11,185. Choosing the best subset per recording matched the full array’s 9,107 correct frames. Choosing the best per frame added 4 correct frames.

**Supporting Figure / Table:** rsl2019_native_channel_subsets and results/metrics/phasecoder_rsl_test/channel_subsets/scores/decisions.csv.gz.

**Interpretation:** With this native encoder, original input level and array, practically all correct direction decisions were available with four microphones. Most decisions from smaller arrays were abstentions. Applying the same four-channel peak gain to each triplet raised its accuracy to 2.64–3.40%. The complete array reached 77.42% with that gain.

**Why Existing Methods Are Insufficient:** Microphone removal changes the observed waveforms, the sequence length and the model’s positional encoding. Fewer channels cannot be assumed to supply a comparable localization signal at reduced cost.

**Implication for New System Design:** Use a measured oracle gain to decide whether adaptive subsetting merits further work. Measure abstention coverage and the consequence of a missing microphone before choosing an embedding for a downstream speaker-selection policy.

**Limitations / Alternative Explanations:** One compact physical board, a single target, registered signed-angle decoder, exploratory transfer, and no lexical recovery. The paper’s microphone-count experiment sampled synthetic geometries. Overlap or another array can change the result; the native singleton geometry was undefined.

### Observation 44 — A pooled improvement in diarization came from one long-pause recording

**Research Question:** Does a fixed amount of recording-specific adaptation improve diarization across LibriCSS development conditions?

**Experimental Setup:** Compare the released single-channel precursor before and after five target-recording training epochs with the locally trained teacher. Use all 544 turns from six conditions in development session 0. Check each before/after duration with NIST md-eval and retain the pre-adaptation speaker mapping for turn-level recovery.

**Quantitative Evidence:** Pooled DER fell from 25.06% to 22.56%. DER increased in 5/6 recordings, by a median of 2.46 percentage points across all six. Excluding the long-pause recording, pooled DER increased by 3.65 points. Across all conditions miss changed by +9.24 points, false alarm by -8.72 and confusion by -3.03. Of 33 initially missed turns, 5 became covered. Of 477 initially covered turns, 8 fell below the coverage criterion.

**Supporting Figure / Table:** libricss_adaptation_by_condition_dev and results/metrics/mca_five_epoch_local_teacher/dev/failure_all/recording_adaptation.csv.

**Interpretation:** Adaptation suppressed substantial false alarm in the recording with long pauses. Speech omissions increased overall. The other zero-overlap recording, which had short pauses, also deteriorated.

**Why Existing Methods Are Insufficient:** Pooled DER rewards reductions in false alarm even when more reference speech is missed. It does not reveal whether most recordings or previously covered speakers benefit.

**Implication for New System Design:** Evaluate false alarm, speech coverage and harm on initially correct turns when testing selective adaptation. The leave-one-recording-out result gives a concrete check for sensitivity to a single condition.

**Limitations / Alternative Explanations:** One independent development session with six different recordings. Their speakers, content, baseline errors and pause conditions can covary. These comparisons cannot establish a causal pause effect. The published MCA teacher and independent RTM are unavailable.

### Observation 45 — An unattributed event track changed how speaker counting errors were interpreted

**Research Question:** Do annotation tracks and identified conversational participants give the same assessment of a fixed speaker counter?

**Experimental Setup:** Audit all 43 MagicData-RAMC test dialogues against the OpenSLR archive. Score the same three frozen TA predictions with the author RTTM conversion and with only rows assigned to identified participants. Retain the full-waveform scoring regions and the same thresholds. Check both reference variants against NIST.

**Quantitative Evidence:** All dialogues contained two identified participants and an additional shared G00000000 track with 2,358 event intervals in total. The decoupled baseline’s mean absolute count error changed from 1.56 with three reference tracks to 2.56 with two participants. Hybrid alpha=2 changed from 1.60 to 1.35. None of the three models returned exactly two speakers on these 43 recordings.

**Supporting Figure / Table:** ramc_reference_count_ta and results/metrics/ramc_reference_counts/ta/scores.csv.

**Interpretation:** The decoupled baseline overcounted the two participants on every recording. Both hybrid settings sometimes predicted too few, so removing the event track affected their average absolute counting error differently.

**Why Existing Methods Are Insufficient:** A count derived from every distinct RTTM label combines identities and unattributed sound events in this corpus. It can obscure the error of a system asked to count people.

**Implication for New System Design:** Store the annotation role and distinguish participant counts from reference-track counts when training or evaluating a missed-speaker detector. Report both interpretations where a benchmark includes an unattributed track.

**Limitations / Alternative Explanations:** One corpus, one post-hoc reference interpretation and three locally trained TA variants. Some unattributed sounds, including laughter, may come from a participant. The event label supplies no identity and does not establish another person’s presence.

### Observation 46 — Speaker-level miss rates changed in opposite directions across local cohorts

**Research Question:** Which reference speakers cross the 5% correctly attributed speech threshold when the TA training objective changes?

**Experimental Setup:** Compare local decoupled TA and the speaker-weighted hybrid alpha=2 on identical recordings with five to eight reference speakers. Use the frozen first-stop decoder and per-recording speaker assignment. Each speaker contributes one outcome per recording.

**Quantitative Evidence:** libricss test had 353 baseline and 283 hybrid misses among 432 speaker-recordings. The paired change was -16.2 percentage points (95% parent-group bootstrap -19.0 to -13.4). mcorec dev had 17 baseline and 50 hybrid misses among 132 speaker-recordings. The paired change was +25.0 percentage points (95% parent-group bootstrap +12.0 to +39.7). notsofar test had 312 baseline and 201 hybrid misses among 356 speaker-recordings. The paired change was -31.2 percentage points (95% parent-group bootstrap -34.1 to -28.3).

**Supporting Figure / Table:** results/failure_analysis/beyond_der_missed_speakers/paired_crowded.csv and speakers.csv.

**Interpretation:** The hybrid checkpoint recovered more speaker identities than it lost on the two test cohorts. On MCoRec development it introduced more misses than it removed.

**Why Existing Methods Are Insufficient:** A lower aggregate miss count cannot establish that initially covered speakers remain covered. A missed speaker can have both silence and wrong-identity errors on different solo intervals.

**Implication for New System Design:** Evaluate candidate recovery on both missed and previously covered speakers and retain corpus-specific transition counts.

**Limitations / Alternative Explanations:** The MCoRec development recordings contributed to checkpoint selection. LibriCSS has nine independent test parent sessions. Local training omits the original prior, alpha=2 has an extra warm-start stage, and crossing 5% is a weak activity criterion with no lexical guarantee.

## 9. Research implications / potential novelty

Background: multi-speaker processing combines source discovery, attribution, separation and lexical recognition; their failures and required inputs differ. Executed observations: the simple spatial probe degrades under overlap, feature complementarity is corpus-dependent, aggregate channel-subset headroom is small, and separation can change ASR adversely. The restricted action pilot has zero unlimited complementarity gain, mostly trigger-selection headroom at limited cost, and measurable timed-phrase damage. Motivation is therefore conditional: test whether actual missed utterances are recoverable by complementary actions and whether safe selective processing improves matched cost budgets. No final system novelty is established yet.

The additional attribution separates missing identity from absent activity: all nine completely missed SC speaker instances retain some solo speech, covering 79.03% of their combined solo duration. Five ArrayDPS samples expose a second distinction: mixture-reconstruction selection and lexical correctness disagree on four of ten segments. Finally, the unchanged QA author scorer can accept order-reversed options, so faithful use of a released scorer still needs an independent structural check. These scoped results motivate separate discovery, identity and lexical verification hypotheses; none alone establishes a new system or a causal mechanism.

The full qualified NSD follow-up adds a negative result: none of 301 initial test misses crosses the fixed 50% recovery threshold, 8 previously covered utterances are damaged, and DER rises 18.63% to 26.23%. Adding this action leaves the four-action unlimited union gap at zero. Conversely, the exploratory PhaseCoder contract yields 65 additional direction successes in a four-profile GT union, while the four-channel profile loses 73 directions previously correct with eight channels. These are different tasks. Neither result proves recoverable words or a deployable scheduling benefit; they support testing input-contract validity, action complementarity and damage together.

The completed local EEND-TA comparison provides a separate, positive activity-complementarity result across the two hybrid objectives: notsofar: union 9,598, best fixed 9,339, additional 259; libricss: union 663, best fixed 578, additional 85. Thus the earlier spatial-action pilot's zero gap does not generalize to every action pool. However, each diarizer uses its own GT session mapping for analysis; alpha=2 includes extra training, original pretraining is missing, and the actions also damage previously covered activity. No lexical recovery or matched-budget scheduling benefit is established. The accompanying DER/counting disagreement and uncalibrated existence probabilities motivate validating both the recovery trigger and recovered identity, rather than choosing either from DER alone.

The five-action LibriCSS activity oracle illustrates the importance of identity. Independent reference matching gives 159 recoveries versus 150 for the best fixed action. Reconciliation through predicted identities gives 150 in both cases. A candidate scheduler therefore needs evidence that it can assign recovered words to the correct speaker. On the independent 54-utterance confidence experiment, 12 of 13 stream changes increased word errors, and two selected transcripts were empty. An independent raw-speech preservation check is a testable design hypothesis. The limited separator training constrains both the attainable word recovery and the observed damage.

A future design hypothesis is a candidate detector plus confidence/spatial-quality action selector and an evidence-consistency verifier. This is not an implemented Ours. Necessary evidence includes session-level low-activity misses, held-out per-action recovery success, a material dynamic-versus-best-fixed oracle gap after charging detector/feature/ASR costs, and a favorable correct-versus-damaged recovery frontier. If those gaps are small or harm dominates, a fixed policy with bypass may be the justified outcome.

Nearby work already studies low-activity speaker losses, slot limits, selective reruns and extra-speaker damage: Yamaguchi, arXiv:2611.19160v1 (14November2026). These themes alone are not novel. Spatially informed action choice would require independent matched cost/damage evidence beyond trigger selection; the present pilots do not establish that contribution. Source: https://arxiv.org/abs/2611.19160; detailed comparison in docs/asset_search.md.

## 10. Limitations / future experiments

Finish the highest-priority trained baseline before ranking methods. EEND architecture/trainer and original NSD/WPE/cACGMM components now execute, but original training and full MCA integration remain. Resolve unconfirmed details, acquire/train task-matched weights and run A immediately. Obtain PATSE details/DOA and resolve the measured-coordinate PhaseCoder label/amplitude ambiguities before treating angle-based B/C as original-paper evidence. ArrayDPS now covers all 15 LOCATA static multisource recordings with supplied source counts. The original WSJ-derived test set and a count estimator that works without that oracle remain outstanding. Original RAISE generation/extraction components now execute with authorized weights; paid GPT routing and dependent full-agent evaluation are deferred at the user's request; all 1,000 MMAR and 1,000 public MMAU test-mini DIRECT questions have run under a fixed reconstructed prompt and disclosed 30 s frontend. No full A–E conclusion or seven-baseline reproduction claim is warranted by the current artifact.
