# Baseline Reproduction Audit and Evaluation Report

Training-time audit, 22 November 2026. The published PhaseCoder encoder took 14 days plus 17 hours on eight TPU v5p accelerators. This study loads its released weights. The SpatialNet authors did not report a LibriCSS stopping epoch or total training time. The 100-epoch SMS-WSJ-Plus example cannot establish their LibriCSS compute budget. Both local million-update plans and the full synthetic-corpus expansion have been removed from automatic execution. The paired local MCA training comparison has a one-hour wall-clock ceiling; original held-out inference and scoring continue.

Evidence register updated 22 November 2026. **Full original-paper reproductions completed: 0 of 7.** The deliverable contains actual code, logs, data manifests, formula tests and measured diagnostics. Missing trained systems and unexecuted A–E combinations are explicitly retained. No published paper score has been inserted as a locally measured result.

## 1. Experimental setup and dataset characteristics

Ubuntu workspace: /home/yereum/proj/multi-speaker/own/baseline. GPU: one NVIDIA GeForce RTX 5080, 16 GB. Separate Python 3.11 environments isolate CPU analysis, CUDA PyTorch and JAX/NNX; a pinned Conda environment supplies native Kaldi. Exact dependency inventories and upstream commits are in results/logs/reproducibility.json and environment_*.lock.txt. Seed 2026 is recorded; bitwise cross-hardware reproducibility is not assumed.

| Dataset / split | Sessions | Recordings | Channels | Annotated utterances |
| --- | --- | --- | --- | --- |
| libricss / dev | 6 | 6 | {'7': 6} | 544 |
| libricss / test | 54 | 54 | {'7': 54} | 4479 |
| mcorec / train | 56 | 56 | {'1': 56} | 19076 |
| mcorec / dev | 25 | 25 | {'1': 25} | 8561 |
| mcorec / test | 67 | 67 | {'1': 67} | 0 |
| notsofar / train | 72 | 596 | {'7': 250, '1': 346} | 18178 |
| notsofar / dev | 36 | 306 | {'7': 129, '1': 177} | 10473 |
| notsofar / test | 129 | 1205 | {'7': 386, '1': 819} | 29777 |
| wolf / unassigned | 14 | 282 | {'1': 282} | 0 |

Counts describe the actual local release before UEM clipping. There are 90,922 scored GT utterance characteristic records. LibriCSS uses only 60 raw full arrays; thousands of overlapping crops are excluded. Its eight-channel clean stems are sources, not microphones. MCoRec is mono; its evaluation labels are missing. NOTSOFAR stacks seven mono files only according to devices.json, rejecting incomplete devices. WOLF has 282 individual mono files. The author paper confirms synchronization, enabling additional eight-channel views for 14 local games. The updated manifest and follow-up spatial measurements preserve original channel numbering. Speaker-time annotations and an official split remain unavailable. Raw audio is unchanged.

LibriCSS parent session 0 is development and sessions 1–9 are test. NOTSOFAR and MCoRec retain local release splits. Multiple devices/mini-sessions are grouped by shared meeting/parent for leakage and uncertainty. DOA, distance, movement, SNR, RT60 and aligned clean reference information are not fabricated. See docs/datasets.md for exact adapters and limitations.

The published Lhotse v1.29.0 speaker-to-clean-stem map now matches all 60 local LibriCSS sessions. Every clean file is one second shorter than its raw array recording. In 192 development solo windows, raw-versus-clean correlation peaks vary from -88.56 to +8.38 ms. These are diagnostic estimates, not verified alignment labels. The stems are clean playback sources, not reference-microphone source images; naive sample-aligned SI-SDR/SDR is therefore withheld.

![dataset_characteristics](../figures/dataset_characteristics.png)

Empirical distributions of lexical utterance duration and overlap in the locally available development annotations. UEM governs scored overlap. These distributions describe annotation units, which differ across corpora; they are not speaker-miss measurements. All examples are real, and no model output is inferred.

Source-disjointness qualification for all LibriCSS results: the official session split shares430 source-utterance IDs and31 speakers between dev and test;946 test utterances reuse dev source IDs. Parent-session bootstrap intervals condition on this released corpus, not independent underlying speech or unseen-source generalization. Exact audit: results/metrics/libricss_source_reuse.json. No frozen settings or predictions were changed.

## 2. Baseline reproduction results

| Baseline | Executed or implemented | Still required |
| --- | --- | --- |
| Beyond DER | Three local TA objectives and one EDA model, each with 150 epochs and 183 test recordings. Original-corpus transfers include AMI, VoxConverse, RAMC, AISHELL-4 and AliMeeting. | Original 80,000-hour pretraining, training details and complete original benchmark tables. |
| MCA-DCF-DS | 60 LibriCSS initializations, 25,026 adaptation mixtures, 7-channel MC training pilot, MVDR and a six-scene mask/covariance comparison. | Independent RTM model, original teacher and MC training, NOTSOFAR initialization and five-epoch adaptation with KD. |
| SpatialNet | 132,553 source FLACs verified. Native mixer checks and original Kaldi on 54 test utterances at 8, 100 and 1,000 updates. Separate live confidence policy on 54 additional utterances. Published trained audio scored on nine LibriCSS test examples and ten real REVERB examples. The complete 4,479-utterance LibriCSS test split was evaluated at 1,000 updates. | Completed Small and Large training and original task-specific tests. The million-update local budget is an explicit experimental choice. |
| PATSE | TIGER-Large with DOA conditioning, 28-update pilot. All 260 speaker-disjoint physical replays with measured delay conditioning. Matched Eq. 7 ASR on 260 recordings in completed overlap strata. | Original 50 h/6 h supervision and trained checkpoint, complete PT/FT and original LibriReplay and TEIDAN scores. |
| PhaseCoder | 95 official pretrained JAX tensors, 31 LOCATA recordings and 80 original RSL test recordings with verified microphone order. | Physical output-label and amplitude conventions, elevation range and original evaluation protocol. |
| ArrayDPS | Original prior, 400-step LOCATA evaluation on all 15 static multisource recordings. Five published SMS-WSJ examples independently rescored. | Original WSJ-derived test mixtures, reference images and remaining paper-to-code differences. |
| RAISE | Original Qwen DIRECT on 2,000 public questions. Four-reference IMAGINE and SAM-Audio EXTRACT component runs. | Original prompts, verifier settings and paid semantic router for complete agent evaluation. |

Equation–code correspondence, architecture/tensor interfaces, training and inference requirements, cited predecessors, official-code differences and unresolved parameters are written individually in docs/specs/*.md. Baseline directories contain independent validation/inference instructions and machine-readable status.json. A component test is not an end-to-end trained baseline.

PhaseCoder restored 95 published checkpoint leaves and produced finite azimuth/distance/elevation/embedding arrays for an official-geometry synthetic 250 ms input. Shape: [1,33,129,8], output dimensions 38/13/18/256. Warm CPU model call: 5.36 ms. This is a checkpoint/shape test, with no localization accuracy claim. SpatialNet instantiated its official 1,191,092-parameter default architecture and passed CPU/CUDA finite-output tests; its random-weight timing is excluded from performance comparisons.

Beyond DER now contains full-size EEND-TA and EDA reconstruction networks, waveform frontend, split-checked fine-tuning loop, session decoder and top 10 validation-checkpoint averaging utility. CUDA forward/backward/optimizer tests cover both heads; a real 30 s MCoRec train excerpt also produces a finite update. These are software validation, not original pretraining, convergence or diarization accuracy. Frontend, padding, PIT domain and clip-norm choices remain explicit reconstruction differences.

The public single-channel DCF checkpoint was located on Hugging Face and 531 NSD tensors load strictly into the original NSD-MS2S source. The 7-channel MC separator passes forward/backward, but its inherited Conformer configuration is not verified as the target MC model. The author CHiME-8 refinement and JSALT synthesis repositories were also located. Author WPE+guided cACGMM executed on real 90 s / 7-channel audio with explicit GT initialization; posterior [9, 5628, 513] is finite/normalized. Independent CPU/GPU cACGMM parity differs by at most 4.36e-13; STFT reconstruction by 8.33e-17. This early oracle component check did not establish MCA DER. The later follow-up executes the full spatial equation path with estimated NSD initialization; independent RTM/adaptation training remain absent.

Native Kaldi5.5.1172 and the original NSD extractor now produce actual40-dimensional FBANK and100-dimensional i-vectors from MCoRec dev session_56 (377.6 s, four actual speakers). GT activity/identities explicitly condition this component test. The10ms NSD frontend yields37,758frames and399windows; zero-collar overlap-including DER42.155%, MI9.286%, FA23.449%, CF9.420%, JER44.371% are execution/scorer checks, not faithful MCA or independent RTM-NSD performance. The known count cannot support a speaker-counting claim. All utterance-level records retain oracle provenance.

A fidelity audit found two important distinctions: original NSD returns logits, so the adapter now applies sigmoid; independent NSD uses10ms FBANK, whereas public DCF separates on16ms frames after resizing external NSD masks. Its internal NSD branch is bypassed in released inference. The531 tensors from the SC checkpoint are not established as the separately trained RTM model. Prior16ms diagnostics are retained as unconfirmed frontend variants, not paper ablations. Source hashes, PCM16-cache quantization error, Kaldi commands and corrections are preserved.

Real Qwen2-Audio-7B-Instruct DIRECT inference ran on the first annotated original MMAR archive clip selected before inference. It answered incorrectly (C versus reference B); one fixture gives no dataset accuracy. The initial full-agent attempt encountered gated-weight 403 responses. Both model accesses have since been authorized, and actual Stable Audio generation is complete; the follow-up section reports subsequent branch integration and remaining GPT-4o-mini authentication. Reconstructed prompts and RMS energy are disclosed differences. Full mode fails preflight rather than silently becoming DIRECT.

PATSE backbone validation now strictly loads all 838 published TIGER tensors and executes the original two-source mono network on real audio. It is not trained PATSE. Source inspection exposes a critical decoder constraint: simply changing the upstream source count to 1 makes its sum-to-one mask projection return the input mixture. The connected reconstruction now implements a separately initialized target head without that constraint and explicitly records unpublished spatial-attention choices; the follow-up section reports real-array validation.

## 3. ArrayDPS implementation audit and controlled ASR pilot

The published anechoic EMA checkpoint (SHA256 34e10fb3f9e3ac08a15e996a260c8def03063f9f822b8536fe3eebee5af54d24) and numerical sampler/FCP are used. An overlay removes only an unused import of absent FCP_V2. Every segment runs 400 steps. The exact released-code behavior differs from paper/README settings: sigma_min is 1e-4, S_churn is 5 because the CLI argument is not applied, hop 128, reference weight .3. The paper states 1e-6, 30, hop 64 and weight 1.3. The corrected adapter matches the effective released code and removes padding before the final FCP fit. The initial mixed-setting run remains archived under arraydps_overlap/SUPERSEDED.json, excluded from results below.

The cohort contains all ten prespecified eligible two-utterance overlap components in the development selection, 20 reference utterances, 55.099 s total. Exactly two sources and segment boundaries are oracle inputs. Channels [0,1,2], fixed one trial, seed2026. This is a cross-dataset, short-segment pilot; neither SMS-WSJ reproduction nor continuous speaker discovery. Both conditions use identical Whisper-large-v3-turbo CPU-int8 settings, with official MeetEval cpWER and supplemental ORC-WER.

| Condition | cpWER | ORC-WER | Warm processing RTF | Peak separator GPU |
| --- | --- | --- | --- | --- |
| arraydps_3ch | 108.33% | 106.14% | 8.31 | 1.99 GiB |
| raw_channel_0 | 74.56% | 26.32% | 0.39 | CPU ASR |

cpWER improves on 0 segments, worsens on 10, and ties on 0. ORC-WER improves on 0 and worsens on 10. All cases belong to one parent session: a session-bootstrap confidence interval is undefined. cpWER structurally penalizes the raw single ASR stream for merging speakers, so ORC-WER is also shown. Neither metric is a session-level speaker miss count. Error rates can exceed 100% due to insertions.

![arraydps_asr_paired](../figures/arraydps_asr_paired.png)

Paired ASR errors on ten prespecified two-utterance LibriCSS development segments. The official trained ArrayDPS prior runs 400 steps with effective released-code settings, oracle source count two and oracle segment boundaries. Both conditions use the same Whisper-large-v3-turbo CPU-int8 decoder. cpWER enforces speaker-stream consistency; supplemental ORC-WER permits reference utterance combination. Values above 100% are possible through insertions and are not clipped. Points above the diagonal indicate harm. All segments come from parent session0, so no independent-session confidence interval is available.

![arraydps_compute_pilot](../figures/arraydps_compute_pilot.png)

Measured warm processing cost and CUDA allocation for the same ten ArrayDPS pilot segments on one RTX5080. ASR runs on CPU with four threads. CUDA timing is synchronized and peak allocation reset per trial. Cold model loads, GT-based candidate selection, scoring and disk writes are not included; this figure must not be labeled an end-to-end recovery-scheduler benchmark. FLOPs are unmeasured.

Warm processing cost includes actual preprocessing, separator/postfilter and ASR, but excludes oracle candidate construction, scoring and disk writes; cold loads are separate CSV columns. It is not an end-to-end recovery-scheduler RTF. FLOPs are unmeasured. Mixture reconstruction SNR is only additive acoustic consistency, not SI-SDR or a hallucination check. Clean playback alignment and the target convention remain unverified, so SI-SDR/SDR are withheld.

## 3.1. Paper-setting and qualified algorithm sensitivity

Two additional complete400-step conditions run on all ten frozen segments: the four paper hyperparameters together, and a qualified AppendixC.2 reconstruction with separately normalized array/reference gradients. The latter follows prose for the IVA filter branch because Algorithm2 prints the reverse; uses i+1 for the second Heun score; skips terminal zero-noise division; removes the SNR gate and IVA amplitude normalization. Original FCP stabilizers remain. These explicit resolutions are not an assertion of exact paper-table reproduction. The same ASR checkpoint/settings and identical repeated raw transcripts were checked. Logs preserve the initial pandas binary-compatibility failure and its local environment repair.

| Condition | cpWER | ORC-WER | Warm RTF | New / lost phrases |
| --- | --- | --- | --- | --- |
| Raw channel0 | 74.56% | 26.32% | 0.388 | 0 / 0 |
| Released code | 108.33% | 106.14% | 8.313 | 0 / 5 |
| Paper parameters | 125.00% | 125.00% | 8.716 | 0 / 5 |
| Qualified C.2 | 72.37% | 71.49% | 9.534 | 0 / 3 |

![arraydps_recipe_sensitivity](../figures/arraydps_recipe_sensitivity.png)

ASR sensitivity on ten frozen LibriCSS development segments (20 utterances, one parent session). Top: paired per-segment errors, including the907.7% insertion-heavy outlier without clipping. Bottom: pooled word-error counts divided by total reference words, on a separate labeled scale. The original EMA prior and400steps are shared. Paper params changes four settings; qualified C.2 also changes guidance and explicitly resolves paper ambiguities. These are not original-benchmark reproductions. Raw transcripts match across runs. No independent-session confidence interval is available.

Three recipe rows are three conditions of one model. Their multiple simultaneous changes prevent single-factor causal attribution. The existing development outcomes were already observed; these sensitivity conditions were frozen before their own inference. One parent session still precludes a session-bootstrap interval. Per-case source resolutions and actual400first/399secondscore evaluations are retained. A later audit also identified clipping: released/four-parameter profiles retain coordinatewise gradient clipping at1 after computing the shared norm; C.2 does not clip. This additional difference is now documented without changing completed outputs.

Qualified C.2 cpWER72.37% is slightly below raw74.56%, while ORC-WER71.49% is above raw26.32%. It recovers zero new complete timed phrases. Consequently neither blanket degradation across every metric nor successful missed-speaker recovery is supported. The four-parameter profile includes a907.69% ASR outlier (118errors/13reference words); this actual outcome remains in pooled scores and figures. It is not adjudicated acoustic hallucination.

## 3.1.1. Controlled normalization follow-up

A further ten400-step runs isolate the guidance normalization expression relative to the four-parameter control: separate array/reference norms with the reference weight outside normalization. Original shared coordinatewise clipping attenuation,1e-6denominator, SNR/step gates, IVA scaling, filter switch, Heun indices and checkpoint remain unchanged. The unchanged clipping rule is evaluated on each condition's own trajectory, not numerically frozen gradients. This follow-up was motivated by observed development results; it is not held-out confirmation. Initial preflight rejection of clipping and the corrected configuration frozen before successful sampling are preserved.

control cpWER 125.00%, ORC-WER 125.00%, new/lost timed phrases 0/5, warm RTF 8.716; independent cpWER 134.21%, ORC-WER 134.21%, new/lost timed phrases 0/5, warm RTF 9.737. Paired cpWER improves/worsens/ties on 2/7/1 segments. Forty paired reference/condition records and both full ASR transcripts are saved separately from the expanded140-row recovery matrix.

![arraydps_guidance_ablation](../figures/arraydps_guidance_ablation.png)

Controlled normalization ablation on the same ten development segments (20 utterances; 228 words; one parent session). Top: pooled errors. Bottom: paired independent-minus-shared differences; negative values favor independent normalization. Both conditions use the four paper hyperparameters with the released sampler, original prior, 400 steps and one seed/trial. The intervention independently normalizes the array/reference gradients and applies the reference weight outside normalization. The original shared coordinatewise clipping attenuation, epsilon, SNR gate, IVA scaling, filter branch and Heun indices remain. This post-result development hypothesis is neither a held-out confirmation nor the full C.2 profile. All cases, including outliers, are retained; no one-session population interval is invented.

## 3.2. Full-session author spatial postprocessing component

The original author's WPE/guided-cACGMM component now processes 13 actual90s/45s windows spanning 603.794375s with7channels and8explicitly oracle speaker slots. Literal MATLAB postprocessing is independently verified through Octave on1/2/3-window fixtures and3,000adversarial forward/reverse frames; activity is bitwise equal and RTTM identical. The full session produces 55 scored per-utterance records. These are component execution/scorer evidence, not MCA performance or unknown-speaker discovery.

The author predecessor VAD uses a fraction-of-bins threshold, unlike MCA Eq.10 frequency-mean thresholding. Its45.008s concatenation, unaveraged final window, fixed-bin crop and single-window truncation are preserved and disclosed. No neural checkpoint is fabricated for this statistical pipeline: provenance uses hashes of executed source and posterior files. Details and scoped numeric diagnostics are in mca_author_full_vad/summary.json and docs/reproduction_extensions.md. A separate Eq.12–13 correction allows different spatial and NSD speaker counts because only the overlap decision is shared.

## 4. Failure characterization and spatial effectiveness

The common scorer supports session-global identity assignment, exact-zero speaker misses, separate paper recall<5% misses, utterance mapped-recall misses, overlap-concurrency deficits, confusion and separately nullable ASR errors. No full trained target-baseline diarizer output exists yet. The cited estimated SC initializer and estimated-prior statistical spatial predecessor each cover all60LibriCSS recordings. Later observations include controlled count intervention and2/4/7channel ablations; the earlier two-recording pilot is retained separately. These component results extend A but do not complete full Experiment A. The transcript records of the ArrayDPS pilot must not be relabeled as diarization misses.

![spatial_feature_diagnostic](../figures/spatial_feature_diagnostic.png)

Development-only, oracle-enrolled target-identity probe; this is not a trained-baseline ablation. Enrollment uses solo speech in the first half, and probes use at most two seconds of second-half utterances. Unknown speakers count as incorrect. Bars use seven channels except reference-channel magnitude. Error bars are 95% session-cluster bootstrap intervals (2,000 resamples); LibriCSS has one parent session, so its interval is not estimable. Features and classifier are defined in configs/spatial_probe.json.

The feature probe uses 803 real development utterances: 264 from LibriCSS and 539 from six NOTSOFAR sessions. First-half solo speech provides oracle identities; at most two seconds from each second-half utterance are classified by cosine nearest prototype. Magnitude, IPD, ILD and normalized pooled SCM are compared, with actual 1/2/4/7-channel subsets. This is a supplemental within-session probe, not a trained baseline ablation or test-set generalization result. Missing source-location labels prevent angular analyses; missing task-matched trained weights prevent learned SpatialNet ablations.

A further controlled probe executes the original PhaseCoder checkpoint on 3,886 real 250 ms snippets from six NOTSOFAR dev meetings. The exact official coordinate function supplies nominal ordered geometry, but retains a TODO; it is not claimed surveyed. All five comparators use identical retained samples. On 539 second-half utterances, PhaseCoder identity accuracy is 52.69% and IPD 56.96%; the paired session-bootstrap difference is -4.27 percentage points (95% interval -6.55 to -1.94; only 6 clusters). PhaseCoder succeeds on 21 cases missed by IPD, while IPD succeeds on 44 missed by PhaseCoder. This is a mean-pooled-embedding identity diagnostic with oracle enrollment, not original DOA accuracy.

![phasecoder_nominal_geometry_probe](../figures/phasecoder_nominal_geometry_probe.png)

Controlled spatial-feature diagnostic on 539 held-out-half utterances from 6 NOTSOFAR development sessions. All descriptors use identical seven-channel samples retained as complete 250 ms snippets (at most 2 s per utterance). PhaseCoder uses the unchanged official checkpoint and published nominal NOTSOFAR microphone coordinates; the source geometry retains an unresolved TODO. Its 256-dimensional snippet embeddings are mean-pooled and classified against first-half solo-speech speaker prototypes. Left: pooled accuracy and 95% session-bootstrap intervals (2000 replicates, 6 clusters). Right: paired session accuracies. This is an oracle-enrollment identity probe, not localization accuracy or a trained diarizer ablation. No source DOA is fabricated.

## 4.1. Frozen full-cohort spatial identity diagnostic

The original diagnostic settings were frozen before test inference and applied to every eligible NOTSOFAR meeting with a complete seven-channel device: dev36meetings/4,638probes and test129meetings/12,778probes. One device per meeting, identical retained samples across all five descriptors, unchanged checkpoint and classifier. Test meetings are disjoint from development; GT first-half solo enrollment is still supplied within each meeting. This is a cross-task identity diagnostic, not original localization or blind speaker discovery.

Test PhaseCoder 6711/12778 (52.52%), IPD 6799/12778 (53.21%). Paired difference -0.689 points, 95% meeting-cluster interval [-1.518, 0.180]. Phase-only 793, IPD-only 881, both 5918; oracle union 7592/12778 (59.41%). The test difference interval includes zero. The initial six-meeting dev gap therefore must not be presented as a confirmed test ranking.

![phasecoder_full_split_comparison](../figures/phasecoder_full_split_comparison.png)

Frozen-protocol identity diagnostic on every eligible NOTSOFAR development and test meeting, using one complete seven-channel device per meeting. No classifier or threshold was fitted to these test predictions. Each meeting still provides oracle first-half solo-speaker enrollment; this is not blind speaker discovery or original localization accuracy. All descriptors share the same retained 250 ms snippets and provisional official nominal geometry. Bars show pooled accuracy; whiskers are 95% meeting-cluster bootstrap intervals (2,000 replicates). Dashed lines mark the fraction of probes whose target identity has an enrollment prototype: the closed-set classifier cannot identify the rest. Test meetings are disjoint from development meetings. Counts, per-meeting results and supplemental enrolled-only scores are preserved.

![phasecoder_full_complementarity](../figures/phasecoder_full_complementarity.png)

Paired correctness of IPD and original PhaseCoder embeddings on the complete matched development/test cohorts. Left: both-correct, descriptor-unique and neither-correct outcomes; right: pooled accuracy difference with paired 95% meeting-cluster bootstrap intervals. The union is a GT-aware descriptor upper bound, not a deployable selector or separated-speech recovery oracle. Oracle enrollment and provisional nominal geometry apply to every result.

Enrollment exists for only 3038/4638 development and 9555/12778 test probes. The closed-set classifier cannot predict absent identities. Primary scores include those failures. Supplemental post-hoc stratification among already-enrolled test targets gives PhaseCoder 70.24% and IPD 71.16%; the predictions are unchanged. Overlap associations are reported both before and after this restriction. This is a diagnostic-design limitation, not proof that the pretrained model cannot discover speakers.

![phasecoder_full_overlap](../figures/phasecoder_full_overlap.png)

Identity error under the unchanged oracle-enrollment protocol, stratified by the original prespecified overlap bins. The exposure is overlap in the at-most-two-second candidate probe before discarding its final partial 250 ms snippet; exact sample support is saved. This is an association, not a causal effect or missed-speaker rate. All five descriptors use identical audio. Top: primary all-probe cohort. Bottom: supplemental post-hoc stratification restricted to targets with first-half enrollment; the underlying predictions are unchanged. Whiskers are 95% meeting-cluster bootstrap intervals; bin/meeting counts are in the source table. Lines guide the eye and do not fit a model.

## 5. Restricted recovery oracle, compute and damage diagnostic

The same ten frozen development segments were processed by a separate cACGMM–Souden-MVDR diagnostic at2/4 / 7-channels,30 actual runs. This is not MCA-DCF-DS. It uses GT activity initialization, 20 unconstrained EM iterations, Hann 1024/256, no WPE, frequency-tied mixture weights, eigenvalue floor 1e-6, reference channel 0. It has more oracle information than ArrayDPS, so the following within-task table is not a fair learned-model ranking. All conditions share the same pinned CPU-int8 ASR.

| Action | cpWER | ORC-WER | Warm RTF | New / lost timed phrases |
| --- | --- | --- | --- | --- |
| raw_channel_0 | 74.56% | 26.32% | 0.388 | 0 / 0 |
| arraydps_3ch | 108.33% | 106.14% | 8.313 | 0 / 5 |
| Oracle MVDR 2ch | 53.95% | 53.95% | 0.814 | 5 / 1 |
| Oracle MVDR 4ch | 7.46% | 7.46% | 0.887 | 10 / 1 |
| Oracle MVDR 7ch | 4.82% | 4.82% | 1.142 | 9 / 1 |

Success requires a complete normalized reference phrase in one ASR stream, with both endpoints within 0.5 s of GT. This tests timed transcription, not session speaker identity, and does not certify absence of inserted words/artifacts. Raw ASR satisfies 5/20 references; 15 are candidates under this proxy. 4-channel MVDR newly satisfies 10, 7-channel 9, 2-channel 5, ArrayDPS 0. The union and best fixed each recover 10: unrestricted per-utterance oracle gap 0. One phrase is unique to 4 channels. Previously correct phrase losses are 1/1/1/5 for2/4 / 7-channels/ArrayDPS.

![recovery_pilot_success_matrix](../figures/recovery_pilot_success_matrix.png)

Measured timed lexical success for 20 reference utterances in ten prespecified LibriCSS development segments. A full normalized reference phrase must occur in an ASR stream with both endpoints within 0.5 s of the reference. This is a transcription proxy, not session speaker detection. All separator actions use oracle boundaries/count; MVDR additionally uses GT activity to initialize cACGMM. Blue cells do not certify absence of extra words or acoustic artifacts. One independent parent session; no population confidence interval.

![recovery_pilot_complementarity](../figures/recovery_pilot_complementarity.png)

Unique and shared timed lexical recoveries among the measured actions, relative to raw-channel ASR. The union is an analysis-only per-utterance upper bound and may require more than one action on a segment. MVDR uses additional oracle activity; bars are not a fair ranking of learned systems. Counts come from 20 utterances in one independent parent session.

Costs are measured per whole two-utterance segment, never charged twice for its two references. Fixed prefixes, fixed full-channel, one seeded random policy, raw-ASR-confidence order and raw-channel inverse-spectral-flatness selection are compared with exact multiple-choice integer-program oracles. Each budget uses at most one action per segment; a second exact solve minimizes cost among maximum-gain solutions. A fixed-action oracle schedule selects segments with GT while holding one processing action fixed, isolating trigger selection from action adaptation.

At 30 s additional warm-processing budget: best fixed prefix recovers 4/15 candidates, fixed-action oracle scheduling 9/15, dynamic oracle 10/15. The no-phrase-damage oracle also obtains 10/15. At 40 s the fixed-action oracle already matches 10/15. Thus most of this restricted gap is attributable to which segments are processed, not changing models. The random curve is one seed, not an expectation or uncertainty estimate. These exploratory development policy definitions were revised before any held-out test use; revision history is in configs/recovery_pilot_analysis.json.

![recovery_pilot_compute_damage](../figures/recovery_pilot_compute_damage.png)

Exploratory development budget and damage analysis. Left: the exact multiple-choice integer-program oracle chooses at most one measured action per two-utterance segment; model selection for the best fixed curve is post hoc. The fixed-action oracle schedule also selects segments with GT, separating the value of selective reprocessing from changing actions. Action costs include separation and ASR, with measured channel-quality overhead charged to its policy. Baseline ASR is shared and reported separately; realistic candidate detection is unavailable, so this is not end-to-end scheduler latency. Right: newly satisfied versus lost timed-phrase criteria, not verified acoustic false recovery. Only budgets up to 120 s are displayed; full data retain larger budgets. One independent parent session.

Action costs include preprocessing/separation and ASR; measured quality-feature overhead is charged to that policy. Shared baseline ASR takes 21.370 s and is reported separately. Candidate construction uses GT segments; realistic detection, cold starts, output I/O and scoring are excluded. These are restricted warm-processing curves, not end-to-end scheduler latency or FLOP comparisons. One independent parent session prevents a session-bootstrap confidence interval. Acoustic hallucination/artifact labels, calibrated confidence and full speaker-level C–E remain unavailable. 100 per-utterance/action records retain GT conditions, actual hypotheses, costs, nullable unmeasured fields and the exact proxy definition.

![arraydps_qualitative_case](../figures/arraydps_qualitative_case.png)

A measured unfavorable case, selected by largest ORC-WER increase among the fixed ten-case cohort. Panels show raw waveform, raw STFT magnitude (dB relative to the segment peak), GT utterance intervals and actual ArrayDPS-output ASR intervals. Output stream numbers are not inferred session speaker IDs, and ASR intervals are not diarization predictions. Text and word confidence remain in asr.json. This panel alone does not establish an acoustic hallucination.

## 5.1. Expanded recipe action analysis

The separate expanded pilot contains 140 reference/action records. Among 15 raw timed-phrase failures, the action union recovers 10, best fixed 10, unrestricted gap 0. Oracle MVDR retains extra GT activity; its rows cannot establish a fair model ranking. Costs are charged once per segment, including shared audio read for each MVDR action, without double-counting its ASR.

![recipe_recovery_success_matrix](../figures/recipe_recovery_success_matrix.png)

Expanded development-only timed-phrase success matrix. Correct means the full normalized GT phrase appears in one ASR stream with both endpoints within 0.5 seconds. Three rows are recipes of the same ArrayDPS model, not distinct baseline architectures. Oracle MVDR2/4/7 additionally uses GT activity and is not a fair trained-model ranking. Speaker discovery, session identity, acoustic hallucinations and generalization are not evaluated.

![recipe_recovery_compute_damage](../figures/recipe_recovery_compute_damage.png)

Restricted oracle analysis after adding two ArrayDPS recipe conditions to the existing actions. Every action costs one complete two-utterance segment, including measured preprocessing/separation and CPU ASR. Fixed-prefix envelopes and fixed-action oracle triggers distinguish processing selection from action choice. The dynamic oracle is an exact multiple-choice budget optimization with a second minimum-cost solve. Curves display budgets up to80s; the CSV retains all budgets. Shared raw ASR, realistic candidate detection, cold loads and scoring are outside the additional cost. This is not a deployable scheduler or acoustic-artifact risk estimate.

![recipe_policy_comparison](../figures/recipe_policy_comparison.png)

Six restricted policy comparisons on actual measured actions. Full-channel/confidence use the fixed seven-channel oracle MVDR action. Channel quality chooses among2/4/7-channel MVDR using raw inverse spectral flatness and charges its measured feature overhead. Random chooses a random order and one action per segment, using50prespecified seeds; shading is the5th–95th percentile across those policy seeds, NOT a population confidence interval. The best fixed prefix is post-hoc and the dynamic oracle uses GT. Each condition shares the same raw ASR cost, reported separately. Oracle candidate segmentation and activity prevent deployment or seven-model claims.

Random scheduling now uses50prespecified seeds, keeping the same action/order within each seed across budgets. The displayed5th–95th percentile measures policy randomness on this fixed sample, not population uncertainty. Fixed full-channel, confidence, channel-quality and oracle comparisons use the same measured action costs; channel-quality overhead and shared baseline ASR are recorded. Real candidate detection, full latency and acoustic-artifact adjudication remain absent.

## Estimated initial diarization: complete LibriCSS component evaluation

Research question: which speakers and utterances does the actual estimated-initialization component miss? Experimental setup: the archived ESPnet LibriCSS recipe referenced by DCF-DS, its specified Kaldi model 0012, original WebRTC VAD and NME clustering. All 6 development and 54 test recordings run on original channel 0 without reference activity or a supplied count. The selected archived commit is pinned; the paper did not identify its historical commit. This is the predecessor initializer, not full MCA-DCF-DS. Its settings were unchanged before test inference; earlier independent project experiments had already exposed these recordings.

Quantitative evidence: 4,479 test utterances and 432 speaker-recording instances across nine parent sessions. Pooled DER 18.63%,95% parent-bootstrap interval[17.40%,20.10%]; MI 13.30%,FA 1.29%,CF 4.04%. Count MAE0.352,exact35/54; inferred 7/8/9 speakers in 9/35/10 recordings. Exact-zero and recall <5% speaker misses both 9; utterance misses 301. CPU wall time325.705s including cache/process startup,RTF0.00995. All 60 real outputs independently agree with NIST speaker-time scoring within0.01s native printing precision.

All 9 missed speaker instances have less than 60 s speech:2/20 below 30 s and 7/119 at 30–60 s, versus 0/293 at 60 s or longer. Utterance misses occur in80/289 below 2 s (27.68%) and28/1425 at 5–10 s (1.96%). These durations describe the actual cohort; they are not learned decision thresholds. Supporting data: sc_initializer_sessions.csv,sc_initializer_duration_misses.csv,5,023complete dev/testutterance records,initial_clustering_analysis/summary.json.

![sc_initializer_overlap_count](../figures/sc_initializer_overlap_count.png)

Estimated-prior x-vector/NME spectral-clustering initializer on all 54 LibriCSS test recordings, nine parent sessions. Left: zero-collar, overlap-including DER components; vertical intervals show 95% parent-session bootstrap intervals for total DER (2,000 resamples). Each released condition has nine recordings; 0L and 0S denote long- and short-silence zero-overlap conditions. Right: inferred counts; every reference recording has eight speakers, so this corpus cannot establish degradation with increasing true speaker count. No reference activity or speaker count is supplied to inference. These are precursor component results, not trained MCA-DCF-DS results.

![sc_initializer_duration_misses](../figures/sc_initializer_duration_misses.png)

Failure distributions for the estimated-prior SC initializer on all LibriCSS test recordings. Speaker and utterance misses use mapped activity recall below 5%; exact-zero speaker misses are separately retained in the summary. Speaker speech duration is measured within each recording. Nonempty bins show sample counts and 95% bootstrap intervals resampling the nine parent sessions, not individual utterances. Blank bins are unobserved, not zero-error estimates. Single-output SC cannot represent simultaneous speech. Duration and overlap associations do not establish causation or failures of the full MCA system.

Interpretation / insufficiency: the cited single-track initializer has observed low-activity misses and cannot represent overlap by construction. Supplying only its discovered global IDs to later components cannot introduce a completely absent identity. Implication for system design: separately evaluate new-identity discovery and recovery of omitted utterances from already enrolled identities; a count estimate alone does not establish complete coverage. Limitations / alternatives: nine test parents, one model component,noncausal duration association,possible embedding/VAD/overlap confounding. All true counts are 8, so no true-count scaling claim is possible. These results do not establish that trained MCA,BeyondDER or SpatialNet fail similarly.

## Estimated-prior spatial refinement and measured recovery risk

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

## Estimated NSD and MCA adaptation-prior equations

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

## ArrayDPS fixed-five-sample and maximum-likelihood evaluation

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

## 6. Validation and reproducibility

Executed unit-test result: 212 passed, 1 warning in 5.12s. Tests cover interval scoring/matching, channel/sample preservation, nonzero phase signs, SCM symmetry, GCC delay, stable gated loss and gradients, literal KD, undefined reduction domains, known recovery-oracle optimum and RAISE routing fixtures. Official trained PhaseCoder forward and full ArrayDPS inference are separate integration evidence. An independent check also passed 32 synthetic fixture/configuration comparisons against dscore JER and NIST md-eval DER/MI/FA/CF, including nonzero collars and overlap exclusion. This limited parity check does not validate every benchmark condition. Original seven-paper training and original-task full held-out benchmarks remain unvalidated; the separate full-cohort identity diagnostic has been evaluated.

Commands are in docs/commands.md, with actual model invocations preserved per ArrayDPS case. Environment installation traces, failed attempts, checkpoint hashes and source commits are retained. PDF/SVG figures and 600 dpi PNGs have English captions and source CSV/NPZ data. All 60 catalogued reference figures and all 144 pages of nine source PDFs were visually reviewed via contact sheets; the ledger discloses that resolution. Native-resolution inspection of every embedded figure is not claimed.

## 7. Limitations and concrete completion requirements

Still required: original EEND training; exact trained MC/independent RTM configuration and original teacher/adaptation/KD training; complete PATSE training on the original supervision; completed task-matched SpatialNet training; verified PhaseCoder physical label/amplitude contract and benchmark protocol; full RAISE routing/extraction evaluation and original prompts (gated weight access is now authorized). Original paper scores remain unreproduced; measured-coordinate LOCATA has now run under explicitly qualified settings, and frozen cross-task PhaseCoder test predictions remain separate. These are substantive missing requirements, not a completed reproduction. Source searches, newly located training data and exact remaining assets are documented in docs/asset_search.md and each baseline specification.
