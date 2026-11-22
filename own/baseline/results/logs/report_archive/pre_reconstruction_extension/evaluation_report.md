# Baseline Reproduction Audit and Evaluation Report

Snapshot: 20 November 2026. **Partial implementation and exploratory pilot, not completion of seven paper reproductions.** The deliverable contains actual code, logs, data manifests, formula tests and measured diagnostics. Missing trained systems and unexecuted A–E combinations are explicitly retained. No published paper score has been inserted as a locally measured result.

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

Counts describe the actual local release before UEM clipping. There are 90,922 scored GT utterance characteristic records. LibriCSS uses only 60 raw full arrays; thousands of overlapping crops are excluded. Its eight-channel clean stems are sources, not microphones. MCoRec is mono; its evaluation labels are missing. NOTSOFAR stacks seven mono files only according to devices.json, rejecting incomplete devices. WOLF retains separate mono files because synchronization, annotation and splits are unverified. Raw audio is unchanged.

LibriCSS parent session 0 is development and sessions 1–9 are test. NOTSOFAR and MCoRec retain local release splits. Multiple devices/mini-sessions are grouped by shared meeting/parent for leakage and uncertainty. DOA, distance, movement, SNR, RT60 and aligned clean reference information are not fabricated. See docs/datasets.md for exact adapters and limitations.

The published Lhotse v1.29.0 speaker-to-clean-stem map now matches all 60 local LibriCSS sessions. Every clean file is one second shorter than its raw array recording. In 192 development solo windows, raw-versus-clean correlation peaks vary from -88.56 to +8.38 ms. These are diagnostic estimates, not verified alignment labels. The stems are clean playback sources, not reference-microphone source images; naive sample-aligned SI-SDR/SDR is therefore withheld.

![dataset_characteristics](../figures/dataset_characteristics.png)

Empirical distributions of lexical utterance duration and overlap in the locally available development annotations. UEM governs scored overlap. These distributions describe annotation units, which differ across corpora; they are not speaker-miss measurements. All examples are real, and no model output is inferred.

## 2. Baseline reproduction results

| Baseline | Executed or implemented | Still required |
| --- | --- | --- |
| Beyond DER | Full EEND-TA/EDA architecture, trainer, loss/optimizer tests | Original pretrained weights/corpora and training; exact unreported details; trained evaluation |
| MCA-DCF-DS | SC NSD tensors, real Kaldi/i-vectors and oracle session diagnostic; MC backward; author WPE/cACGMM | Independent RTM NSD, exact MC config/weights; initial clustering, full SI-SSD/adaptation/KD |
| SpatialNet | Official architecture CPU/CUDA smoke | Task-matched trained checkpoint and original training |
| PATSE | Official TIGER weights executed; Conv2D MCFF and spatial/FiLM/loss components | Complete spatial encoder/one-target decoder specification, PATSE weights, DOA |
| PhaseCoder | Official JAX weights; frozen identity diagnostic on dev36/test129 meetings (4,638/12,778 probes) | Calibrated geometry and original localization reference labels |
| ArrayDPS | Official prior + 400-step real-audio inference | Original benchmark and continuous-input full-dataset evaluation |
| RAISE | Real Qwen DIRECT on original MMAR fixture; full backend adapters | Original prompts; gated generator/extractor weights, router API; full benchmarks |

Equation–code correspondence, architecture/tensor interfaces, training and inference requirements, cited predecessors, official-code differences and unresolved parameters are written individually in docs/specs/*.md. Baseline directories contain independent validation/inference instructions and machine-readable status.json. A component test is not an end-to-end trained baseline.

PhaseCoder restored 95 published checkpoint leaves and produced finite azimuth/distance/elevation/embedding arrays for an official-geometry synthetic 250 ms input. Shape: [1,33,129,8], output dimensions 38/13/18/256. Warm CPU model call: 5.36 ms. This is a checkpoint/shape test, with no localization accuracy claim. SpatialNet instantiated its official 1,191,092-parameter default architecture and passed CPU/CUDA finite-output tests; its random-weight timing is excluded from performance comparisons.

Beyond DER now contains full-size EEND-TA and EDA reconstruction networks, waveform frontend, split-checked fine-tuning loop, session decoder and top 10 validation-checkpoint averaging utility. CUDA forward/backward/optimizer tests cover both heads; a real 30 s MCoRec train excerpt also produces a finite update. These are software validation, not original pretraining, convergence or diarization accuracy. Frontend, padding, PIT domain and clip-norm choices remain explicit reconstruction differences.

The public single-channel DCF checkpoint was located on Hugging Face and 531 NSD tensors load strictly into the original NSD-MS2S source. The 7-channel MC separator passes forward/backward, but its inherited Conformer configuration is not verified as the target MC model. The author CHiME-8 refinement and JSALT synthesis repositories were also located. Author WPE+guided cACGMM executed on real 90 s / 7-channel audio with explicit GT initialization; posterior [9, 5628, 513] is finite/normalized. Independent CPU/GPU cACGMM parity differs by at most 4.36e-13; STFT reconstruction by 8.33e-17. This does not complete SI-SSD/reclustering/adaptation or establish MCA DER.

Native Kaldi5.5.1172 and the original NSD extractor now produce actual40-dimensional FBANK and100-dimensional i-vectors from MCoRec dev session_56 (377.6 s, four actual speakers). GT activity/identities explicitly condition this component test. The10ms NSD frontend yields37,758frames and399windows; zero-collar overlap-including DER42.155%, MI9.286%, FA23.449%, CF9.420%, JER44.371% are execution/scorer checks, not faithful MCA or independent RTM-NSD performance. The known count cannot support a speaker-counting claim. All utterance-level records retain oracle provenance.

A fidelity audit found two important distinctions: original NSD returns logits, so the adapter now applies sigmoid; independent NSD uses10ms FBANK, whereas public DCF separates on16ms frames after resizing external NSD masks. Its internal NSD branch is bypassed in released inference. The531 tensors from the SC checkpoint are not established as the separately trained RTM model. Prior16ms diagnostics are retained as unconfirmed frontend variants, not paper ablations. Source hashes, PCM16-cache quantization error, Kaldi commands and corrections are preserved.

Real Qwen2-Audio-7B-Instruct DIRECT inference ran on the first annotated original MMAR archive clip selected before inference. It answered incorrectly (C versus reference B); one fixture gives no dataset accuracy. Full RAISE backend adapters are implemented but unexecuted: official Stable Audio Open 1.0 and SAM-Audio-large weights returned 403 for the available account, and the GPT-4o-mini key is absent. Reconstructed prompts and RMS energy are disclosed differences. Full mode fails preflight rather than silently becoming DIRECT.

PATSE backbone validation now strictly loads all 838 published TIGER tensors and executes the original two-source mono network on real audio. It is not trained PATSE. Source inspection exposes a critical decoder constraint: simply changing the upstream source count to 1 makes its sum-to-one mask projection return the input mixture. The one-target decoder adaptation and spatial-attention details need author confirmation or explicitly qualified reconstruction.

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

## 4. Failure characterization and spatial effectiveness

The common scorer supports session-global identity assignment, exact-zero speaker misses, separate paper recall<5% misses, utterance mapped-recall misses, overlap-concurrency deficits, confusion and separately nullable ASR errors. No faithful trained target-baseline diarizer output exists yet; the oracle-conditioned SC component diagnostic does not establish full Experiment A. The transcript records of the ArrayDPS pilot must not be relabeled as diarization misses.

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

## 6. Validation and reproducibility

Executed unit-test result: 41 passed in 1.38s. Tests cover interval scoring/matching, channel/sample preservation, nonzero phase signs, SCM symmetry, GCC delay, stable gated loss and gradients, literal KD, undefined reduction domains, known recovery-oracle optimum and RAISE routing fixtures. Official trained PhaseCoder forward and full ArrayDPS inference are separate integration evidence. An independent check also passed 32 synthetic fixture/configuration comparisons against dscore JER and NIST md-eval DER/MI/FA/CF, including nonzero collars and overlap exclusion. This limited parity check does not validate every benchmark condition. Original seven-paper training and original-task full held-out benchmarks remain unvalidated; the separate full-cohort identity diagnostic has been evaluated.

Commands are in docs/commands.md, with actual model invocations preserved per ArrayDPS case. Environment installation traces, failed attempts, checkpoint hashes and source commits are retained. PDF/SVG figures and 600 dpi PNGs have English captions and source CSV/NPZ data. All 60 catalogued reference figures and all 144 pages of nine source PDFs were visually reviewed via contact sheets; the ledger discloses that resolution. Native-resolution inspection of every embedded figure is not claimed.

## 7. Limitations and concrete completion requirements

Still required: original EEND training; exact trained MC configuration, local NSD initialization and full SI-SSD/adaptation/KD integration; complete PATSE spatial/target decoder; task-matched SpatialNet weights; calibrated localization references; approved RAISE backend access and original prompts. Original-task full held-out benchmarks remain unexecuted; frozen cross-task PhaseCoder test predictions are separately reported. These are substantive missing requirements, not a completed reproduction. Source searches, newly located training data and exact remaining assets are documented in docs/asset_search.md and each baseline specification.
