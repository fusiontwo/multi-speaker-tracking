# Additional numerical reconstruction and validation

## ArrayDPS: qualified Appendix C.2 profile

`baselines/arraydps/paper_sampler.py` is a separate profile on the original denoiser, IVA and differentiable FCP. Choices are frozen before inference in `configs/arraydps_paper_c2_comparison.json`. These resolve contradictory paper statements explicitly; the profile must not be called an exact author implementation. The existing four-parameter ablation is also executed separately, with the same ten development cases, one trial, seed2026 and400steps. Completion is established by actual run artifacts and `results/metrics/arraydps_recipe_comparison/summary.json`.

| Equation / algorithm | Code | Decision / residual difference |
|---|---|---|
| Eqs.57/58 | `normalized_guidance`, `get_score_rec_guidance` | Normalize array and reference gradients independently; released code normalizes their weighted sum and uses an SNR gate |
| Eq.56 | `separate` | Schurn/N=30/400, inclusive[0,50]; original helper divides by401 schedule entries |
| Algorithm1 line8 | Original IVA output as Gaussian mean | No extra std-to.057 normalization |
| Algorithm2 lines9–14 | `paper_flags` | Follow AppendixC.2 prose: IVA for zero-based i<=100; printed pseudocode reverses this branch |
| Algorithm2 lines17–19 | `paper_flags` | Reference guidance for i<=200; no SNR gate |
| Algorithm1 line20 | Second Heun score uses i+1 | Released code uses i for both scores |
| Algorithm1 line19 | Skip second correction when sigma[i+1]=0 | Printed sigma[i]!=0 would divide by zero at the terminal step |
| Eq.55 | Original schedule | sigma[N-1]=1e-6,sigma[N]=0; AppendixC.3's sigma[N]=tau_min conflicts |
| FCP Eq.13/14 | Original FCP retained |13total taps=current+12past; ridge.002 and extra inverse-power1e-6 floor are not fully specified in paper |

Eq.14 uses additive channel-mean power plus epsilon times its maximum, not a maximum-floor operation. Normalized zero gradients are extended to zero guidance; the equation is undefined there. The first denoiser uses the actual churned noise level, following EDM and the official code, while Algorithm2 only writes sigma_i. Analytic-gradient tests check independent array/reference derivatives using a linear denoiser and distinct microphone transfers. Multiple settings change together, so paired differences cannot identify one causal mechanism. There is no GT-based retry. Per-case `paper_resolutions.json` and score-call counts preserve the actual profile. Original outputs remain unchanged.

**Post-run source-audit correction:** the released YAML also sets `inference.max_thresh_grads: 1`. The released and four-parameter profiles compute a shared gradient norm before coordinatewise clipping at ±1; the qualified C.2 source does not clip. This is an additional difference, not an isolated normalization comparison. The frozen C.2 source and original per-case resolution files are retained unchanged; this note supplements their incomplete difference list. In the measured ten-case comparison, C.2 cpWER is72.37% versus raw74.56%, but ORC-WER is71.49% versus raw26.32%. Therefore it is incorrect to claim that every tested profile worsens raw cpWER or that the slight cpWER advantage establishes lexical recovery.

## ArrayDPS: controlled normalization follow-up

`guidance_ablation.py` inherits the original sampler and changes only the guidance normalization expression relative to the four-parameter control. With array gradient a, reference gradient b, reference weight λ, source length T, and noise σ, define `S(g)=ξ*g/(||g||*σ/sqrt(T)+1e-6)`. The control guidance is `S(a+λb)*A`, where `A=min(1,1/abs(a+λb))` elementwise implements its existing clipping. Treatment is `(S(a)+λ*S(b))*A`, with the same clipping rule. Inactive reference guidance gives `S(a)*A` in both. A test executes the literal upstream score method and checks this no-reference parity with clipped and unclipped coordinates.

SNR/step gates, Heun indices, filter switch, IVA amplitude scaling, schedule, original FCP and denoiser remain unchanged. The unchanged clipping *rule* is evaluated on each trajectory's gradients; it does not freeze numeric gradients across different trajectories. This controlled software intervention is not a full physical causal explanation and is not the qualified C.2 profile. Configuration revision2 was frozen before any successful sampling; revision1 aborted during preflight because clipping was enabled. Both initial failure and correction are retained. Analysis is separate from the earlier140-row matrix: `experiments.arraydps_guidance_analysis`, `arraydps_guidance_comparison/summary.json`, and `guidance_timed_phrase_records.jsonl`. The hypothesis was chosen after the earlier development results, so it is not held-out confirmation.

## MCA predecessor: literal author MATLAB postprocessor

`baselines/mca_dcf_ds/author_vad.py` ports the original CHiME-8 predecessor MATLAB path. GNU Octave9.4 executes the original numerical source; only driver paths, session selection and diagnostic output are adapted in a hash-logged overlay. One-, two- and three-window fixtures have bitwise-identical activity and identical two-decimal RTTM. Another3,000forward/reverse adversarial frame checks cover exact0.2threshold and low-band boundaries. Source hashes and results are in `results/logs/author_vad_parity/summary.json`; the Octave environment has an explicit package lock.

The author Python port is not used as ground truth: it uses threshold.15 instead of MATLAB/paper.2 and an `else` transition where MATLAB uses a second independent `if`. MATLAB round(62.5)=63 is explicitly preserved. The literal profile retains the200-bin crop with NFFT400 VAD indices, equality-based preceding-frame deletion, six-frame onset and20-frame stop history, forward/reverse OR, persistent per-window states, and minimum100ms/expansion20ms/merge100ms conversion.

This predecessor postprocessor is **not MCA Eq.10–11**: it thresholds the fraction of frequency bins exceeding.2, instead of thresholding their mean posterior. Its2813-frame concatenation advances45.008s, the final window is not overlap averaged, and a one-window input emits only the first2813frames. These source behaviors are retained and parity-tested rather than silently corrected. A known empty-output indexing case in `vad2point.m` raises explicitly. No microphone coordinates, DOA or speaker IDs are synthesized.

The whole-session component validation uses the first LibriCSS development session: actual7channels, complete603.794375s and explicitly GT-conditioned8speaker priors. This is not an independently initialized SI-SSD/MCA benchmark. Paths: `results/metrics/mca_author_full_spatial` and `mca_author_full_vad`; the latter retains per-utterance records and source-hash provenance instead of an invented neural checkpoint.

A formula correction changes `clean_spatial_prior`: Eq.12 reduces NSD activity to one overlap indicator, so Eq.13 needs matching time dimensions, not equal spatial/NSD speaker counts or speaker-ID correspondence. An8spatial/4NSD fixture verifies this and invariance to NSD speaker permutation. Data simulation, adaptation training and knowledge-distilled weights remain unvalidated.

## Further public-source search

Exact-name/title searches were repeated on20November2026. NBSS [issue43](https://github.com/Audio-WestlakeU/NBSS/issues/43) requests trained weights; its sole retrieved comment is another request. The official [RealMAN speech-enhancement directory](https://github.com/Audio-WestlakeU/RealMAN/tree/main/baselines/SE) supplies SpatialNetTiny training/testing code with placeholder checkpoint paths; no checkpoint appeared in the inspected recursive tree. The HF search returned an unrelated third-party named model, which was not substituted. Responses and README are archived in `docs/sources/asset_search` as `nbss_issue43_comments.json`, `realman_tree.json`, `realman_se_readme.txt`, and `spatialnet_hf_search.json`. This bounds the checked evidence without proving global nonavailability.
