# ArrayDPS — official pretrained sampling and local pilot

[2026-11-22 공개 자료, 실제 감독 학습, 동일 음원의 복구·화자 ID 검증 및 실행 명령](../measured_recovery_followup.md)

Sources: [PMLR paper](https://proceedings.mlr.press/v267/xu25f.html), [official source](https://github.com/ArrayDPS/ArrayDPS), commit `750ac2b7c75458f4ca5bad203dafda528f575e55`. This directory executes the official anechoic diffusion prior, blind FCP estimation, IVA initialization and iterative posterior sampler. The original SMS-WSJ/Spatialized-WSJ metrics have not been reproduced; local outputs are a separately labeled LibriCSS development pilot.

## Signal model and code correspondence

| Paper mechanism | Official implementation | Executed |
|---|---|---|
| Speech diffusion prior / denoised estimate | `src/models/unet_wav.py:UNet1d`, `src/sde.py:VE_Sde_Elucidating` | Published EMA prior, strict state load |
| Source-to-array unknown convolution | `src/FCP.py:FCP_V1`, `FCP_torch_2` | Blind least-squares convolutive prediction |
| Lagged STFT regression matrix | `build_y_tilde_t`, `FCP_filter` | Original operations and regularization |
| Likelihood approximation via fitted transfer filters | `Sampler.get_score_rec_guidance` | Original differentiated reconstruction guidance |
| Reference-channel constraint | `get_score_rec_guidance`, ref loss parameters | Enabled with published code settings |
| IVA initialization | `Sampler.iva_initialize` | Upstream TorchIVA path |
| Iterative posterior updates / Alg. 1 | `Sampler.separate`, `get_score`, `predict` | Full 400 steps; no reduced-step substitute |
| Source-image reconstruction | `sampler.spatialization` | Virtual sources and reference-mic source images both saved |
| Sec.4.2 five-sample mean/SD and mixture-ML | `selection.mixture_snr`, `select_maximum_likelihood`, `experiments.arraydps_five_trial_*` | Five fixed samples per case, original reference-channel FCP SNR, GT-free selection before ASR; SDR A-Max remains unavailable |

Input [1,C,L] is resampled jointly along time to 8 kHz and padded to the next power of two as in upstream execution. Source count is an explicit argument and its provenance is mandatory. The local pilot uses C=3, S=2 with oracle source count and oracle segment boundaries. These conditions simplify the continuous-input problem and must appear in every comparison.

## Exact recipe and compatibility changes

400 second-order sampling steps; xi=2, sigma_data=.057, sigma_min=1e-4, sigma_max=.8, rho=10, S_churn=5. FCP FFT512, sqrt-Hann, regularization .002, 13 past-frame setting, future0, epsilon .001. Warm IVA initialization enabled and rescaled; warm sigma .057; initialized filters for100 steps; reference guidance weight .3 with SNR threshold20 and maximum step200. Initial pilot: seed 2026, one trial, RTX5080. The fixed-five-sample extension below adds seeds 2027–2030.

There are several consequential paper/code differences. Appendix C.3 states sigma_min=1e-6, S_churn=30, hop64 and reference weight1.3. The effective released driver uses CLI-default sigma_min=1e-4 and YAML S_churn=5 (the parsed --schurn option is never applied), hop128 and reference weight.3. The corrected adapter version2 matches the actual released driver. `--recipe paper_hyperparameter_ablation` changes these four hyperparameters, but does not claim to implement every Algorithm2 equation; its execution is now recorded separately under `arraydps_paper_parameters`. Shared guidance scaling, numerical stabilization and tap nomenclature also require review before exact paper-table reproduction. Upstream separates virtual sources with padded length but removes padding BEFORE the final FCP fit; version2 follows that ordering.

The first cohort run combined the paper's sigma_min/Schurn with code hop/reference-weight and fit final FCP on padded signals. Its unfavorable ASR results are preserved under `results/metrics/arraydps_overlap/SUPERSEDED.json`; they are excluded from corrected-cohort conclusions. All ten cases were rerun, without outcome-based selection. The corrections were applied together, so before/after differences cannot be attributed to one parameter.

The upstream sampler imports `FCP_V2` that is absent and unused. The wrapper writes a hash-logged overlay removing only that import; numerical sampler/FCP code remains untouched. Parameter gradients are disabled because DPS requires input gradients, not accumulating optimizer gradients. The upstream script's ground-truth SDR-dependent retry condition is removed from the evaluation driver: trial count is fixed before inspecting references. This avoids evaluation leakage while departing from that script's stopping implementation.

## Checkpoint and measured output

Official anechoic prior is downloaded from the Box link in the upstream README: 3,244,189,881 bytes; SHA256 `34e10fb3f9e3ac08a15e996a260c8def03063f9f822b8536fe3eebee5af54d24`. All 434 EMA tensors are loaded with the original model key order and strict shape/key checks. The source checkpoint contains training state; no fine-tuning was performed.

The ten-case cohort consists of all selected LibriCSS development connected overlap components containing exactly two complete utterances from distinct speakers and duration 2–7.5 s. The fixed list is `configs/arraydps_overlap_candidates.json`. The corrected outputs are under `results/metrics/arraydps_overlap_v2`. Each case preserves command, input references, waveform outputs, compatibility patch and CUDA-synchronized time/memory. The earlier four-second smoke pilot is stored separately and excluded from cohort statistics.

ASR compares channel0 with both reference-image outputs under the same Whisper-large-v3-turbo / CPU-int8 settings. This is an auxiliary controlled downstream measure, not the paper's original metric/backend. Whole-segment cpWER uses official MeetEval with documented text normalization; no tcpWER is invented from unavailable GT word timestamps. Runtime reports distinguish separator, ASR, load/cold-start and measured stages. Full 400-step registered operator counts, warm/cold timing scope and independent same-seed waveform comparisons are available in `results/metrics/native_compute`. The arithmetic of unregistered kernels and external libraries is unavailable. Mixture reconstruction SNR tests additive consistency only; it is not separation SI-SDR and does not prove the absence of artifacts or hallucinations.


Further implementation and parity details: [reproduction extensions](../reproduction_extensions.md).

## Fixed five-sample extension

All ten existing development cases now have five fixed seeds 2026–2030, with the preserved seed2026 outputs reused and 40 new 400-step runs. `tests/test_arraydps_selection.py` independently executes the upstream `FCP.calc_snr` body and checks literal numerical parity. Reference-channel score is 10 [log10(sum(x²)+1e-12)−log10(sum((x−sum(s))²)+1e-12)], matching the driver's reported mixture score. First argmax breaks ties. The selector accepts only these scores; it is committed before new ASR evaluation.

Within-mixture five-sample means/SDs averaged across mixtures (Sec.4.2 aggregation; both ddof=0 and ddof=1 retained), separate corpus-pooled seed statistics, and mixture-ML downstream cpWER/ORC-WER are reported in `results/metrics/arraydps_five_trials/summary.json`. This follows the paper's fixed-five-sample procedure while retaining effective released-code parameters. No GT-dependent stop/retry is used. A separate cpWER oracle uses evaluation labels and is explicitly not SDR-based A-Max. Both selectors require all five generations; measured sampling plus selected ASR excludes selector I/O, candidate detection, cold loads and evaluation of unselected outputs. Concurrent CPU/GPU work prevents an isolated timing claim. One parent session prevents population confidence intervals.

The released prior-training code is present under `vendor/arraydps/train.py`. The explicit 8 kHz attention config composes in the local compatibility environment. The native `Learner.train_step` implements EDM preconditioning, denoising MSE, optimizer and EMA updates. The released loader defaults to LibriTTS train-clean-100. The local evaluation restores the pretrained EMA. A fresh full prior fit was not run. [Native configuration and entry](../../baselines/arraydps/README.md)
