# Full LibriCSS NSD component and adaptation-prior audit

All 6 development and 54 test recordings ran through the unchanged qualified NSD session adapter. There are **35,959 actual neural windows**, 5,023 fixed-ID utterance records, 52 descriptive failure-stratum rows, 120 candidate-prior quality rows and 60 additional independent NIST comparisons. Original prior two-development-recording frontend, probabilities, stitched outputs and Eq10–13 priors reproduce bit-for-bit.

This is the **NSD branch in the released SC DCF-DS checkpoint**, not verified independently trained RTM or MC/MCA weights. The four-slot session adapter combines documented author components and retains its already declared differences. No GT count, activity or identity is passed to inference. Correct words, acoustic artifacts, full SI-SSD, adaptation training and KD are not claimed.

## Measured outcomes

On test, DER changes 18.628% → 26.230%. The paired change is +7.602 percentage points, with a 95% nine-parent interval [+7.096, +8.082]. Initial <5% activity coverage reaches ≥50% for 0/301 missed utterances; 8 previously ≥50%-covered utterances fall below 50%. Fixed-ID exact speaker misses change 9 → 9. False-alarm speaker-time changes 435.576 → 3613.265 s. Aggregate DER rematches identities; recovery/damage uses the original session mapping unchanged.

The 301×4 success matrix combines three subsets of one statistical spatial predecessor and the qualified neural component. Its GT-aware per-utterance union recovers 150; the observed best fixed action (channel7) recovers 150, gap 0. This ignores cost and harm elsewhere. It is neither a deployable selector nor evidence about four complete models.

## Mechanism and data-quality audits

Of 299 remaining test utterance misses, 95 have no initial mapped identity, 160 have zero selected-window support, and 44 remain missed despite selected support. The 255/299 structural cases distinguish absent decisions from rejected neural posteriors. They do not establish the acoustic cause of the remaining errors.

Every utterance records whether the initial mapped identity exists, the fraction covered by selected NSD windows, and whether a remaining miss occurs without selected support or despite that support. Structurally gated zeros are not mislabeled as neural acoustic decisions. Descriptive strata cover utterance duration, speaker total speaking time, overlap, concurrency, insertion and reappearance; all parent groups enter the bootstrap pool, including zero-denominator groups, and undefined draws are disclosed. These are descriptive component attributions, not unique causal acoustic explanations.

`experiments/adaptation_full_cohort.py` consumes the **actual frequency means saved during original float64 cACGMM inference**. It excludes the noise class and uses the existing exact-sample decision partition, 0.2 spatial threshold and 0.5 NSD threshold. No TF posterior is reconstructed. `experiments/adaptation_full_analysis.py` audits correct solo / target-present overlap / wrong identity / silence with fixed initial IDs. These candidates are not clean audio; full synthesis, adaptation and KD remain unexecuted. Detailed metrics and bootstrap intervals are in `results/metrics/adaptation_full_cohort/summary.json`.

## Execution, verification and cost limits

Exact per-recording commands, source hashes, frozen cohort/threshold locks, real training-bank padding IDs, checkpoint hash, raw probabilities, selected-slot coverage, stitched outputs and timings are retained under `results/metrics/nsd_full_cohort`. The checkpoint SHA256 is `1036bca55b9737f41eed52fc7e4292a805798027e13af45119f920e249ea4091`.

The original test batches 18:27 and 35:40 received SIGTERM (exit 143) after completing indices 18–24 and 35–38. Incomplete outputs 25 and 39 were preserved under `interrupted/`, then reexecuted unchanged; the final batches use at most three recordings. The sender/cause is not established. Successful timings exclude the unmeasured interrupted attempts, previous SC, ASR and scoring; they are not failure-inclusive end-to-end latency. Test successful additional wall time is 1839.276 s; maximum PyTorch allocation is 0.549 GiB, not device-wide peak memory. The inspection/analysis ran interactively on the same host, so these are execution costs, not a dedicated comparative microbenchmark.

`scripts.validate_nsd_full_cohort` independently replays every original neural overlap aggregation and every candidate-prior overlap gate, verifies hashes and frozen sources, and checks NIST parity. It also checks the selected actions, costs, gains and damage of 132 non-random and 550 random measured-budget outcomes. Figures are `nsd_full_failure_and_damage`, `nsd_spatial_recovery_complementarity`, `adaptation_full_prior_quality`, `nsd_spatial_compute_recovery` and `nsd_spatial_pareto_damage`, each with vector PDF/SVG, 600 DPI PNG, source CSV and English caption. Run commands are in `docs/commands.md` and per-recording logs. Original failed/interrupted logs remain preserved.
