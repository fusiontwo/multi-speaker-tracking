# MCA Eq.14 synthesis and Eqs.15–16 optimizer execution

This extension closes the missing **sample-preserving waveform generator** and **executable KD training core**. It does not close original MCA reproduction. The source is [MCA §3.2](https://www.isca-archive.org/interspeech_2026/niu26b_interspeech.pdf) and the exact [cited JSALT scheduler](https://github.com/jsalt2020-asrdiar/jsalt2020_simulate/blob/master/tools/gen_mixspec_mtg.py). Both the original scheduler and the previously archived author modification remain distinct vendor directories.

| Paper component | Implementation | Actual verification | Remaining fidelity limit |
|---|---|---|---|
| Eqs.10–13 pseudo-labels | Existing `adaptation_full_cohort.py`, unchanged | Existing 60-recording outputs and hashes | SC-checkpoint branch is not verified independent RTM; alignment convention qualified |
| Single-speaker selection | `adaptation_data.candidates`, `sample_pool` | All 60 recordings; full segment ledgers | Exactly-one-active run and uniform ten-per-speaker fixed pool are explicit local choices; detailed paper policy absent |
| Eq.14 timing | Original `give_timing` | Every timing schedule replayed with saved seed | Original defaults are not established as MCA's overlap/silence distribution |
| Eq.14 multichannel sum | `adaptation_data.render` | All 25,026 complete waveforms rendered, independently re-summed and hashed; partial reads and saved FLOAT WAV equality tested | Replayed room recordings are pseudo-clean, not clean references |
| Eq.15 / Eq.16 update | `KDAdaptation.step` | Analytic literal-loss gradient and frozen BatchNorm tests; actual full NSD CUDA update on real estimated-prior input | Contract uses SC copies, not the missing specially trained teacher |
| Five-epoch loop | `KDAdaptation.fit` | Code with complete-corpus count guard and optimizer/RNG checkpoints | Full original five-epoch adaptation not executed; synthesis-to-native-feature training corpus and verified original teacher remain needed |

## Executed data and preservation

`configs/mca_adaptation_synthesis.json` was saved before synthesis. All six dev and 54 test recordings are kept separate. Every mixture draws only from one recording; no cross-session or cross-split mixture is made. The exact current Eq.13 output is preserved, including regions with multiple active spatial classes. The downstream selector excludes those ambiguous regions and does not bridge gaps or impose an undocumented minimum duration. Missing source identities are recorded, never filled with another voice or fake audio.

Ten actual candidate runs are sampled without replacement per estimated speaker. The selected pool is reused with different timing until four hours are reached; the final complete mixture is retained. This fixed-pool interpretation and shuffled ordering are disclosed local choices. Original JSALT `give_timing` defaults are overlap 0.3, silence probability 0.2, silence length 0.3–2 s, and no three-way overlap. The implementation is called without numerical changes. Integer offsets use the original mixer convention `int(sample_rate * offset)`.

Every channel uses identical source start/end samples and destination offsets. The entire mixture is added in float32, with no clipping, gain scaling, DC removal, quantization, resampling, new RIR or invented geometry. Each waveform is fully rendered, even though only the first waveform of each recording is retained as a FLOAT WAV. Original audio, source sample hashes, complete recipes and output array hashes make all remaining waveforms exactly reproducible through `render`; interval reads are bitwise equal to full-waveform slices. This is actual generation, not an estimate from recipe durations.

The 60 recordings yield **865,050.37225 s = 240.29177 h**, **25,026 mixtures**, **387,542,566,768 rendered float32 bytes**. These are repeated, derived inputs, not an additional 240 hours of independent speech. `scripts.validate_mca_synthesis` uses separate full-array overlap-add code to re-sum every mixture and verify every waveform hash. Its successful receipt is required before asserting validation completion.

## Quality evidence and interpretation

`candidate_quality.jsonl` retains every one of 112,473 candidate runs, its speaker/session, sample bounds, duration, sampled status and disjoint GT-audit times. GT is consulted only after synthesis and sampling; the initial SC session-global identity mapping is frozen. The five audit categories are correct-solo activity, target-present overlap, wrong identity, silence and outside UEM. Correct-solo activity does not certify acoustic purity or absence of reverberation/noise.

Test has 100,496 candidates and 4,320 sampled runs. Sampled median duration is **144 ms**. Only **54/433** estimated speaker slots have ten candidate runs of at least one second; one slot has none at all and is recorded as a shortage. Correct-solo sampled speaker-time is **89.734%**, with a nine-parent bootstrap 95% interval **88.433–90.865%**. Remaining time includes **8.773%** target-present overlap, **1.388%** wrong identity and **0.105%** silence. Duration distributions and all confidence intervals are retained with the figure source CSV. Dev has one parent, so an independent-parent confidence interval is not fabricated.

These observations apply to the qualified components and explicit segment policy. They do not establish failure of the original trained MCA system. Potential explanations include SC checkpoint provenance, spatial/NSD decision alignment, domain mismatch and an unknown original confidence/segmentation policy. Candidate continuity or independent verification is a **design hypothesis**, not proven novelty or an implemented Ours.

## Training core and actual optimizer contract

`KDAdaptation` accepts independently constructed original student/teacher networks. It rejects shared parameter storage, malformed dimensions and nonfinite/probability-invalid inputs. The teacher is detached, frozen and evaluated with fixed BatchNorm state. The student is trained using the paper's literal `w log(w/z)` term, without inserting a missing negative-class Bernoulli term. Adam uses 1e-5 and alpha is 0.005. `fit(epoch_batches, output, provenance)` defaults to five epochs, consumes every batch, checks the declared example count and saves model, optimizer and RNG states. Teacher-training, feature, corpus, checkpoint and split provenance are mandatory and do not themselves prove original authorship.

`experiments.mca_kd_contract` executes **one real development-window optimizer update**, using two separate strict 531-tensor original NSD loads. Teacher state is bitwise unchanged; student state changes. Full state hashes, input hashes, dimensions, gradients/losses, runtime and GPU allocation are retained. Its input is existing real Kaldi/author i-vector features; targets are explicit estimated initialization labels, not synthesized-clean truth. It does not train on the generated corpus. The resulting student is deliberately not exported or scored as a trained baseline.

## Commands

```bash
.venv/bin/python -m experiments.mca_adaptation_synthesis --split dev
.venv/bin/python -m experiments.mca_adaptation_synthesis --split test
.venv-gpu/bin/python -m experiments.mca_kd_contract
.venv-gpu/bin/python -m experiments.mca_synthesis_integration
.venv/bin/python -m experiments.mca_synthesis_analysis
.venv/bin/python -m scripts.validate_mca_synthesis
.venv/bin/python -m scripts.validate_mca_integration
.venv/bin/python -m pytest -q
```

Outputs reject overwriting inference directories; choose a new `--output` directory to rerun synthesis. Exact actual commands/return codes are in `results/logs/mca_adaptation_synthesis_*_receipt.json` and `mca_kd_contract_receipt.json`. The first replay validator stopped on an ancillary source-hash field in the candidate ledger; its log remains. The corrected validator checks that field separately and retains the same synthesis outputs. An initial whole-suite invocation in `.venv-gpu` lacked CPU-analysis dependencies; `.venv` is the documented complete unit-test environment and passes all 92 tests. These failed validation invocations are not hidden or counted as experiments.

## Generated-waveform integration check

`experiments.mca_synthesis_integration` connects the first actual 42.0378125 s seven-channel generated development waveform to native Kaldi FBANK/i-vector extraction and a full original NSD KD update. The resulting 4,202 FBANK frames and eight estimated speaker enrollments are real frontend outputs. The first 800-frame window uses the unchanged top-four selection and retains overlap in its targets while removing overlap from initialization. No fake embeddings or GT labels are used. In this waveform, the derived reference-channel PCM16 cache has **zero** quantization error because the summed original PCM16 values remain exactly representable. This is checked from saved samples, not assumed for arbitrary mixtures.

One generated-data update completes in 0.328 s with 2,390,776,320 bytes peak allocated GPU memory. The teacher stays bitwise fixed; the student changes. This second contract connects the stages, but does not run the entire 240-hour feature/training corpus or the original five-epoch experiment. Its teacher remains a separate SC copy used solely for software integration. The first attempt selected the CPU-only interpreter after extracting features; its partial output and log remain in `mca_synthesis_integration_cpu_attempt`. The same source completes under `.venv-gpu` after adding `kaldiio==2.18.1`. The updated GPU dependency inventory is preserved.

## Source reuse and integer-timing audit

`scripts.audit_synthesis_reuse` independently sweeps integer event boundaries for all 25,026 recipes and checks the saved concurrency ledgers. The selected source runs total only **1,108.132 s (18.469 min)** across the 60 recordings; their repeated timing arrangements produce the 240.292 h corpus. There are 448,493.512875 s with no active pseudo-label, 390,635.846 s with one, and 25,921.0039375 s with two. These are schedule-label counts, not acoustic silence estimates or GT counts in contaminated source segments.

The scheduler is configured with `allow_3fold_overlap=False`. Its original float-to-integer offset conversion nevertheless leaves **151 samples (9.4375 ms over the entire corpus)** with three simultaneous pseudo-labels. The source schedules and samples are preserved, not silently shifted to conceal that numerical edge case. Every exceeding interval is retained in `integer_timing_limit_cases.jsonl`; this explicit numerical difference is not a model performance failure or evidence of an intentionally three-speaker simulation policy. Reproduce the audit with `.venv/bin/python -m scripts.audit_synthesis_reuse`.
