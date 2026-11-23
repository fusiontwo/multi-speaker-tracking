# Missing speaker discovery and public ID commitment

[한국어 연구 보고서](research_feasibility_report.md) · [Printable PDF](research_feasibility_report.pdf) · [Six figures and captions](figures/captions.md) · [Policy comparison JSON](policy_comparison.json) · [SHA-256 inventory](SHA256SUMS)

This directory contains an executable research experiment. The original baseline model code and weights are outside this directory. The source and research-direction audits predate this study in commits `900789627` and `1d07e6a41`. The only model parameters on the primary audio path are the frozen Kaldi x-vector network and its released projection. The optional sparse GPU verifier uses the audited 10,000-update SpatialNet. The comparison on the previous 18 meetings reads the frozen local MCA branch's offline activity. All model and binary hashes are in [environment and weights](environment_and_weights.json).

## Population and evaluation

| Analysis | Unit and population | Where to inspect |
|---|---|---|
| Main candidate and identity tests | 36 official development meetings (23 fit in 3 rooms, 13 calibration in 2 rooms). Official evaluation contains 111 extension meetings in 9 rooms and the previous 18, scored separately. | [Cohort](audio_cohort.json), [historical exposure](exposure.json), [design lock](design_lock.json) |
| Three-way actions and evidence | All policies share candidate timestamps and waveforms except the explicitly mono-only reference. The anonymous registry starts empty. Primary rates are micro-averages over the 111 meetings. | [Policy and denominator table](test_summary.csv), [births](test_births.csv.gz), [speaker latencies](test_people.csv.gz), [room/meeting bootstrap](test_paired_intervals.csv) |
| Matched identity discrimination | Same anonymous gallery from the past, frozen per 30-second panel, identical queries. Voice, space and combined scored before reference attribution. | [Three-way counts](test_shared_confusion.csv), [within-panel controls](test_gallery_controls.csv), [paired uncertainty](test_shared_paired_intervals.csv) |
| Verification | Fixed and uncertainty-based scheduling over the same provisional inventory. Actual disjoint-array reads, optional extra voice query, optional frozen separator, matched-work pair replay and evaluation-only oracle. | [Timing and accuracy](test_verification_frontier.csv), [same physical work](test_equal_cost_intervals.csv), [GPU](test_separator_metrics_summary.csv), [oracle ceiling](test_gate_oracle_bound.csv.gz) |
| Physical controls | Two non-repeated sets of recorded singleton seconds in the same room. Known additive source-image contributions, three input level ratios, stationary/rotated return, 31 s gap. | [Scene source indices](test_controlled_scenes.json), [per-scene outcomes](test_controlled_metrics.csv.gz), [ownership sensitivity](test_witness_sensitivity.csv.gz) |
| Additional feasible actions | Whole-meeting NSD comparison on the 18 previous meetings, matched dev risk targets, paid two-view reidentification, causal primary-preserving policies. The latter also transfers to all 72 existing NOTSOFAR training meetings with zero updates. | [NSD overlay](anchor_metrics.csv), [risk operating points](risk_budget/summary.csv), [two-view reassignment](identity_reroute/test_summary.csv), [protected primary](protected_primary/test_summary.csv), [72-meeting transfer](protected_primary/train_summary.csv) |
| Known source identities in a different corpus | All 60 raw LibriCSS recordings. 54 evaluation recordings from 9 parent sessions and 6 from the development parent, separate. The eight playback stems and their released speaker map are available only to the evaluator. | [Transfer metrics](libricss_transfer/summary.csv), [stem attribution checks](libricss_transfer/source_witness.csv) |

The 111 evaluation recordings extend the previous 18-meeting policy experiment. All 129 evaluation and 72 training meetings had appeared in older annotation-based analyses. Conditions within LibriCSS share source material. These populations do not establish an untouched test set. The controls for time and gallery size were added during the blind run, before evaluation. Subsequent risk, protected-primary, reassignment and LibriCSS analyses were conceived after seeing the primary NOTSOFAR aggregates and are secondary evidence. [Amendment](protocol_amendment.json) · [Pre-scoring seals](test_blind_bundle.json)

## Algorithm and metrics

1. **Propose.** Every full, non-overlapping 1 s PCM block goes through stateful WebRTC VAD and a 24-direction phase-concentration scan on channels 0/1/3/5. Directions refer to the organizer's nominal relative geometry. Two competing peaks must be separated by at least five bins. A soft time–frequency mask yields the auxiliary waveform. The development screen targets at most 10% singleton false alarms. Its chosen score threshold is 0.108088. Kaldi computes the voice vector of the actual waveform. Independent chronological primary and auxiliary streams prevent Kaldi's dither state from depending on future recording length. [Front end](code/signals.py) · [Feature extraction](code/features.py) · [Real prefix replay](prefix_replay.json)
2. **Accumulate.** The audio cosine and the rescaled dot product of direction signatures are combined with weights 0.75/0.25. An unpublished profile persists up to 20 s. Two distinct blocks spanning 2 s can support publication. The guarded arm requires three witnesses, similarity margins and adequate VAD confidence. Live public memory is separate and one ID cannot be emitted twice for the same block. Immediate publication can still suppress a duplicate in the same block. The voice-exemplar control keeps up to five voice observations and tests geographic tie-breaking. [Registry](code/inventory.py) · [Voice exemplars](code/multiview.py) · [Dev threshold grid](dev_policy_grid.csv)
3. **Verify.** Base decisions publish at block end. The active verifier releases at the end of a 15 s epoch plus measured service or timeout. It can review one request every 1, 2 or 4 eligible epochs. Auxiliary inputs use mics 2/4/6, disjoint from proposal generation. The sparse seven-channel separator only reads the trailing four seconds, using left padding if necessary. A time limit discards late work. Actual elapsed and deadline-charged time are separately logged. In the exact-cost analysis each selector receives one result out of the identical measured union. This is a paired work comparison and includes additional work relative to either deployed selector. The veto-only oracle can block one *currently witnessed false first birth* per allowed epoch. Subsequent attempts are rescored. [Scheduling](code/active.py) · [Public release](code/commit_gate.py) · [Two-view rerouting](code/reroute.py) · [Same-work replay](code/equal_cost.py)
4. **Score.** Gold activity uses 10 ms intersections and the UEM. True overlap requires 200 ms of simultaneous speech. A stable sole annotated speaker identifies the primary query. Other outputs require an allowed active speaker, envelope correlation ≥0.35 and a runner-up margin ≥0.08. A block with less than 100 ms of labelled speech is scored as near-silence. Unresolved identity has a separate code. Only the first *currently attributable* observation can bind a track. A later correct ID does not repair an unresolved first NEW. Bootstrap intervals use 5,000 paired meeting resamples and separately room clusters. The 30 s restricted mean assigns 30 s to anyone failing that deadline, with full follow-up required. Existing-speaker reuse accuracy has both an all-REUSE denominator and a previously-bound-source denominator. Activity counts unique (speaker, second) pairs. Secondary queries sourced from the same person cannot earn double credit. [Reference](code/reference.py) · [Binding and metrics](code/scoring.py) · [Coverage and bounds](code/summarize.py) · [Failure attribution](code/diagnose.py)

Protected-primary arms keep primary times and a one-to-one primary ID map by construction. An incorrect auxiliary publication may still claim a person's canonical ID before the primary, and extra IDs can pollute an already correct singleton. Separate metrics measure both. The offline NSD experiment uses a full-meeting assignment solely to map its fixed baseline output during scoring. [Primary protection](code/protected.py) · [NSD producer](code/anchored.py)

## Reproduce

Run commands from `own/baseline` in the existing local checkout. `.venv` provides SciPy, Kaldi I/O, WebRTC VAD, sklearn and Matplotlib. `.kaldi/bin` supplies the released Kaldi binaries. Sparse separator runs use `.venv-gpu` and CUDA. PDF rendering uses system Python with markdown-it and headless Chrome. No download or training job is needed. Set both scratch and output to fresh writable directories to preserve this release. The archived cohort contains original input paths on the host.

**Exact replay of the primary finding.** This regenerates PCM-derived evidence for all 165 recordings from an empty feature cache, runs all main policies, re-extracts reference attribution, and re-scores. For verification it reuses the published request measurements and recorded wall times, recomputes the sealed gate decisions, and compares the outputs byte for byte. The script requires a fresh destination. [Executed replay receipt](independent_replay.json)

```bash
R=results/research_direction/active_discovery_sprint
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export DISCOVERY_SPRINT_OUT="$(mktemp -d /dev/shm/discovery-output.XXXXXX)"
export DISCOVERY_SPRINT_CACHE="$(mktemp -d /dev/shm/discovery-audio.XXXXXX)"
.venv/bin/python "$R/code/replay_frozen.py"
```

**Re-measure on the current hardware.** In a new shell or with new output/cache paths, execute the following. Re-estimated deadlines, service times and late-call decisions may change the verification metrics. The model and detector do not use future audio.

```bash
R=results/research_direction/active_discovery_sprint
export DISCOVERY_SPRINT_OUT="$(mktemp -d /dev/shm/discovery-new-output.XXXXXX)"
export DISCOVERY_SPRINT_CACHE="$(mktemp -d /dev/shm/discovery-new-cache.XXXXXX)"
"$R/reproduce.sh" features
"$R/reproduce.sh" dev
"$R/reproduce.sh" blind
"$R/reproduce.sh" score dev
"$R/reproduce.sh" score test
"$R/reproduce.sh" supplements
"$R/reproduce.sh" figures
"$R/test_all.sh"
```

All ground-truth-free test traces are under `blind/test/` or in a supplemental experiment's `blind/` directory. Scored rows, speaker labels, close-talk channels, clean stems and any oracle selection are evaluator-only. Per-candidate second-view voice vectors are locally regenerable and excluded from Git. To replay the original reassignment threshold/timeout decisions, acquire the same observations in a fresh output directory, copy the published `identity_reroute/rules.json`, run `code/timing_replay.py restore --split dev` and `--split test`, then run `code/reroute.py blind` and `score` for each split. The checker compares the reconstructed signal-and-time hashes with the released ones.

**Report and figures.** To regenerate the figures from the archived CSV files, use a fresh shell with the two `DISCOVERY_SPRINT_*` overrides unset, then run `"$R/reproduce.sh" figures`. All six figures have PDF, SVG, 600 dpi PNG, source values and English captions. The report PDF places the measurements and decision on page one. PNG/PDF metadata can vary between renders. The source numbers are independently verifiable.

**Validation and corrections.** The two independent VAD/Kaldi streams were introduced before the design lock to eliminate a recording-length dependency in the auxiliary dither order. Test scores were never used to repair a model. The original locked offline overlay scorer produced valid metrics in memory but attempted to merge duplicate CSV join keys during export. The separate export function passes only the decision payload to the same locked scorer. It regenerated only the overlay tables. The GPU worker validates the 10,000-update count in the checkpoint's training receipt, where the count is actually stored. [Overlay export](code/anchor_report.py) · [Full test results](tests_result.txt) · [Validation](validation.json)
