# Cited LibriCSS initializer: source audit and measured execution

This closes the LibriCSS estimated-initialization component gap, not the full MCA-DCF-DS reproduction. DCF-DS §IV-D names the ESPnet LibriCSS x-vector recipe and NME spectral clustering. We retrieved the archived ESPnet `v.202402` recipe at commit `6ddbdf3fd5ab113f2849104812df6e93a236130a`. The paper does not pin its own ESPnet commit; exact equality to the authors' historical environment is unconfirmed. This is the referenced public recipe, not a substituted embedding model. The NOTSOFAR ResNet-221/overlap-detection initializer is a separate unresolved requirement.

Primary sources:

- [ESPnet archived recipe](https://github.com/espnet/espnet/tree/6ddbdf3fd5ab113f2849104812df6e93a236130a/egs/libri_css/asr1).
- [DCF-DS paper](https://arxiv.org/abs/2411.06667), §IV-D.
- [Original Kaldi model0012 archive](https://kaldi-asr.org/models/12/0012_diarization_v1.tar.gz), explicitly specified by `local/download_xvector.sh`.

All 43 downloaded source files retain URL and SHA256 in `vendor/espnet_libricss/source_manifest.json`. This is a source download, not a Git checkout. The 14,616,298-byte checkpoint archive has SHA256 `779390101d3e57deb54ef7a9735ff8331e779fdfc37eaaca528e5f1be9e70201`; `final.raw` has SHA256 `e116443ca1eca81fdec0ed94643115c13a83d9f2a6a7d7b9e6cf1544957c0ff5`. The model README describes VoxCeleb training with reverberation augmentation. Per-session centering/cosine scoring does not use its CHiME PLDA or whitening assets.

| Algorithm / paper role | Executed implementation | Fidelity / input-output |
|---|---|---|
| Global prior S_G in DCF-DS | `baselines/mca_dcf_ds/initial_clustering.py` | Audio-only input; automatically estimated speaker count; original channel0 |
| Speech activity | Vendored `local/segmentation/apply_webrtcvad.py` | Mode0,30ms frames,300ms padding,source90% trigger and exact final-frame behavior |
| Acoustic features | Native Kaldi `compute-mfcc-feats` + original `mfcc_hires.conf` | 16kHz,40MFCC,25ms/10ms defaults,no energy; compressed storage |
| Sliding CMN | Native `apply-cmvn-sliding`, `copy-feats` | Centered300frames,no variance normalization,compressed again before subsegmentation |
| X-vector windows | Original NSD-vendored Kaldi `get_uniform_subsegments.py` | 1.5s window,.75s period,.5s minimum remainder,constant-duration source behavior |
| Frame slicing | Adapter `frame_range` and Kaldi ranges | Original awk rounding and Perl truncation independently tested; frame shift follows original first10utterance estimation |
| Learned embeddings | Native `nnet3-copy` and `nnet3-xvector-compute` | Original `final.raw`, `extract.config`, min/maxchunk files; CPU; no random embeddings |
| Similarity | Vendored `calc_cossim_scores.py` | Per-recording mean subtraction,unit normalization,cosine; no substituted distance |
| NME clustering/count | Vendored `spec_clust.py` | p=2..20,maximum10clusters,original Laplacian/eigengap/strict threshold,sklearn random_state0; no oracle count |
| Hypothesis intervals | Vendored `make_rttm.py` | Midpoint overlap boundary,merge adjacent same labels,original3decimal RTTM precision |
| Downstream spatial component | `official_spatial.py` + `author_vad.py` | Estimated SC labels initialize original WPE/cACGMM; literal predecessor MATLAB VAD, not MCA Eq.10 |

The adapter rejects annotation or speaker-count fields in its input. Original PCM16 channel samples are preserved bitwise in a derived mono cache. It does not resample, normalize or modify raw recordings. Reference annotations are used afterward by `evaluation.run`. Initial SC speaker IDs are frozen when measuring downstream activity recovery/damage. Native MFCC dither uses executable defaults; native Kaldi5.5.1172 and current Python dependencies differ from the unspecified historical environment. Every command, runtime, dependency version, source/input/checkpoint hash and artifact remains in its run directory. The source's unused fixed-p branch is not repaired or claimed verified. Recordings with ≤20embeddings raise rather than silently replacing the original NME rule.

## Completed runs

All6dev and54test recordings use the unchanged archived settings. `espnet_sc_test_protocol_lock.json` freezes source/configuration before this component's first test inference. Other earlier experiments have already exposed these recordings; this does not reset the entire project test set to untouched status. No threshold was tuned from these SC results.

Test: 4,479reference utterances,432speaker-recording instances,nine independent parent sessions. Zero-collar overlap-including pooled DER18.628%,95%parent-bootstrap interval[17.402,20.096]%; MI13.301%,FA1.291%,CF4.036%; mean recording JER21.837%. Count MAE0.35185,35/54exact counts; inferred count7/8/9 occurs9/35/10times. Exact-zero and recall<5% speaker misses both equal9; utterance recall<5% misses301. CPU inference plus cache/process overhead takes325.705s for32,727.235s audio,RTF0.009952. GPU memory and FLOPs are not inferred from this CPU time.

All9missed speaker instances have <60s total speech:2/20below30s and7/119at30–60s;0/293at≥60s. This is a component-specific association with wide uncertainty, not causal proof or a universal threshold. Utterance miss rates are80/289=27.68% below2s versus28/1425=1.96% at5–10s. Alltrue counts are8; a true-count scaling curve is impossible on this corpus. The single-track initializer cannot represent simultaneous speech by construction.

NIST `md-eval-22.pl` independently agrees on all60real recordings' reference/miss/false-alarm/confusion times within its0.01s output precision. This supplements, rather than replaces, the32earlier synthetic DER/JER parity fixtures.

The initial pilot, retained separately, applied to two predeclared development conditions (0L,OV40; one parent). These conditions receive estimated-prior spatial refinement,13windows each. 0L DER7.3265%→5.9552%; OV40 DER30.2116%→15.5326%. In OV40,8/14initial missed utterances cross the pre-existing50%activity-recall recovery threshold;6remain unrecovered. No prior≥50%utterance falls below50%, yet false-alarm speaker-time rises2.601→43.559s. Thus zero damage under this particular utterance criterion does not imply no over-detection harm. Additional whole-command wall time is117.113/114.753s, including GPU startup and posterior IO. No ASR correctness, acoustic hallucination classification or full MCA result is claimed.

## Commands and outputs

```bash
.venv/bin/pip install webrtcvad==2.0.10
.venv/bin/python -m baselines.mca_dcf_ds.initial_clustering --input configs/espnet_libricss_sc_dev_audio_only.json --output NEW_DEV_OUTPUT
.venv/bin/python -m baselines.mca_dcf_ds.initial_clustering --input configs/espnet_libricss_sc_test_audio_only.json --output NEW_TEST_OUTPUT
.venv/bin/python -m evaluation.run --predictions results/metrics/espnet_libricss_sc_dev/predictions.jsonl --output results/metrics/espnet_libricss_sc_dev/evaluation
.venv/bin/python -m evaluation.run --predictions results/metrics/espnet_libricss_sc_test/predictions.jsonl --output results/metrics/espnet_libricss_sc_test/evaluation
.venv/bin/python -m experiments.initial_clustering_analysis
.venv/bin/python -m scripts.sc_initializer_scorer_parity
.venv/bin/python -m experiments.mca_estimated_spatial
.venv/bin/python -m experiments.estimated_spatial_analysis
.venv/bin/python -m experiments.sc_failure_case
```

The actual two initializer commands used `results/metrics/espnet_libricss_sc_dev` and `_test`. New inference directories are exclusive, so reruns need a fresh destination; the spatial driver likewise refuses overwrite. Analysis commands regenerate derived tables/figures from completed immutable runs. Logs are named after these scripts under `results/logs`. The two summaries are `results/metrics/initial_clustering_analysis/summary.json` and `results/metrics/mca_estimated_spatial_dev/summary.json`. Complete per-utterance records are `sc_initializer_utterances.jsonl` (5,023rows) and `estimated_spatial_recovery.jsonl` (158rows) under `results/failure_analysis`.

Four new figure bundles include vector PDF/SVG,600dpiPNG,CSV and English captions: `sc_initializer_overlap_count`, `sc_initializer_duration_misses`, `estimated_spatial_recovery_damage`, `sc_qualitative_failure`. The qualitative case is the first chronological SC miss in the two-condition cohort, selected without consulting refinement success; waveform/STFT arrays and selection metadata are retained.

## Solo-speech attribution of complete speaker misses

A post-hoc audit now traces all 480 dev/test speaker instances through the saved
pre-clustering VAD and final activity output. It preserves the original session
assignment and all predictions. Among the nine exact-zero test misses (seven
parent sessions), all nine have some VAD-covered solo speech: 191.091316 of
241.811193 solo speaker-seconds, or 79.0250%. The same intervals survive in the
final activity under other session-mapped IDs. The remaining 131.388808 seconds
of overlapping target speech are excluded from attribution because another voice
could trigger VAD.

All nine cases have seven inferred identities versus eight reference identities; one-to-one session assignment necessarily leaves one reference uncovered. The subsequent count-only intervention below explicitly tests forcing eight clusters; its results do not guarantee recovery of the correct identities. Complete VAD non-detection therefore cannot solely explain these nine speaker
misses. This does not distinguish embedding quality, clustering, inferred count,
or assignment ambiguity; it is not a causal intervention, recognized words, or
successful extraction. The selected nine-case cohort has no population CI.
`experiments.sc_miss_mechanisms` emits all 480 audit rows, nine missed-speaker rows,
source hashes, and the `sc_missed_speaker_vad_attribution` figure with all cases.

## Full-cohort spatial refinement and controlled count follow-up

The original estimated-prior spatial predecessor now runs on all60 LibriCSS recordings (6dev,54test),780 complete90s/45s-hop windows, without GT activity, count or identity. The unchanged original-capacity subset and explicit nine-state allocation extension (1dev+10test) are reported separately. The original MATLAB VAD operations remain unchanged; Octave independently checks the capacity adaptation. Every final activity array replays bitwise from saved exact Boolean VAD decisions. Raw float64 TF posteriors are fully computed then hashed; frequency means and decisions are retained, not quantized acoustic substitutes.

Test pooled DER: 18.6280%→11.3924%. Paired change -7.2356 percentage points,95% parent-bootstrap interval [-7.9364,-6.5593],9parent sessions. Fixed initial IDs yield 150/301 recovered utterance misses and 7 previously covered utterances falling below50%. Exact-zero fixed-mapping speaker misses: 9→9. False-alarm speaker-time: 435.576→759.618s. All5,023utterances and480speaker-time ledgers are retained. Independent NIST checks agree on all60new outputs. Ordinary DER/JER may rematch IDs; recovery/damage never rematch.

The count-only intervention supplies the correct count8 to the unchanged original NME CLI on all60recordings. Forty original-eight controls remain byte-identical. Test complete misses9→3, but only3/9initial misses reach50% recall;2new complete misses arise specifically from9→8 count reductions. Test DER18.6280%→18.5179%;paired change−0.1101pp,95%CI[−0.5970,+0.4091]. Reclustering requires independently optimal assignment, so this is coverage intervention, not fixed-ID recovery. Every one of these60outputs also has independent NIST checks. Full cluster-to-reference and solo-speech overlap audits are saved.

The measured-cost extension evaluates54whole-recording actions over11budgets,44nonrandom policy rows and550random rows. It charges the complete audio-only cluster-margin feature pass and heuristic selection time, and solves gain/damage-constrained integer oracles to optimality. This is session allocation using one action, not utterance detection, channel choice, multi-model scheduling or deployed latency. See `results/metrics/estimated_spatial_budget/summary.json`.

The initial long-lived GPU process ran16recordings then exhausted memory. The failed log is preserved; a fresh process completed the same failing recording, and all remaining recordings use the original frozen numerical code in fresh processes. No window/dtype/model change was made. Recorded successful work includes measured fresh-process startup/exit where available; unmeasured initial startup, failed-attempt cost and operator downtime are excluded. Two real90s memory microbenchmarks have three repeats each, exact raw-output equality to original batch hashes and validated CuPy allocation high-water counters. These exclude CUDA/library allocations outside the default pool and are not full-device/full-corpus peaks. FLOPs remain unmeasured.

Equation/code additions: original predecessor VAD→`spatial_streaming.StreamingAuthorVad` (exact decision statistics, no numerical-method substitution); fixed-ID interval partition→`evaluation.activity_change.identity_activity_ledger`; original NME count input→`experiments.sc_count_oracle`; measured cost integer oracle→`experiments.spatial_session_budget`. The latter two are explicitly analytical interventions, not paper methods. NSD/RTM/MC training, SI-SSD, adaptation and KD remain distinct unfinished requirements.

Matched channel extension: two additional fixed physical subsets [0,1] and [0,2,4,6] run on all60recordings, adding120recordings/1,560windows/120NIST comparisons. Alongside unchanged full7channel results,15,069utterance/action rows and a301-by-3initial-miss matrix are retained. The unrestricted per-utterance oracle recovers150 versus150 for the best fixed subset (gap0). These are3subsets of one statistical method, not3models. The multiple-choice cost oracle allows at most one action per recording and separates GT recording selection from GT channel choice. All99nonrandom and550random budget rows are retained. See `estimated_spatial_channels/summary.json` and `budget_summary.json`.

## Channel outcome and posterior audit

The tested smaller subsets add no unique recovery beyond the7channel action: the unrestricted activity-recovery union and best fixed action both recover150initial misses. Two channels recover17 but damage2,672previously covered utterances; four channels recover124 and damage50; seven recover150 and damage7. At half measured budget, dynamic and best fixed-subset oracles recover137and129, but the dynamic action also damages8utterances. A zero-coarse-damage constraint reduces dynamic recovery to134. This supports only a conditional cost trade-off, not expanded recoverability. The saved-intermediate audit finds mean noise/garbage posterior92.41%for2channels versus60.32%for7channels; the two-channel zero-frame removal count is0. No threshold was changed. Full180recording/action records and interpretation limits are in `results/metrics/estimated_spatial_channels/posterior_audit.json`.
