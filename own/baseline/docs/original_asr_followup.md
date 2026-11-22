# Original LibriCSS ASR and NSD-initialized spatial follow-up

This follow-up closes executed component and evaluation-code gaps. It does not
certify seven-paper reproduction. Final numeric results live in the linked
machine-readable summaries; an absent summary means that run is not complete.

## Original ASR assets and architecture

The original [LibriCSS release](https://github.com/chenzhuo1011/libri_css) is pinned
at `9e3b7b0c9bffd8ef6da19f7056f3a2f2c2484ffa`. Its install script identifies the
1,650,869,656-byte `libri_AM.zip`, downloaded through the normal public Google
Drive confirmation form. Every extracted asset has a SHA256 in
`results/logs/libricss_original_asr_acquisition.json`. The 3,028,260,497 extracted
bytes and original archive reside in `/dev/shm/multispeaker_libricss_asr`, a
volatile cache; rerun the acquisition into a new empty directory after reboot.
The user's existing RAISE weights and original datasets were not deleted.

The author [PyKaldi2 libcss branch](https://github.com/jzlianglu/pykaldi2/tree/libcss)
is pinned at `af9fb5455d58db17622bdb14f4f178345383b645`. The actual model has
20,944,520 parameters: three bidirectional512-unit LSTM layers and5768 acoustic
outputs. All26 state entries load strictly from `model.mmi.tar`.

| Author operation | Executed mapping |
|---|---|
| `feature.feature.logfbank80` | Directly imports unchanged source; .96 preemphasis,400-sample Hamming,512 FFT,160 hop, original Mel matrix/power scaling and padded end framing |
| `SpeechDataset` CMN | Identical per-utterance feature subtraction along time, independently checked against explicit framing/FFT |
| `SeqDataloader` | Unchanged author batch20, random sampler and zero padding; no packed-sequence substitution |
| `LSTMStack`, `NnetAM` | Unchanged author modules and original weights; float32 inference |
| `decode.py` prior subtraction | Raw linear logits minus log normalized `final.occs`; no added log-softmax |
| `latgen-faster-mapped-parallel` | Original graph, transition model, beam15, lattice beam8, acoustic scale.1, min/max active200/7000 and12 threads |
| Large LM rescoring | Original trigram removal and constant-ARPA addition through native Kaldi tools |
| Decoder grid | Original LM weights7–17 and insertion penalties0/.5/1; dev-only independent minimum fixed before test |
| Two output streams | Minimum reference-token error, the original **evaluation-only** stream oracle; never an inference policy |

Binding/runtime differences: PyKaldi matrix IO is replaced with kaldiio binary
archives and native Kaldi5.5.1172. OpenFst's current `--project_type=output` is
equivalent to the removed flag. A module-local `np.int` alias permits unchanged
framing source. CPU inference is allowed instead of a forced CUDA call. Modern
PyTorch/NumPy and explicit seed2026/manifest ordering are disclosed. The original
unpacked bidirectional LSTM depends on batch padding; batch20 and the actual
randomized batch membership are saved. Old-container bitwise equivalence is not
claimed. Released original oracle utterance WAVs are read directly, not recut
from guessed boundaries.

## Actual scorer defects and independent checks

The author reporter `get_wer.py:pick_setup` does not reset error/reference totals
for each decoder condition. Its choice therefore depends on the filesystem glob
order. `find_line` also uses prefix matching: a raw `utterance_1` request can
match `utterance_10`. The selected development output contains45 such collisions
in the actual decoded ordering. These defects are not inherited silently.

We score exact utterance IDs and select the independent minimum development WER.
The ordered-grid cumulative diagnostic is retained to isolate the accumulation
issue **with exact IDs fixed**; it is not complete bug-for-bug reporter output.
The unchanged author `utt_wer.py` independently agrees with every development
word-error and reference count. The completed independent test parity audit is
`results/metrics/libricss_original_asr_test/scorer_parity/summary.json`.

The raw-channel development run contains all544 utterances:2695/10798 errors,
24.9583% WER. LM weight15 and insertion penalty.5 were frozen before test
decoding. The completed test run covers4,479 utterances in54 recordings and scores only
this frozen setting:25,550 errors /96,585 reference words, WER26.4534%. All4,479
test token counts match the unchanged author scorer;374 raw-prefix collisions
are recorded separately. The recording-group bootstrap interval is24.362–29.349%,
conditional on the reused-source corpus described below. All33 decoder outputs are retained for audit, with that
extra computation charged. These are **raw-channel oracle-boundary ASR** results,
not SpatialNet separation, speaker discovery or missed-utterance recovery.

## SpatialNet checkpoint validation callback

`baselines.spatialnet.validate_asr` now processes the original oracle utterances,
retains the original seven physical channels, runs full Small/Large checkpoint
inference through4s/2s stitching, and executes the above original ASR on both
streams. `session0_asr_command.json` plugs it into the existing trainer.
The actual two-utterance contract-checkpoint integration completed; its output
is explicitly diagnostic and is rejected for training-epoch selection.
Only all544 dev utterances from a genuine supervised epoch/averaged checkpoint
can satisfy `evaluation.validation_contract.require_session0_asr`.

Original LibriSpeech100/360, REVERB noise/RIRs, completed optimization and
trained held-out SpatialNet separation remain missing. The callback being
implemented and tested does not replace these requirements. Float32 separated
WAV encoding and the unpublished stitching similarity/seam choices remain
explicit reconstruction decisions.

## MCA processing order and analysis boundaries

Re-reading Figure1(c), Eqs9–13 and the cited SI-SSD source shows
`pretrained NSD results → long-term spatial clustering → VAD/prior`.
GSS+RC in Figure1(b) is a distinct alternative initializer, not a mandatory extra
embedding-reclustering stage inside this spatial-equation path. Earlier reports
that simply listed “full SI-SSD” did not identify this distinction clearly.

`experiments.nsd_initialized_spatial` now freezes and consumes actual qualified
NSD outputs, with no ground-truth timing/count/identity input. The original
float64 WPE/cACGMM runs in fresh per-recording GPU processes. Windows follow the
literal90s/45s author schedule, including the overlapping final remainder.
Frequency posterior means are combined before the.2 threshold; NSD.5 overlap
gating yields Eq13 clean candidates. Exact sample partitions and the unpublished
half-hop alignment choice are explicit. Unsupported NSD tails are excluded from
clean priors, never assumed to be single-speaker speech.

The qualified NSD checkpoint is still not verified as the independent RTM.
This closes the processing-order implementation/execution gap, not full trained
MCA. The older SC-spatial predecessor also used a different final VAD; comparing
the pipelines is not a controlled one-variable initializer ablation. Existing
240h synthesis came from the earlier qualified source path; it is not silently
relabeled as synthesis from this new path or as independently trained teacher data.

The new full-cohort analyses use all60 recordings,5023 per-utterance records,
the same initial SC identity mapping and5%/50% miss/recovery thresholds. Five
actions are component/channel choices, not five complete baselines. The oracle
union, unique recovery, fixed-ID damage and whole-recording scheduling replay
are separate from lexical recovery. An added audio-only quality heuristic uses
per-channel1s energy P90/P10 contrast; it is not true SNR or calibrated confidence.

Runtime limitations are explicit: new GPU spatial inference overlaps CPU ASR,
whereas historical action timings were measured in other runs. Replay charges
measured feature/action costs but is not an isolated speed benchmark or deployed
latency result. Missing FLOPs, old startup/failed-attempt costs and acoustic
false-recovery labels stay missing.

## Commands and evidence

```bash
.venv/bin/python -m scripts.acquire_libricss_asr
.venv-gpu/bin/python -m evaluation.libricss_original_asr --output NEW_DEV_DIR
.venv-gpu/bin/python -m experiments.libricss_original_asr_test --output NEW_TEST_DIR --work NEW_VOLATILE_DIR
.venv/bin/python -m scripts.libricss_asr_scorer_parity --root RESULT_DIR
.venv-gpu/bin/python -m baselines.spatialnet.validate_asr --checkpoint TRAINED_CHECKPOINT --output NEW_RESULT.json --selection-policy corrected_dev_min
.venv-gpu/bin/python -m experiments.nsd_initialized_spatial prepare --root NEW_COHORT
.venv-gpu/bin/python -m experiments.nsd_initialized_spatial run --root NEW_COHORT --split dev
.venv-gpu/bin/python -m experiments.nsd_initialized_spatial run --root NEW_COHORT --split test
.venv/bin/python -m scripts.full_cohort_scorer_parity --root results/metrics/nsd_initialized_spatial
.venv/bin/python -m experiments.nsd_initialized_analysis
.venv/bin/python -m experiments.nsd_initialized_budget
.venv/bin/python -m experiments.libricss_original_asr_analysis
```

Existing result directories are never overwritten by inference. The test driver
must receive its actual development summary if a nondefault path is used.
Actual job argv, return codes and durations are saved in `results/logs/*receipt.json`.
The analysis commands require completed inputs and cannot manufacture results.

## Additional recording/source split audit

The official dev/test recording split shares430 original utterance IDs and31 speakers. Of4,479 test utterances,946 reuse a source ID present in development. `experiments/libricss_source_reuse.py` saves the complete ID intersection and all test-parent pair overlaps to `results/metrics/libricss_source_reuse.json`. The protocol and predictions remain frozen. Parent-session intervals describe this released corpus and do not establish source-disjoint generalization.

The new channel-fusion Kaldi ARK intermediates were losslessly compressed only after successful native feature extraction. All78 files passed bytewise SHA256 roundtrip checks before removing the uncompressed derived copies (1,004,291,000 to424,510,071 bytes). Original datasets were unchanged. Restore with `.venv/bin/python -m scripts.compress_derived_fusion_arks --restore`; receipt: `results/metrics/nsd_channel_fusion_diagnostic/lossless_ark_archive.json`.

Post-hoc ASR sensitivity uses unchanged predictions:3,533 test utterances whose original source IDs are absent from dev have WER26.8658%;946 reusing dev source IDs have WER24.8370%. Both are descriptive subgroups, not newly tuned benchmarks or a causal leakage estimate. All36 pairs of test parent groups share some original source IDs.

## Long-run wrapper recovery

All54 test children and the initial cohort completion file were saved, but the long-lived job wrapper ended with tool-session exit143 and did not update its original running receipt. The cause is not established. The original receipt/log and initial completion are retained, with an explicit interruption audit. The unchanged driver verified all child hashes and reassembled/re-scored without rerunning inference; the separate `nsd_initialized_spatial_test_finalization_receipt.json` records successful exit0. Predictions, metric records and utterance records are byte-identical before/after finalization. Cost analysis uses the actual original child attempt ledger, not the shorter resume duration.

## Completed cohort and replay outcomes

The new NSD-initialized spatial path completed6dev/54test recordings and all60 NIST checks. Test DER is35.4915%, with51/301 initial activity misses recovered and383 previously covered utterances losing the50% coverage criterion. The five-action union is150, equal to the best fixed7-channel predecessor; NSD→spatial contributes no unique recovery.95 initial misses lack a mapped initial hypothesis identity, giving a206/301 maximum under this frozen-identity contract, not an acoustic impossibility bound.

The704-row measured-cost replay adds the audio-only channel-quality rule (23/10/21 choices for2/4/7channels). The dynamic-vs-best-fixed-action oracle gap peaks at8 recoveries at budget fraction0.3 and vanishes at full budget. These are activity/component observations, not full MCA/lexical recovery or a controlled speed benchmark. Seven physical channel-specific NSD outputs were also actually fused over60,377 native frames on one development recording; this separate raw-input diagnostic has no adapted RTM or preceding paper WPE.

The final four new spatial figures shorten axis labels and protect annotations from line overlap. Initial figures, analyses and replay are archived in `results/logs/nsd_followup_before_layout`. Reanalysis preserves the audio outputs and recovery decisions; actual policy-selection timing is measured afresh. No acoustic model was rerun for layout changes.
