# Replaying the measurements

Run from `own/baseline`. The model runner consumes only the designated signal and condition. Reference annotations enter scoring, oracle-mask experiments and the simulated target-bearing condition. Research interventions live under `evaluation/rebuild/`. The checksums and exact release revisions for the new neural models are in [weights.json](weights.json). The six retained model environments and checkpoints are in [the existing audit](../final_audit/report.md).

## Inputs and metrics

```bash
python -m evaluation.datasets --output /tmp/ms-inventory
python -m evaluation.rebuild.prepare /tmp/ms-inventory/sessions.jsonl /tmp/ms-dev
python -m evaluation.rebuild.inventory /tmp/ms-inventory/sessions.jsonl /tmp/ms-inventory/headers.json
```

`prepare` writes one PCM16, 16 kHz first microphone plus a reference sidecar per meeting. For NOTSOFAR it fixes `mc_plaza_0` and the official dev split. The historical census includes MCoRec. Regenerating the census uses the corpora present on disk. It is sufficient to have NOTSOFAR for the new 36-session cohort. Every model writes to a fresh output directory. See the per-model READMEs and [active registry](../../configs/active_baselines.json).

Choose separate Python environments for Community-1 (pyannote.audio 4.0.4), DiariZen/DiCoW (upstream DiariZen pyannote fork and transformers 4.55.0), MOSS (transformers 5.6.2) and Nemotron (transformers 5.24.0). The last two used Python 3.11 / torch 2.7.1+cu128 here. The exact local GPU, source pins, weight hashes and per-run memory/time appear in the numeric releases. Use the model’s own license and approved credentials for gated downloads. On this host `PYTHONPATH` overlays `.runtime/moss`, `.runtime/nemotron_hf` or `.runtime/spatex` on `.venv-gpu`. No model needs another baseline's code to be edited.

```bash
python -m baselines.nemotron3_diarization.transformers_run --mode offline NEMO_WEIGHTS OUT/nemotron_offline /tmp/ms-dev/*.wav
python -m baselines.nemotron3_diarization.transformers_run --mode low_latency NEMO_WEIGHTS OUT/nemotron_low_latency /tmp/ms-dev/*.wav
python -m baselines.pyannote_community1.run COMMUNITY_WEIGHTS OUT/community1 /tmp/ms-dev/*.wav
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python -m baselines.diarizen.run --embedding EMBEDDING DIARIZEN_WEIGHTS OUT/diarizen /tmp/ms-dev/*.wav
python -m evaluation.rebuild.context /tmp/ms-inventory/sessions.jsonl OUT/context --weights MOSS_WEIGHTS
python -m evaluation.rebuild.history_text OUT/context /tmp/ms-dev OUT/history_text --weights MOSS_WEIGHTS
python -m evaluation.rebuild.conditioning DICOW_WEIGHTS /tmp/ms-dev OUT/community1 OUT/dicow_conditions
python -m evaluation.rebuild.score /tmp/ms-inventory/sessions.jsonl /tmp/ms-dev OUT scores.json
```

The DiariZen force-load setting is specific to the inspected official WeSpeaker embedding serialized with an older Torch version. Full-meeting diarization uses zero collar, lexical utterance boundaries, scoreable regions and overlap. One session-wide Hungarian mapping is held fixed for the solo/overlap bins and the event analysis. A first onset after 30 s is an insertion proxy. Reappearance requires a 30 s gap. An event is missed if less than half its first `min(2 s, segment duration)` is covered by the globally associated ID. This retrospective mapping cannot measure time to first irrevocable ID assignment. RTF includes scoring-independent model inference and output conversion and excludes one-time model load. Some timing measurements share the GPU with other jobs. They measure throughput on this host. Input-buffer latency is a separate quantity.

NOTSOFAR word timestamps can contain XML-like nonlexical annotation tags. Remove these markers from reference and hypothesis words, retain actual spoken fillers, and rebuild teacher-forced lexical targets before computing log losses. Transcript reference words are assigned by midpoint in [60,90) s. Both sides use Unicode NFKC, case folding and word tokens with internal apostrophes. Concatenated minimum-permutation WER is computed by MeetEval, per speaker and per meeting. One secondary decoder reads only generated speaker tags when broken time tags defeat the official parser. The paired CIs resample complete meetings 5,000 times with seed 20261123 and reaggregate word or speaker-time denominators. Cropped ASR figures apply to the sampled 30 s, not the full sessions. Different models and tasks do not share a ranking.

## AMI SDM

Each of the 16 held-out `Array1-01` waveforms is identified by its official URL and original SHA-256. The diarization mirror's test parquet files contained the exact original WAV bytes for all 16 sessions. The stored mono FLACs were decoded and compared sample by sample. ES2004a already had the original WAV. [Per-session receipt](ami_sdm.json) · [Official AMI download](https://groups.inf.ed.ac.uk/ami/download/)

Nemotron’s author evaluation uses forced alignment. Fetch `AMI/test/*.rttm` for the 16 sessions from `nttcslab-sp/diar-forced-alignment` revision `9527b7c64846fb38316a610f32e9d3466bd6d8b7`. For Community-1 use `pyannote/AMI-diarization-setup` at `67c2d539286e89f68952d5dcf83912bd9f01dfae`, `only_words/rttms/test` and `uems/test`. DiariZen ships `recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AMI/{rttm,all.uem}`. Score using `python -m evaluation.rebuild.benchmark PREDICTIONS OUT.json --reference REFERENCE_FILES --uem UEM_FILES`. This runs local continuous-time DER plus independent `dscore` at commit `e02f949ac6592279300a2c33d03daf9e0c12fd27`. [Primary reference recipes](https://github.com/pyannote/AMI-diarization-setup) · [Forced alignment](https://github.com/nttcslab-sp/diar-forced-alignment)

## Spatial replay and data acquisition

Clone SPATEX to `vendor/spatex` at `9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05`. Set `PYTHONPATH` to include this checkout. The author CLI expects an experiment config and weight in `experiments/spatex_variable` as described in its README. Use LibriSpeech test-clean (40 speakers, 2,620 utterances).

```bash
python -m src.training.build_testsets --out_root SETS --librispeech_root LIBRISPEECH --segments 2 --num_samples 500 --subsets 1_4ch_fixed 3_var_match 4_var_unmatch
# In the upstream checkout, using the same generated SETS.
python -m src.training.run_testsets spatex_variable --testset_root SETS --segment seg_2s --subsets 1_4ch_fixed 3_var_match 4_var_unmatch --num_samples 500 --checkpoint 85.pt --paper_metrics --use_cuda --gpu_ids 0
# From the baseline root.
python -m evaluation.rebuild.spatex_cues SETS/seg_2s/1_4ch_fixed OUT/spatex/cues.json
JAX_PLATFORMS=cpu python -m evaluation.rebuild.locata_motion LOCATA_DEV_ZIP OUT/locata
python scripts/acquire_chime6_clips.py data_external/chime6/S02
python scripts/acquire_aishell4_test.py data_external/aishell4
```

The existing verified full LOCATA archive on this host is `../../practice/datasets/locata/dev.zip`. CHiME annotation extraction also requires the [official transcription archive](https://huggingface.co/datasets/chimechallenge/chime6/resolve/efe5ac217c6d630ecd9cb94786baa8cd355cce4b/data/CHiME6_transcriptions.tar.gz) at `data_external/chime6/CHiME6_transcriptions.tar.gz`, SHA-256 `d12a126cf0bc02af21120a6f4280740ceabd52de245104a11fd6dfe1acd19fa8`. The LOCATA dev archive MD5 is `d5a5417c3f6b2ed0e43581dd06f504e6`. Whole-archive hash verification precedes acceptance of the CHiME extracts. AISHELL keeps the original channel interleave, FLAC and annotation files. Use existing verified files when present. [LOCATA](https://www.locata.lms.tf.fau.de/corpus/) · [CHiME-6 release](https://huggingface.co/datasets/chimechallenge/chime6) · [AISHELL-4](https://openslr.org/111/)

## Additional controlled evaluations

Run the commands in the appropriate model environment. OUT refers to one experiment root shared by the independent model runners. The corpus-level scorers use the evaluation environment with MeetEval and SciPy. The CHiME source argument is the parent of S02. The AISHELL source contains the test split.

```bash
python -m evaluation.rebuild.prepare MANIFEST SHORT --seconds 60
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m evaluation.rebuild.ls_eend_transfer SHORT OUT/ls_local
python -m baselines.nemotron3_diarization.transformers_run NEMO_WEIGHTS OUT/nemotron_60 SHORT/*.wav
python -m evaluation.rebuild.array_frontend MANIFEST ARRAY
python -m baselines.nemotron3_diarization.transformers_run NEMO_WEIGHTS OUT/nemotron_mean ARRAY/mean/*.wav
python -m baselines.nemotron3_diarization.transformers_run NEMO_WEIGHTS OUT/nemotron_steered ARRAY/steered/*.wav
python -m evaluation.rebuild.events FULL OUT scores.json shared_events.json
python -m evaluation.rebuild.events FULL OUT scores.json array_events.json --models nemotron_offline nemotron_mean nemotron_steered
python -m evaluation.rebuild.additional_data chime data_external/chime6 CHIME chime_windows.json
python -m evaluation.rebuild.additional_data aishell data_external/aishell4 AISHELL aishell_windows.json
python -m baselines.nemotron3_diarization.transformers_run NEMO_WEIGHTS OUT/transfer_nemotron CHIME/*.wav AISHELL/*.wav
python -m evaluation.rebuild.mandarin AISHELL OUT/aishell_moss --weights MOSS_WEIGHTS
python -m evaluation.rebuild.transfer CHIME AISHELL SHORT OUT transfer.json --full FULL
python -m evaluation.rebuild.spoken_target DIXTRAL_QA_WEIGHTS FULL OUT/community1 OUT/dicow_conditions OUT/spoken_target
python -m evaluation.rebuild.target_words MANIFEST FULL OUT/community1 OUT/spoken_target spoken_target.json
```

For the full AISHELL-4 Nemotron evaluation, export channel zero of each original 8-channel 16 kHz PCM FLAC to a PCM16 WAV named with the same session ID. Run the offline adapter and the benchmark scorer above with the DiariZen test/AISHELL4/rttm and all.uem. The full split has 20 sessions. [Exact inputs and independent score](aishell_nemotron_full.json)

The AISHELL lexical scorer removes the six publisher non-speech annotation tags before NFKC/case-insensitive letter-and-number scoring. The original short-output sidecars contain cached character fields that counted `<sil>` as text. The current scorer recomputes the lexical streams from the verified TextGrid and actual model outputs. All 20 full meetings used the first microphone, default instruction, greedy decode, and the official structured output parser. Larger batches exhausted GPU memory before generating any saved batch. The completed 20 ran individually. The first pilot used the official file helper with BF16 autocast during feature extraction. The other nineteen used the in-memory array path with float32 features before the BF16 decoder. In a fresh first-microphone run with that same array path, the pilot scored 21.29% cpCER versus its original 20.99%. The all-20 consistent array-input score is 14.26%. [Uniform first-microphone outputs and scores](aishell_moss_ch0_matched.json) The following command reproduces the first pilot. Set the result filename to the session ID before scoring.

```bash
python -m baselines.moss_transcribe_diarize.run --max-new-tokens 65536 L_R003S01C02.wav > OUT/aishell_moss_long/L_R003S01C02.json
python -m evaluation.rebuild.mandarin data_external/aishell4/test/TextGrid aishell_moss_long.json --score-predictions OUT/aishell_moss_long --complete
```

## Official NOTSOFAR test and microphone controls

`MANIFEST` below is the sessions.jsonl generated by the first command, `ROSTER` is `results/metrics/notsofar_challenge_devices/roster.json`. It pins 160 organizer-selected recordings in 80 meetings. The two physical devices for each session have been verified against the small challenge test release even when the local audio resides in the expanded dataset. All output paths can be fresh. Seven ch0 copies, ch0/2/4, seven physical channels, the alternate single microphone, arithmetic mean and GCC-PHAT alignment use the same recording-wide score and reference.

```bash
python -m evaluation.rebuild.test_inputs MANIFEST ROSTER MICS
python -m baselines.nemotron3_diarization.transformers_run NEMO_WEIGHTS OUT/test_microphones MICS/*.wav
python -m evaluation.rebuild.array_frontend MANIFEST ARRAY_TEST --roster ROSTER
python -m baselines.nemotron3_diarization.transformers_run NEMO_WEIGHTS OUT/test_mean ARRAY_TEST/mean/*.wav
python -m baselines.nemotron3_diarization.transformers_run NEMO_WEIGHTS OUT/test_steered ARRAY_TEST/steered/*.wav
python -m evaluation.rebuild.microphone_consensus MANIFEST ROSTER OUT/test_microphones OUT/test_consensus test_consensus.json --mean OUT/test_mean --steered OUT/test_steered
python -m evaluation.rebuild.predictive_evidence MANIFEST ROSTER OUT/predictive_evidence --weights MOSS_WEIGHTS --decode
python -m evaluation.rebuild.evidence_scores MANIFEST OUT/predictive_evidence heldout_evidence.json
```

Use pinned DOVER-Lap plus intervaltree and spy-der in the fusion environment. Default author AMI output uses its standard mapping. The seven-input local experiment uses its Hungarian implementation for scalable matching. Paired free word errors use MeetEval. Local lexical teacher-forced log loss excludes timestamps and uses fixed target-token positions. The room-resampling sensitivity analysis uses the actual nine NOTSOFAR rooms. The negative control rotates independently generated history by one test meeting; all 80 resulting pairings had different topic labels. [Scores](heldout_evidence.json) · [DOVER-Lap](../../baselines/dover_lap/README.md)

To rescore the original saved free decodes, use `predictive_evidence MANIFEST ROSTER OUT/predictive_lexical --histories OUT/predictive_evidence/history`, followed by `evidence_scores MANIFEST OUT/predictive_evidence heldout_evidence.json --scores OUT/predictive_lexical`. A fresh run with `--decode` computes both under the corrected lexical target definition.

## Complete local recording cohorts

For CHiME-6 place the pinned unmodified development audio and transcription archives in one directory. The compressed dev audio is 11,252,817,655 bytes, unpacked member payload 15,535,888,796 bytes. Keep the compressed file; the excerpt generator spools one WAV member at a time and writes temporary slices. The corrected S09 release contains five arrays. Preserve its channel names. For AMI obtain the 16 original Mix-Headset WAVs or use the checksum-verified lossless mirror acquisition below. This is the input for the LS-EEND AMI adaptation. The SDM adapter above is a different microphone condition.

```bash
python -m scripts.acquire_ami_headset_mix data_external/ami_ihm docs/rebuild/ami_ihm.json
python -m scripts.acquire_chime6_clips data_external/chime6 --full-dev
python -m evaluation.rebuild.chime_continuous data_external/chime6 CHIME_LONG chime_clocks.json
python -m baselines.nemotron3_diarization.transformers_run NEMO_WEIGHTS OUT/chime_windows_both CHIME_LONG/*.wav
python -m evaluation.rebuild.chime_window_scores CHIME_LONG OUT/chime_windows_both chime_clocks.json chime_rooms.json
python -m evaluation.rebuild.dataset_conditions MANIFEST AMI_DIARIZEN_TEST_RTTM dataset_conditions.json
python -m evaluation.rebuild.aishell_long data_external/aishell4 OUT/aishell_moss_long --batch-size 1 --weights MOSS_WEIGHTS
python -m evaluation.rebuild.aishell_long data_external/aishell4 OUT/aishell_moss_mean --channel mean --author-inference --batch-size 1 --weights MOSS_WEIGHTS
python -m evaluation.rebuild.mandarin data_external/aishell4/test/TextGrid aishell_moss_mean.json --score-predictions OUT/aishell_moss_mean --complete --serving-scorer vendor/sglang_omni_metrics
python -m evaluation.rebuild.aishell_identity data_external/aishell4 OUT/aishell_nemotron_full OUT/aishell_ch0_matched aishell_identity.json
python -m evaluation.rebuild.mandarin data_external/aishell4/test/TextGrid aishell_moss_long.json --score-predictions OUT/aishell_moss_long --complete
```

The official eight-channel mean route completed all 20 meetings, measuring 13.73% cpCER and 14.12% CER. Keep historical pilot outputs separate from a fresh cohort. Resuming validates recording identity, source hash, length and channel/decoder conditions before skipping results. [Whole-split result](aishell_moss_mean.json)

Repeat L_R003S01C02 in two fresh processes by adding `--session L_R003S01C02` to the first-microphone and channel-mean commands with separate output directories. The paired scorer takes the two complete score files and a run root with aishell_ch0_matched, aishell_moss_mean, aishell_first_repeat2 and aishell_mean_repeat2. [Both full-session controls](aishell_channel_comparison.json)

```bash
python -m evaluation.rebuild.aishell_routes docs/rebuild/aishell_moss_ch0_matched.json docs/rebuild/aishell_moss_mean.json results/rebuild aishell_channel_comparison.json
```

The optional `--serving-scorer SGLANG_OMNI` flag on `evaluation.rebuild.mandarin` reads the public scoring module from commit `c15bfc80bf873fb339dfc576658d060412653cb5`. It scores the unmodified generation string against the public AISHELL release’s TextGrid annotations serialized with speaker tags and start/end times. Local CER instead orders parsed spans by onset. Both include every official test meeting. The five venue identifiers have four meetings each; venue and meeting bootstrap intervals are reported separately. [Pinned serving metric](https://github.com/sgl-project/sglang-omni/blob/c15bfc80bf873fb339dfc576658d060412653cb5/benchmarks/metrics/transcribe_diarize_metrics.py) · [Corpus specifications](https://aishell-4.oss-cn-hangzhou.aliyuncs.com/AISHELL-4%20Data-Specification.pdf)

For the LS-EEND cohort run the AMI adapter once per FLAC, writing `OUT/ls_ami/SESSION.json`, and score all 16 with `evaluation.rebuild.benchmark` using the AMI RTTM and UEM from DiariZen. Repeat scoring against the reference RTTM in DOVER-Lap egs/ami with the same UEM to reproduce the label sensitivity result. [Audio manifest](ami_ihm.json) · [Primary score](ls_ami.json) · [Alternative reference](ls_ami_dover_reference.json) · [CHiME-6 archive](chime6_dev.json)

## Native Nemotron AMI and frame availability

Run the pinned NVIDIA Speech checkout from the model card. The native experiment uses the original .nemo checkpoint at the revision in weights.json. AMI_FORCED contains the forced-alignment test RTTMs and AMI_UEMS the 16 official score regions. The script has read access to references for evaluation. It does not consume speaker identity or count as an inference cue. On this machine the NVIDIA checkout and lhotse==2.0.0a6 were placed on PYTHONPATH for a separate NeMo environment. The project specifies Python 3.12+; the measured run used Python 3.10 with the package versions described in the model directory.

```bash
python -m baselines.nemotron3_diarization.ami_manifest docs/rebuild/ami_sdm.json AMI_FORCED AMI_UEMS AMI_NATIVE
mkdir -p OUT/ami_nemo_native
/usr/bin/time -v python vendor/nemo_speech/examples/speaker_tasks/diarization/neural_diarizer/e2e_diarize_speech.py model_path=/absolute/path/Nemotron-3-Diarization.nemo dataset_manifest=/absolute/path/AMI_NATIVE/manifest.json out_rttm_dir=/absolute/path/OUT/ami_nemo_native/rttm batch_size=1 collar=0 ignore_overlap=false precision=bf16 compile_encoder=false spkcache_len=264 chunk_len=340 chunk_right_context=40 fifo_len=40 spkcache_update_period=300 > OUT/ami_nemo_native/author.log 2>&1
python -m evaluation.rebuild.nemo_native_score AMI_NATIVE/manifest.json OUT/ami_nemo_native ami_nemo_native.json
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 LD_LIBRARY_PATH=NEMO_CPU/lib taskset -c 4-7 python -m evaluation.rebuild.stream_latency NEMO_CPU/lib/libnemo_speech_asr_c.so NEMO_Q8_WEIGHTS ROSTER MICS stream_latency.json
```

For the native AMI batch comparison, repeat the author command with batch_size in {1,32} and max_batch_dur in {2500,36000}, each in a fresh output directory. Three configurations completed on the RTX 5080. The fourth exhausted CUDA memory. [Single-capped score](ami_nemo_native_single_capped.json) · [Large-batch score](ami_nemo_native_batch32.json) · [Large-batch default-budget log](../../results/rebuild/ami_nemo_native_high_default/author.log)

The CPU experiment times native C ABI calls. The frame latency uses capture end time plus measured queue/computation, includes the warm-cache engine, and excludes the final flush. Count frames where the first estimate becomes available. The emitted probabilities may still be refined when converting them to final diarization segments.

For the onset deadline experiment, rerun the same CPU command with a fresh output path and `--capture-activity`, then score it with `python -m evaluation.rebuild.stream_identity MANIFEST live_activity.json stream_identity.json`. The live trace stores each newly emitted slot decision as half-open frame ranges plus the availability time of its emission block. The scoring permutation uses only the first minute and is never provided to the model. An onset succeeds when the assigned slot crosses 0.5 for eight consecutive frame centers during the reference turn, within its first two seconds. Deadline success uses every eligible onset, including unrecovered turns.

After the dev, held-out, direction and live-onset scores exist, render the five selected single-panel results into an empty Figure directory.

```bash
python -m evaluation.rebuild.figures scores.json OUT/spatex/cues.json figures --heldout heldout_evidence.json --microphones test_consensus.json --onsets stream_identity.json
```

## Additional original tasks and controlled transfers

For the published four-channel LibriCSS diarization recipe, run `python -m baselines.spatiospectral_diarization.paper_libricss MANIFEST SESSION OUT/SESSION` once per full recording, with a fresh directory per session. Run `python -m evaluation.rebuild.libricss_paper_score MANIFEST OUT spatial_paper_libricss.json --complete` for all 60 recordings. Scoring reads the original meeting annotations, uses one speaker mapping per recording, scores overlap at zero collar, reports the six named overlap conditions, and cross-checks the refined RTTMs with dscore. The shorter transfers below use the public application pipeline with seven microphones.

For a complete independent run, set MANIFEST to the output of the inventory command and OUT to a fresh output directory. Set PYTHONPATH to the installed author dependencies when using a separate target directory.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"
python -c 'import json,sys; print("\n".join(s["session"] for s in map(json.loads,open(sys.argv[1])) if s["dataset"]=="libricss"))' "$MANIFEST" > "$OUT/sessions.list"
while IFS= read -r session; do
  python -m baselines.spatiospectral_diarization.paper_libricss "$MANIFEST" "$session" "$OUT/$session"
done < "$OUT/sessions.list"
python -m evaluation.rebuild.libricss_paper_score "$MANIFEST" "$OUT" "$OUT/scores.json" --complete
python -m evaluation.rebuild.libricss_bandwidth "$MANIFEST" "$OUT" "$OUT/bandwidth.json" --complete
```

Pass `--repeats REPEAT_DIR` to the paper scorer to compare independent stage RTTMs. The refined DER has two independent checks. dscore scores all reference time, and NIST md-eval scores a UEM restricted to overlap with sub-millisecond precision. The scorer verifies the overlap speaker-time denominator. The bandwidth analysis uses only reference solo speech to select each recording’s lowest high-to-low energy ratio across its four actual input channels. It then compares this speaker’s miss and identity errors with those of other speakers. Voice, playback device and room all contribute to the measured spectrum.

The independent seven-channel cpWER uses GSS and the ESPnet2 LibriSpeech transformer e18 recognizer. The pinned 2025 diarization evaluator writes four RTTMs. Its GSS functions expose multiple initialization modes without a published call that connects those RTTMs to the 6.53% configuration. The older LibriWASN sys2 separation program obtains its own mask initialization, and its sys1 segmenter reads reference speaker activities. Neither establishes this additional paper result. [Released diarization evaluator](https://github.com/fgnt/spatiospectral_diarization/blob/8a026ee4a1adf8455e91297f4dbeff4b89e2472d/spatiospectral_diarization/interspeech_25_final.py) · [ASR checkpoint](https://zenodo.org/records/3966501)


The spatio-spectral runner uses the pinned CPU dependencies in its model directory. The mono comparator reads channel zero from the same 180 seconds. Native branch exceptions are kept as outcomes. LibriCSS session zero shares speakers across conditions. The NOTSOFAR subset consists of every fifth session in the sorted 80-meeting test roster.

```bash
python -m evaluation.rebuild.spatial_identity MANIFEST ROSTER SHORT_180 --stage-mono
python -m baselines.nemotron3_diarization.transformers_run NEMO_WEIGHTS OUT/mono_spatial_identity SHORT_180/*.wav
python -m evaluation.rebuild.spatial_identity MANIFEST ROSTER OUT/spatial_identity
python -m evaluation.rebuild.spatial_identity_score MANIFEST ROSTER OUT/mono_spatial_identity OUT/spatial_identity spatial_identity.json
python -m evaluation.rebuild.ami_target_asr DICOW_WEIGHTS ami_sdm.json OUT/ami_diarizen OUT/ami_dicow
python -m evaluation.rebuild.ami_asr_score ami_sdm.json AMI_MANUAL/words OUT/ami_dicow ami_dicow.json
python -m evaluation.rebuild.mandarin data_external/aishell4/test/TextGrid aishell_moss_long.json --score-predictions OUT/aishell_moss_long --complete
python -m evaluation.rebuild.speaker_qa DIXTRAL_QA_WEIGHTS data_external/nsf_qa/eval_qa_flat.json MANIFEST ROSTER OUT/speaker_qa --device cpu
python -m evaluation.rebuild.speaker_qa DIXTRAL_QA_WEIGHTS data_external/nsf_qa/eval_qa_flat.json MANIFEST ROSTER OUT/speaker_qa_text --device cpu --question-only
python -m evaluation.rebuild.speaker_qa_score ROSTER OUT/speaker_qa speaker_qa.json --question-only OUT/speaker_qa_text
python -m evaluation.rebuild.word_recovery MANIFEST OUT/predictive_evidence word_recovery.json
```

For the TDOA complexity diagnostic, count the Cartesian products in the author's unchanged candidate generator on each reference excerpt. The count-only run returns no activity predictions. For source-level equivalence checks the following replay rejects a partial assignment when a fully assigned triangle violates one of the original final tests. It keeps those final tests and the original order of complete candidates. Use a different directory for its outputs. The scorer prefers the direct released result where present. For every duplicated result it requires exact PCM hash, activity intervals, speaker IDs and count agreement. It records the implementation and costs per outcome. The original scan could be interrupted on an expensive meeting, so separate per-meeting shards allow other direct author replays to finish.

```bash
python -m evaluation.rebuild.spatial_search MANIFEST ROSTER spatial_search.json
python -m evaluation.rebuild.spatial_search_equivalent MANIFEST ROSTER OUT/spatial_identity_equivalent MTG_32000 MTG_32074 MTG_32085 MTG_32091 MTG_32256 MTG_32321
python -m evaluation.rebuild.spatial_identity_score MANIFEST ROSTER OUT/mono_spatial_identity OUT/spatial_identity spatial_identity.json --equivalent OUT/spatial_identity_equivalent
```

Use the released QA annotations at the recorded revision. The binary QA transfer runs eight yes and eight no questions selected by SHA-256 within the preselected meetings. Each trial contains a full meeting, gold speaker activity and the published question. Scoring counts the answer under the wrong mask against the **original target** question. The paper reports additional types of questions with a different judge. [NSF-QA](https://huggingface.co/datasets/popcornell/NSF-QA)

## Restore retired experiments

The cleanup receipt lists the original commit or recovery ref for each group. Restore into a separate directory. To inspect one retired file, substitute its Git-root-relative path for FILE below. The archive in the last command contains the original nested Git databases of 86 dated generated source snapshots, including their metadata; two source checkouts required by the six baseline reproductions are retained.

```bash
git for-each-ref --format='%(refname) %(objectname)' refs/research-recovery/
git show refs/research-recovery/baseline-prior-observations-20261124:FILE
git show refs/research-recovery/oracle-derived-outputs-20261124:FILE
git show refs/research-recovery/report-previews-and-interrupted-caches-20261124:FILE
git show refs/research-recovery/retired-validation-and-interrupted-runs-20261124:FILE
git show refs/research-recovery/libri-replay-legacy-diagnostics-20261124:FILE
git show refs/research-recovery/spatial-budget-oracle-20261124:FILE
git show refs/research-recovery/dated-source-snapshots-20261124:snapshots.tar.zst > /tmp/recovered-source-snapshots.tar.zst
sha256sum /tmp/recovered-source-snapshots.tar.zst
```

The snapshot archive digest is `4e5c678d718fbcca7056db7468ce861a5e0392d0ec48f94f64063f4b8a4b3dd5`. Use `tar --zstd -tf /tmp/recovered-source-snapshots.tar.zst` to inspect paths before extracting. These refs are local to the project Git database. [Verified files and roots](cleanup.json)

## Released moving-source directions and NOTSOFAR single-channel benchmark

The LOCATA transfer feeds each complete 2 s block of synchronized, registered local eight-channel audio to the same SPATEX weights. Use the official benchmark2 pose and ordered channels 0–7. Each named target receives an oracle current, delayed or initial azimuth. Published array-side VAD defines only the downstream power scoring regions. This diagnostic compares target-only with competing-speaker-only energy at microphone zero.

```bash
python -m evaluation.rebuild.locata_target_motion LOCATA_DEV_ZIP OUT/locata_spatex_full --device cuda
python -m evaluation.rebuild.locata_target_score OUT/locata_spatex_full locata_spatex.json
```

For the NVIDIA NOTSOFAR1 SC original operating point use the FastMSS `eval` RTTMs and the challenge mapping. The separate `eval_mc` RTTMs apply to the multichannel track. Download the two small publisher files to `data_external/notsofar_mfa` preserving names. Each input WAV from the expanded distribution is cross-checked against the original 160 single-channel files' Hugging Face LFS SHA-256. No new audio copy is required. [FastMSS archive](https://github.com/popcornell/FastMSS/blob/e3d6c157d5e02c41ba409e3c032e467158b11100/resources/notsofar1-channels_mfa_rttms.tar.gz) · [Official CHiME conversion mapping](https://github.com/chimechallenge/chime-utils/blob/152882404f572d40769ef02bf91c5a9a9cfc9c78/chime_utils/dgen/c8map.json)

```bash
python -m evaluation.rebuild.notsofar_native MANIFEST data_external/notsofar_mfa OUT/notsofar_sc_inputs notsofar_sc_inputs.json
python -m baselines.nemotron3_diarization.evaluate_nemo NEMO_SOURCE NATIVE_NEMO OUT/notsofar_sc_inputs/manifest.json OUT/notsofar_sc_native --buffer 30.4 --batch-size 2 --max-batch-duration 1000
python -m evaluation.rebuild.nemo_native_score OUT/notsofar_sc_inputs/manifest.json OUT/notsofar_sc_native notsofar_sc_native.json --expected 160 --groups notsofar_sc_inputs.json
```

The original AMI ASR preparation uses `mt-asr-data-prep` revision `276833f793b77a1e2f25f2509adfcf31a64f57c4`, SDM, `full-corpus-asr`, `normalize-text none` and `keep-punctuation`. Its Lhotse fork's AMI reader at `7d6fc89c0eff347c050d653d9b9ed5acd4027290` has Git blob `00f66804ad1eee8858b7f4c9772692c8f0ae09e3`. We verified that the reader installed for this run is byte-identical. On the complete AMI manual annotations use the reader's `parse_ami_annotations(normalize="none", keep_punctuation=True)`, its SDM `prepare_audio_single` with 16 original `SESSION.Array1-01.wav` filenames, `prepare_supervision_other`, and `lhotse.fix_manifests`; this yields 11,589 test supervisions. The published preparation command for a complete audio mirror is below. Pass the saved gzipped test supervisions to score both this primary reference and the alternative complete XML word tiers.

```bash
lhotse prepare ami --mic sdm --partition full-corpus-asr --normalize-text none --keep-punctuation AMI_CORPUS AMI_MANIFESTS
python -m evaluation.rebuild.ami_asr_score ami_sdm.json AMI_MANUAL/words OUT/ami_dicow ami_dicow.json --supervisions AMI_MANIFESTS/ami-sdm_supervisions_test.jsonl.gz
```

[Official AMI ASR recipe](https://github.com/BUTSpeechFIT/mt-asr-data-prep/blob/276833f793b77a1e2f25f2509adfcf31a64f57c4/dataset_scripts/prepare_ami.sh) · [Reader used by the authors](https://github.com/Lakoc/lhotse/blob/7d6fc89c0eff347c050d653d9b9ed5acd4027290/lhotse/recipes/ami.py)

## Workstation memory limits and interrupted sessions

The EFI kernel dump recorded a global OOM panic at 04:32:31 KST on November 24. Five spatial workers, a DiCoW CPU trial and two GPU models were simultaneously using host RAM. The workstation kernel has panic_on_oom enabled. Launch the heavy experiments from the project root under the same user slice. Its shared memory.high, memory.max and swap.max are 24 GiB, 28 GiB and 512 MiB. Each invocation also has a 16 GiB memory.max and 256 MiB swap.max. The launch checks the effective kernel limits. GPU cohorts run in succession. The resumed LibriCSS run uses at most two concurrent CPU sessions. These are measured-host settings. On another system the launch requires a systemd user manager and delegated cgroup v2 memory controller. The host's kernel settings and other users' tasks were left intact. [Crash record and enforced limits](memory_recovery.json)

```bash
scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH="$PWD/.runtime/moss:$PWD" .venv-gpu/bin/python -m evaluation.rebuild.aishell_long data_external/aishell4 results/rebuild/aishell_moss_mean --channel mean --author-inference --batch-size 1
scripts/run_rebuild_guarded.sh env PYTHONPATH="$PWD/.runtime/spatiospectral:$PWD" .venv/bin/python -m baselines.spatiospectral_diarization.paper_libricss results/manifests/sessions.jsonl SESSION OUT/SESSION --resume-interrupted
python -m evaluation.rebuild.ami_target_asr TURBO_WEIGHTS docs/rebuild/ami_sdm.json OUT/ami_diarizen_v1 OUT/ami_dicow_turbo --paper-joint
python -m evaluation.rebuild.dicow_timed_score data_external/ami_sdm/ami-sdm_supervisions_test.jsonl.gz OUT/ami_dicow_turbo dicow_timed_ami.json --complete
```

To score the v1 front end under the paper's protocol, use Lhotse 1.28.0, pyannote.core 5.0.0 and pyannote.metrics 3.2.1 with the pinned TS-ASR-Whisper checkout. The adapter constructs the reference and estimated cutsets from the AMI receipt, the public supervisions and the v1 outputs, then calls the unmodified author scorer. It applies a total collar of 0.25 seconds, centered on each segment boundary, and infers the evaluation region. The separate dscore diagnostic uses a 0.25-second half-width and an explicit UEM. In the DiCoW paper's estimated-mask path, pyannote writes start and duration to millisecond precision before Lhotse reads them. The turbo adapter reproduced all 3,046 serialized intervals from the first four recordings exactly in a round-trip check.

```bash
python -m evaluation.rebuild.dicow_diar_score docs/rebuild/ami_sdm.json data_external/ami_sdm/ami-sdm_supervisions_test.jsonl.gz OUT/ami_diarizen_v1 ami_diarizen_v1_author.json
```

The DiCoW training release pins MeetEval 0.4.2. For a separate tcpWER check, use that version with the public EMMA single-channel real-diarization testing reference and the same raw timed predictions. The scorer also reports two untimed cpWER controls. They replace each timestamp with either an empty string or a space before normalizing whole speaker streams, holding predictions and reference words fixed.

```bash
python -m evaluation.rebuild.dicow_timed_score data_external/ami_sdm/EMMA_single_channel_real_diar_ami-sdm.json OUT/ami_dicow_turbo dicow_timed_ami_emma.json --complete
```

To check the large transfer after preserving word boundaries, run `ami_target_asr` with the large weights and v2 masks into a fresh result directory. Pass `--previous` to the scorer to check the literal tokenizer transcripts against the earlier run. For the 12-meeting mask comparison, rerun the same 30-second target intervals with the same three masks. Both raw and correctly separated speaker texts now accompany each inference.

```bash
python -m evaluation.rebuild.ami_asr_score docs/rebuild/ami_sdm.json AMI_MANUAL/words OUT/ami_large ami_dicow_segment_words.json --supervisions data_external/ami_sdm/ami-sdm_supervisions_test.jsonl.gz --previous results/rebuild/ami_dicow
python -m evaluation.rebuild.score results/manifests/sessions.jsonl OUT/dev90 OUT docs/rebuild/dicow_mask_words.json --previous-dicow results/rebuild/dicow_conditions
```

The AMI word error reports use the meeting as the bootstrap unit and also give a sensitivity interval that resamples the four recording series (EN2002, ES2004, IS1009 and TS3003). Sessions a–d move together in the latter interval. Both use pooled word counts, 5,000 resamples and the same point estimate. The small number of independent series limits the precision of that interval.

The launcher serializes GPU commands supplied with --gpu through one user-runtime lock. The last two commands require the DiCoW inference and MeetEval scoring environments respectively. Use the guarded launcher for GPU inference. DiCoW Table 1 used Whisper large-v3-turbo and five-second tcpWER. The large transfer uses cpWER. [Author evaluation protocol](https://arxiv.org/html/2601.19194v1) · [Inference source](https://github.com/BUTSpeechFIT/DiCoW/tree/801e2130d00142a7da5845754f87b97550053a75)
