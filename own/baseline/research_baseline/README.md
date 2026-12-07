# Research baseline package

## Research inference on one recording

From `own/baseline`, run `python3 -m research_baseline.inference MODEL AUDIO OUTPUT`. The CLI uses the local checkpoint, its installed Python environment under `.artifacts/env`, and CPU inference. It needs FFmpeg and ffprobe on PATH. Each call writes one new file. DiariZen has two checkpoint choices. For DiCoW and Dixtral, supply a WAV and speaker activity for recording inference, or a dataset name for cutset evaluation.

```sh
python3 -m research_baseline.inference --help
python3 -m research_baseline.inference dicow ami-sdm --conditioning estimated
python3 -m research_baseline.inference dixtral lsmix-2 --conditioning oracle
python3 -m research_baseline.inference community mono16k.wav out/meeting.rttm
python3 -m research_baseline.inference diarizen-v2 uma16.wav out/v2.rttm --uma16-channels 7
python3 -m research_baseline.inference dicow uma16.wav out/dicow.json --uma16-channels 7 \
  --activity-rttm out/v2.rttm --conditioning estimated
python3 -m research_baseline.inference dixtral uma16.wav out/dixtral.json --uma16-channels 7 \
  --activity-rttm out/v2.rttm --conditioning estimated
python3 -m research_baseline.inference nemotron uma16.wav out/nemo.rttm --uma16-channels 7 --latency 0.32
python3 -m research_baseline.inference lseend uma16.wav out/ls.rttm --uma16-channels 7
python3 -m research_baseline.inference phasecoder uma16.wav out/azimuth.csv --gain raw \
  --uma16-channels 1 3 6 7 8 10 14 15 --geometry research_baseline/inference/uma16_spread8.json
python3 -m research_baseline.inference spatex scene8k.wav out/target.wav --geometry scene.json --azimuth 90
```

The N01 A1 channel comparison uses fixed playback-programme labels for 111 eligible 100 ms bins. It reports silent hypotheses on quiet single-speaker bins and mapped speaker hits during overlap for hardware channels 7 and 15. The four bins with no labelled participant are scored separately from speech. [Channel comparison](../audit/uma16-inference-20261203/channel-control/paired.json) · [Selection and inputs](../audit/uma16-inference-20261203/channel-control/PROTOCOL.md)

**UMA16 input.** RECOVER-16 records 16 channels at 16 kHz in S32_LE WAV chunks. Use a decoded WAV for archived WavPack chunks. Channel indices in the CLI are **zero-based**. The mono models take one explicit hardware channel. LS-EEND also converts that channel to 8 kHz PCM16 with FFmpeg soxr. PhaseCoder takes three to eight distinct channels in the order supplied. SPATEX accepts two to eight selected channels, resampled together to 8 kHz floating-point PCM with soxr. When the geometry JSON includes hardware indices, the CLI checks their order. Channel 7 in the mono examples is illustrative. The PhaseCoder example converts RECOVER-16's one-based SPREAD8 list to CLI indices and uses its centred planar coordinates in metres, with z = 0. Directions are in the array frame. Record the channel selection, rig orientation and chunk time offset when comparing sessions. Every call starts a new recording, including speaker labels and gain history. The N01 A1 replay measured cold CPU latency and output coverage on captured audio. Transfer accuracy and cross-chunk identity remain open. [Replay metrics](../audit/uma16-inference-20261203/metrics.json) [Capture format](../../../uma16-data-gen/README.md) · [Subset order](../../../uma16-data-gen/recover16/features.py) · [Rig coordinates](../../../uma16-data-gen/recover16/qc.py) · [SPREAD8 geometry](inference/uma16_spread8.json)

The dataset-name ASR commands print the evaluation command and evidence. Add `--run` for the selected installation. Dixtral Table 3 requires oracle speaker conditioning. [Cutset contracts](inference/cutset.py)

For a new recording, the DiCoW WAV command runs the v3.3 model on the selected channel with a supplied RTTM. Use `estimated` for a diarizer output and `oracle` for reference activity. The RTTM recording ID must equal the WAV stem and the channel field must be 1. The result maps the original speaker IDs to the native timestamped token strings. On 16 seconds of N01 A1, the CPU adapter transcribed two estimated speakers in 61.61 seconds (cold RTF 3.85, peak RSS 4.30 GiB). This measures decoding with precomputed activity. The inference demo's cached local Transformers compatibility change and model hash are in the run receipt. [Measured run](../audit/uma16-inference-20261203/dicow.json)

The Dixtral WAV command accepts the same activity contract and returns English text per original speaker ID. It uses the pinned Dixtral_QA release with the demo's target-speaker prompt. The common CLI produced the same two transcripts as the standalone adapter on N01 A1 in 44.40 seconds (cold RTF 2.78, peak RSS 8.88 GiB). Both recording runs used estimated activity. [CLI timing](../audit/uma16-inference-20261203/dixtral-cli.json) · [Checkpoint and native transcripts](../audit/uma16-dixtral-followup/README.md)

**Prepared input.** Omit `--uma16-channels` for a WAV already in the model's format below. Spatial inputs require a JSON object with `mic_xyz` shaped as one ordered `[x, y, z]` row per WAV channel after selection, in metres. SPATEX also accepts its release's optional binary `mic_mask`. Use a whitespace-free WAV stem for RTTM recording IDs. RTTMs retain native frame boundaries, including final-frame padding. An empty RTTM represents zero detected turns.

### Contracts and measured costs

RTF is elapsed processing time divided by input audio duration. The GPU measurements below come from archived RTX 5080 runs. Board samples include other board allocations and can miss short peaks. Allocator peaks, process GPU memory and host RSS measure different quantities. These measurements describe the named benchmark paths. CPU speed and peak RSS of this CLI on full UMA16 sessions are unmeasured. [Timing scopes, hardware and per-run sources](../evidence/inputs/research-benchmark-facts-20261130.json)

| Model and checkpoint | Input, oracle information and output | Context and limits | Measured resource evidence |
|---|---|---|---|
| Community-1 · `3533c8cf` | Mono 16 kHz → speaker RTTM. Automatic count, no oracle or geometry. | Offline whole-recording clustering. The segmentation model covers three local speakers in 10 s, two simultaneous. | AMI SDM GPU RTF 0.0555–0.0567 excluding load. Fresh-sample board 3,195–3,197 MiB. [Checkpoint and approved conditions](BASELINE_CARDS.md) |
| DiariZen s80-md · `6285693d` / v2 · `027b3e22`, with WeSpeaker embedding | `diarizen` / `diarizen-v2`. Mono 16 kHz → RTTM. Automatic clustering, no oracle or geometry. | Offline, 16 s windows. Local overlap limit 2 / 4. Configured clustering range 1–20. Release batch 32, torch 2.8 in the scored installations. | GPU pipeline RTF about 0.021–0.026. Board 13,749 MiB on AMI sample, up to 14,052 MiB on v2 VoxConverse. [Single-file runner](../recipes/ami.py) · [Checkpoint locks](../locks/hub.json) |
| Nemotron-3 · `52a43267`, .nemo SHA-256 `867c53f5…` | Mono 16 kHz → RTTM from NeMo's single-file API. Eight arrival-ordered tracks, 10 ms posterior grid, no oracle or geometry. | File-level API with chunked model inference. Input buffers 30.4 / 1.04 / 0.64 / 0.32 s, default 30.4. Compute latency is additional. At most eight speakers in total. | AMI single-stream GPU step RTF 0.0031 / 0.019 / 0.025 / 0.040, process GPU memory about 1.5 GiB. At 30.4 s and feature budget 3000, the 16-meeting batch peaked at 5.62 GiB allocated. Literal card batching OOM on AMI, with a feature-probe peak near 21.44 GiB. [Streaming measurements](../evidence/inputs/nemotron-research-path-20261130.json) · [Official batching evidence](../evidence/inputs/nemotron-patch-diff-table-20261202.md) |
| LS-EEND AMI · `ami.ckpt` SHA-256 `5b1df8f0…` | Mono 8 kHz → RTTM. Four speaker posteriors by default, 100 ms grid, threshold strictly greater than 0.5, no median filtering, oracle inputs or geometry. | Release S=4. Select `--max-speakers 5` for the five-slot AMI run. Default whole-file decode. Use `--streaming` for the released recurrent decoder. The default WAV frontend reads float32. Select `--frontend kaldi-file` for the AMI plain-file reader’s float64 input and complete 100 ms intervals. Model look-ahead about 0.9 s plus 70 ms feature context. Trained for AMI headset mix. Distant-mic transfer is poor. The separate paper-faithful run uses SoX and S=5. | AMI CPU test-loop RTF 0.0225 in A, reviewer peak host RSS 5.17–5.29 GB on dev/test. [Research evidence](../evidence/inputs/lseend-research-20261130.json) · [Used RTTM adapter](lseend_to_rttm.py) |
| SPATEX variable-array · epoch 85, SHA-256 `99d87335…` | Prepared 2–8 mic, 8 kHz scene, ordered XYZ and one fixed **oracle azimuth** from +y toward +x, rounded internally to integer degrees. Output is a float WAV with the input channel count and length. | Offline extraction for one stationary target. Evidence covers generator scenes and measured-RIR mixtures. Real DICIT recordings passed 4/8. The UMA16 adapter requires an explicit channel subset, geometry and stationary target angle. Moving targets remain unvalidated. Author fixed-4 weights are unavailable. | Six-second, 2→8 mic GPU forward RTF 0.038→0.156, 2,149→6,797 MiB allocated. Memory grows roughly with mic count × duration². Four-mic CPU RTF 2.38 (2 s) / 3.60 (6 s), peak RSS 1,177 / 4,212 MiB. [Interface and cost measurements](../evidence/inputs/spatex-research-20261130.json) · [Real-recording check](../evidence/inputs/spatex-research-dicit-20261130.json) |
| PhaseCoder 6M · released v1 arrays at `7db2e47c`, restored with regenerated Orbax metadata | Three to eight ordered mics, 16 kHz and local XYZ → CSV with frame times, class, signed azimuth and gain. No target angle or VAD input. Class 37 gives a blank angle. | Single-source research condition, 4,000 samples / 33 STFT frames per 250 ms. Drops a partial tail. Frozen common gain uses 2 s / 10 s of past levels, capped at ±20 dB. The signed grid is inferred. High input levels can clip. Overlap, the 1.5M author weights and the full Gemma system have no validated localization route here. | MIRD CPU batch 1, warm median 13.6 ms/frame including gain (RTF 0.054). Historical 35-frame Track B run including startup and I/O was ~0.11. For cold CPU replay on UMA16, see the measured 16 s run. [Gain and holdout](../evidence/inputs/phasecoder-research-20261130.json) · [Frame timing](../evidence/inputs/spatex-mird-20261201.json) · [Weight file hashes](../locks/git-weights.json) |
| DiCoW v3.3 · `c34b64d9` | Evaluation cutset, mono 16 kHz plus per-target activity mask → timestamped speaker transcripts. Oracle condition supplies reference segments and identities. Predicted condition uses DiariZen RTTM IDs. No geometry. | Offline 30 s Whisper windows, beam 5 with CTC. One target per request, with a condition-specific recording roster. The WAV adapter uses supplied RTTM plus one selected channel. Measured UMA16 CPU RTF 3.85 with precomputed activity. | GPU trainer RTF 0.108–0.151 for decode, separate DiariZen cost. Board 13,365–15,437 MiB. [Full-condition runner](../tools/dicow_official_full.py) · [Predicted-segment driver](../tools/dicow_official_diar.py) |
| Dixtral_QA · `83d1ee56` | Scored LibriSpeechMix cutsets supply mono 16 kHz and **oracle speaker activity, identity and count** → per-speaker transcript without timestamps. No geometry. | Offline, greedy, up to 4,000 new tokens. Verified with 1–3 speakers. The WAV adapter supports supplied estimated activity. Measured UMA16 CPU RTF 2.78 with precomputed activity. | GPU trainer RTF 0.047–0.082. Sampled board 10,085 MiB is a lower bound on peak. [Scored ASR runner](../tools/run_dixtral_asr.py) · [Approved conditions](approved_scope.json) |

For recording-to-ASR workflows, pass `--clip-to-audio` to a diarizer to export speaker activity within the WAV sample extent. The default publishes native timing. In AISHELL-4, the native 2- and 4-speaker DiariZen runs for M_R003S05C01 extended 118 ms and 97 ms into padding. The recording-bounded exports passed the same activity parser used by DiCoW and Dixtral. [40 RTTM comparisons](../audit/resolution-20261207/diarization-rttm-archive.json)

### Neural parameters and checkpoint files

The counts come from the loaded neural modules, the restored 6M JAX parameter tree and the final independent 1.5M parameter archive. The diarization pipeline totals include segmentation and embedding. Checkpoint file bytes also include bundled PLDA, serialization overhead and any state stored inside the indicated checkpoint. The 6M size includes the reconstructed metadata used by the loader. The real Gemma E4B checkpoint is access-gated and has no local measurement. [Measurement code](../audit/uma16-inference-20261203/model_sizes.py)

| Model or component | Parameters | Checkpoint bytes |
|---|---:|---:|
| [Community-1](../audit/uma16-inference-20261203/size-community.json) | 8,107,601 | 32,820,977 |
| [DiariZen s80-md](../audit/uma16-inference-20261203/size-diarizen.json) | 76,087,406 | 304,979,988 |
| [DiariZen v2](../audit/uma16-inference-20261203/size-diarizen-v2.json) | 76,088,691 | 304,985,172 |
| [Dixtral_QA](../audit/uma16-inference-20261203/size-dixtral.json) | 4,676,609,024 | 9,353,339,528 |
| [DiCoW v3.3](../audit/uma16-inference-20261203/size-dicow.json) | 891,993,600 | 3,568,074,944 |
| [Nemotron-3](../audit/uma16-inference-20261203/size-nemotron.json) | 99,230,547 | 198,676,480 |
| [LS-EEND AMI](../audit/uma16-inference-20261203/size-lseend.json) | 11,183,616 | 49,977,074 |
| [SPATEX variable-array 85.pt](../audit/uma16-inference-20261203/size-spatex.json) | 4,567,660 | 18,513,888 |
| [SPATEX fixed-4 independent 750-step training checkpoint](../audit/uma16-inference-20261203/size-spatex-fixed4.json) | 4,567,660 | 55,564,355 |
| [PhaseCoder 6M restored v1](../audit/uma16-inference-20261203/size-phasecoder.json) | 6,138,437 | 32,247,865 |
| [PhaseCoder 1.5M independent 103,433-step parameters](../audit/uma16-inference-20261203/size-phasecoder-1p5m.json) | 1,533,253 | 6,156,144 |

### Official evaluation and stored results

Official channel choices are corpus-specific. For example, AMI SDM uses Array1-01, and AMI IHM uses a headset mix. The frozen Community-1 AliMeeting condition uses channel index 1. The Nemotron AliMeeting Far research evaluation uses channel index 0 by convention. The SPATEX author evaluator has separate 9–10-mic conditions beyond the public eight-slot extraction interface. The frozen commands for Community-1, DiariZen, DiCoW and Dixtral are in the manifest. Nemotron, LS-EEND, SPATEX and PhaseCoder have separate condition and component records, including mismatches and missing author weights. For example, PhaseCoder's paper-faithful RAW condition uses native levels, and the single-file interface offers both native level (`--gain raw`) and the frozen research gain (`--gain causal`, default). No official score or UMA16 quality estimate is produced by the single-file CLI. [Frozen commands](BASELINES_FROZEN.json) · [Paper-faithful results by component](paper_faithful/FINAL_MODEL_TABLE_20261202.csv) · [Per-model evidence and commands](../RESEARCH_BASELINE_STATUS.md)

The existing common diarization benchmark reads stored RTTMs or Community-1 benchmark JSON. The SA-ASR adapter reads per-session score files from the DiCoW and Dixtral runners. Use these for comparisons over shared evaluation material. [Diarization readers and scorer](diarization_benchmark.py) · [SA-ASR adapter](saasr_common.py) · [Common ASR table](saasr/README.md)

Run `python3 -Bm unittest -v research_baseline.inference.test_inference` from `own/baseline` for CPU dispatch and contract checks using the local archive. The tests exercise the two DiariZen checkpoints, all four Nemotron buffers, an LS-EEND headset-mix prefix, PhaseCoder frame decoding, SPATEX waveform parity with the archived release CLI, and rejected inputs.

## Status after the independent audit (2026-11-28 23:40 KST)

**pyannote Community-1 is BASELINE READY (6 conditions, re-audited 2026-11-29; `audit/reaudit-community/`).**
**Dixtral is BASELINE READY (LibriSpeechMix 1/2/3, re-audited 2026-11-29; `audit/reaudit-dixtral/`).** The package is not final
for the other models. An independent audit (`audit/*/FINDINGS.md`) found false or
premature PASS verdicts in all five models that were frozen at 19:34. The frozen manifest of that time is kept in
`research_baseline/history/BASELINES_FROZEN-20261128-1934-pre-audit.json` and is superseded. Strict PASS, recounted from scratch,
is 6 of 149 conditions, all pyannote Community-1. The remediation of every Critical and Major finding is in `audit/REMEDIATION.md`.

| model (checkpoint) | status | Strict PASS | why not more |
|---|---|---|---|
| pyannote Community-1 | candidate, awaiting re-audit | 6 (AMI SDM/IHM, AISHELL-4, AliMeeting, VoxConverse, AVA-AVD) | RAMC withdrawn: reference chosen after the scores |
| DiariZen s80-md, s80-md-v2 | PROVISIONAL | 0 (10 inside the tolerance) | scored at batch 4, not the release's 32; v2 AISHELL-4 INVALID; RAMC withdrawn |
| LS-EEND (AMI checkpoint) | INVALID as claimed | 0 | the released `metrics.py` fails all three AMI rows |
| DiCoW v3.3 | PROVISIONAL | 0 (14 inside the tolerance) | modified trees under torch 2.8.0; official-tree equivalence only on samples |
| Dixtral (Dixtral_QA) | PROVISIONAL | 0 (3 inside the tolerance) | single process instead of torchrun x8, equivalence untested |

Readiness is computed, never written by hand (`tools/status_levels.py`, `research_baseline/approved_scope.json`). Decisions taken
after a result was known are listed with their evidence in `research_baseline/post_hoc_decisions.json`, and only those with
score-independent official evidence are adopted.

## What is frozen

`BASELINES_FROZEN.json` (`python3 tools/reproduce.py --freeze`) records, per model:
- the source commit;
- the checkpoint revision;
- the lock files of both installations and of the official reference environment, with their SHA-256;
- the SHA-256 of every script the commands run;
- the exact commands;
- every condition in scope, with published and measured values.

Sources: `locks/sources.json`; checkpoints: `locks/hub.json`, `locks/direct.json`; environments: `locks/environments/`.

## Reproducing

    python3 tools/reproduce.py --baselines                 # reuse verification (see below)
    python3 tools/reproduce.py --baselines --fresh-sample  # fresh inference on a representative sample per model
    python3 tools/reproduce.py MODEL --setting [--dry-run] # one model, its card's setting only

- **Reuse verification.** Every runner checks the hashes of the stored inputs and outputs of its scored folders, finishes
  interrupted work and re-scores. On a checkout without outputs the same command runs the full inference.
- **Fresh sample.** `tools/fresh_sample_check.py` starts each runner from nothing on a representative sample, in a new folder
  `outputs/fresh-sample-<time>/`, and compares the result with the stored scored outputs. Evidence goes to
  `evidence/inputs/fresh-sample-check-<time>.json`.

Each change from the official code or environment is listed on the model's card, with the controlled experiment that shows it
leaves the output unchanged. These changes are memory-forced batch sizes, CUDA-CTC and memory edits in DiCoW, and an
environment newer than the release where the release cannot run on the RTX 5080.

Fresh-sample result (2026-11-28 17:25-17:52, `evidence/inputs/fresh-sample-check-20261128-1725.json`, `-1747.json`). Corrected after the audit:
- the 17:25 file contains a failed Dixtral check (returncode 1, no rows), re-run at 17:47 with the right sample;
- coverage is one sample per model, in installation A only, so "every inference path" overstated it. The corpus-specific input paths were not exercised: AliMeeting channel 1, AVA excerpts, the DiCoW DiariZen-segment path.
The fresh outputs themselves were genuine new inference and matched the stored outputs.
- pyannote AMI SDM EN2002a: RTTM byte-identical.
- LS-EEND IS1009a: logits identical.
- DiariZen s80 and v2, EN2002b: RTTMs byte-identical.
- DiCoW, LibriSpeechMix-2 recordings 256-511: 256/256 speaker batches with identical input tensors, settings and tokens.
- Dixtral, LibriSpeechMix-2 recordings 32-63: 64/64 hypothesis and reference files byte-identical.

Reuse result (2026-11-28 18:06-18:12, `evidence/inputs/reproduce-baselines-reuse-20261128-1812.log`): all 59 commands of the
five models finished with exit 0. Corrected after the audit: the DiariZen and Community-1 runners return early without
re-scoring, and DiCoW printed only "nothing left". Only LS-EEND and RAMC re-ran a scorer, so this run is not a re-scoring of the
package. The "43 metric rows unchanged" claim is not shown by the cited log.
Before this run the 20 lossless mono inputs of the registered `sox -R` AISHELL-4 runs were missing. `sox -R` is repeatable, so
they were regenerated and accepted only where both recorded SHA-256 matched (20/20,
`evidence/inputs/restore-repeatable-mono-20261128.json`).

## Acceptance test

    python3 tools/acceptance_test.py    # no GPU, no lease

The test checks:
- every hash in `BASELINES_FROZEN.json` against the file on disk;
- every checkpoint file against `locks/hub.json` and `locks/direct.json`;
- every environment against its lock file;
- the results tables' own verification of every scored folder (completeness, output hashes, recomputed DiCoW, Dixtral and
  LS-EEND scores);
- a re-score of DiariZen (official dscore) and pyannote (benchmark CSV, and RTTMs within their 1 ms rounding bound);
- the master-table rows of every frozen condition.

Corrected after the audit (audit/machinery C1, M1, M6). The 18:28 run cited here before (98/100) is not the latest: the 19:38 run
(`evidence/inputs/acceptance-test-20261128-1938.json`) passed 110 of 115 checks and exited 1. The test is being repaired:
- it accepted failed fresh-sample evidence;
- it re-scored RAMC against a different reference than the one the PASS used;
- it allowed an RTTM bound wider than the tolerance.
No acceptance result counts until the repaired test, its negative tests and the independent re-audit pass.

Every condition of the zero-cost scope that does not pass is listed in `REMAINING_CONDITIONS.md`, with its measured values,
cause and resume command.

## Not in the package

Each item below keeps its measured results, the exact blocker and what would remove it.
- **Nemotron 3 Diarization:** Strict PASS in both pinned stacks on 11 conditions, but only 4 of the 12 far-field ones.
  - Blocker: on AMI and AliMeeting, the card's command needs 15.7-15.8 GiB for one batched STFT, more than this 15.44 GiB GPU
    (`evidence/inputs/nemotron-card-stft-memory.json`). So its equivalence with the scored `max_batch_dur=3000` runs is shown
    only on a 4-meeting subset.
  - Scheduled: the card's command in both stacks. NOTSOFAR-1 runs as it is; AMI and AliMeeting use a unified-memory allocator,
    gated by a smoke test and a bitwise end-to-end control (PROTOCOL.md "Nemotron: the card's command on a 16 GB GPU").
  - Needed for approval: a far-field setting inside the tolerance in both stacks with the card's command.
- **SPATEX:** independent reproduction only. Scenes rebuilt with the released builder and the seed rule recovered from the demo
  audio reproduce the authors' first-release per-scene results within 0.003 on the means. The scenes are equal to the
  authors' up to PCM16 rounding, not byte-identical.
  - Needed: the authors' saved test sets `data/Testset/seg_2s/{1_4ch_fixed,3_var_match,4_var_unmatch}`, or their SHA-256 and
    the generation environment (`AUTHOR_REQUESTS.md`, not sent).
- **PhaseCoder:** the released spatial encoder (checkpoint and loader) is verified. Table 1 cannot be scored.
  - Needed: the RSL2019 dev list, the speech-frame rule, the LOCATA lists, the coordinate and azimuth-decoding conventions
    and the 4-channel `RSL_100_210_F001_30.wav`, or the evaluation script (`AUTHOR_REQUESTS.md`, not sent).
  - The full system with Gemma 3n is not released.
- **MOSS and ArrayDPS:** excluded by the user.

Details are in `BASELINE_CARDS.md` and `../missing_assets.md`.
