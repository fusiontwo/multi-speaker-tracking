# Baseline cards (status 2026-11-30 09:50 KST)

An independent audit by four reviewers who took no part in the work (`audit/*/FINDINGS.md`) found false or premature PASS verdicts.
This card set is rewritten from the corrected master table; the remediation of every finding is tracked in `audit/REMEDIATION.md`,
and the pre-audit cards are kept in `research_baseline/history/BASELINE_CARDS-20261128-1940-pre-audit.md`.

**pyannote Community-1 is BASELINE READY** for the 6 conditions of its approved scope (computed 2026-11-29 00:58).
**Dixtral is BASELINE READY** for the 3 conditions of its approved scope (computed 2026-11-29 02:28).
**DiariZen (s80-md and s80-md-v2, approved together) is BASELINE READY** for the 10 conditions of its approved scope (computed 2026-11-29 13:13).
**DiCoW v3.3 is BASELINE READY** for the 8 conditions of its approved scope (computed 2026-11-30 09:43; the bindings of the three
models above were re-confirmed by the same re-audit after the DiCoW round changed the verdict code). The other models are not yet
approved. Readiness is computed (`tools/status_levels.py` from `research_baseline/approved_scope.json`). It
requires three things: every condition of the model's approved scope is Strict PASS, none is PROVISIONAL, and an independent re-audit
has passed (`audit/REAUDIT.json`, bound to the model's master rows, its scope entry and the verdict code).

**Strict PASS: 35 of 149 conditions (35 of the 81 in the zero-cost scope), as computed by `tools/status_levels.py`;** per model in
`evidence/status-levels-by-model.csv`. A DiCoW condition is PASS only from its official records, which the verdict code checks end
to end against the stored outputs, including the release's 8-process batching (launcher records, PROTOCOL.md 2026-11-29 00:08 and
17:18; amendments v3-v6 of 2026-11-30).
Per-condition status is in `master_evaluation.csv`:
- `status`;
- `audit_verdict`: INVALID = an earlier PASS rested on an error and is now a mismatch; PROVISIONAL = inside the tolerance, but the
  equivalence or the official basis is not shown;
- `post_hoc_decisions` and `protocol_verified`: decisions taken after a result was known, in `research_baseline/post_hoc_decisions.json`.

Strict PASS still means: official code, checkpoint, data and protocol, every published metric of the condition within the
registered tolerance (0.10 for %, 0.01 for MAE) in two installations. Any deviation from the release must be hardware-forced and
shown output-equivalent on the whole condition, not on a sample.

## pyannote Community-1 — BASELINE READY (6 Strict PASS)
- Version: `pyannote/speaker-diarization-community-1` @ 3533c8cf, pyannote-audio a1ed3bb (tag 4.0.0, unmodified); environments
  `community` / `community-independent` (torch 2.8.0+cu128).
- Setting: default pipeline, number of speakers estimated, offline, one channel per recording as the authors' benchmark reads it;
  DER with collar 0 and overlap scored, the official benchmark's in-memory `DiarizationErrorRate`.
- Strict PASS (A = B):
  - no post-hoc decision: AMI SDM 19.909, AMI IHM 17.049, VoxConverse 11.143 (card 19.9 / 17.0 / 11.2). The VoxConverse input is
    the publisher's audio, whose PCM equals the inference input on 232/232 files.
  - input definition changed after a failing score, adopted because the authors' published benchmark posteriors identify it (disclosed in
    `post_hoc_decisions.json`): AISHELL-4 11.691 (channel 0; the downmix gave 11.211), AliMeeting 20.321 (channel 1; channel 0
    gave 21.147), AVA-AVD 44.611 (container-timestamp excerpts; sample-index windows gave 45.263).
- Withdrawn from the approved scope: RAMC, PROTOCOL_UNVERIFIED. The publisher RTTM gives 20.633 / 20.633 against 20.8. The earlier
  PASS counted a two-participant reference chosen after both scores were known, whose link to this release is inferred
  (audit/machinery M1). An author question is prepared.
- Not passing: MSDWild 23.416 against 22.8; Ego4D awaits the free licence.
- Independent re-audit (fresh context, 2026-11-29 00:18): all 6 conditions VERIFIED, no Critical or Major finding on a condition
  (`audit/reaudit-community/VERDICT.json`, `FINDINGS.md`). Its package-level Major PF1 (the master's `dataset_verified` and
  `independent_inference_verified` columns were read off the PASS status) is fixed in `tools/publish_protocol_audit.py`: they now
  say verified only for conditions an independent re-audit lists as VERIFIED.
- Disclosed after the re-audit (minor, score-neutral, both shown by the auditor):
  - AISHELL-4 run A switched mid-run to channel-0 WAVs decoded from the same FLAC (`outputs/community-benchmark-aishell4/microphone1-transport.json`).
    The audio samples are identical on 20/20 recordings, and B ran with `--microphone1-wav` from the start.
  - VoxConverse run B is stitched from interrupted CPU attempts (99 recordings) and a GPU run (133). The stitching is exact.
  - The AliMeeting reference is DiariZen's recipe RTTM (blob-equal at DiariZen 844f5555), a third-party conversion that agrees with
    the authors' 2023 per-file results.
- Approval record:
  - the re-auditor's binding entry `audit/REAUDIT.json` (written by the auditor, 2026-11-29 00:55);
  - new inference from an empty folder on every corpus input path, all RTTMs byte-identical to the scored ones
    (`evidence/inputs/fresh-sample-check-20261129-0007.json`): AMI SDM EN2002a, IHM IS1009a, AISHELL-4 L_R004S01C01, AliMeeting
    channel 1 R8005_M8009_MS802, VoxConverse fuzfh, AVA-AVD 2qQs3Y9OJX0_c_01;
  - the frozen manifest `research_baseline/BASELINES_FROZEN.json` (`python3 tools/reproduce.py --freeze`).
- Use as a research baseline: offline (the whole recording is seen), one input channel per recording as listed above, number of
  speakers estimated, no oracle information. Compute: GPU inference about 3.5 min per AliMeeting meeting next to another job
  (about 55 min on CPU).
- Common protocol: `DIARIZATION.md`.

## DiariZen s80-md / s80-md-v2 — BASELINE READY (10 Strict PASS)
- Version: DiariZen 844f5555 (unmodified), checkpoints `BUT-FIT/diarizen-wavlm-large-s80-md` @ 6285693d and `-s80-md-v2` @ 027b3e22,
  embedding `pyannote/wespeaker-voxceleb-resnet34-LM`; environments `diarizen-gpu` (A) / `diarizen-independent` (B), torch 2.8.0+cu128.
- Setting: the release's own inference batch 32 (`config.toml`, no override; `recipes/remediation_diarizen_batch32.sh` ->
  `recipes/ami.py`), the official `DiariZenPipeline`, dscore. The earlier batch-4 runs are history.
- Strict PASS, A = B exactly (RTTMs byte-identical in all 10 pairs):
  - s80-md: AMI SDM 13.987, AliMeeting 12.485, NOTSOFAR-1 SC 17.888, MSDWild few.val 15.580, VoxConverse v0.3 9.187
    (paper 14.0 / 12.5 / 17.9 / 15.6 / 9.2);
  - v2: AMI SDM 13.921, AliMeeting 10.745, NOTSOFAR-1 SC 16.728, MSDWild few.val 15.749, VoxConverse v0.3 9.162
    (paper 13.9 / 10.8 / 16.7 / 15.8 / 9.1).
- Independent re-audit (fresh context, phases 1 and 2, 2026-11-29): VERIFIED 10/10, 0 Critical, 0 Major
  (`audit/reaudit-diarizen/VERDICT.json`, `FINDINGS.md`); the binding is in `audit/REAUDIT.json`.
- New inference from an empty folder on the batch-32 path: AMI SDM EN2002b, both checkpoints, RTTMs byte-identical
  (`evidence/inputs/fresh-sample-check-20261129-1301.json`).
- What the approval covers, and what it does not: the 10 values come from the released code and checkpoints, but three points
  are not a complete match of an officially specified protocol. They are part of the approved scope as disclosed here:
  - Environment (hardware-forced, re-audit CF2): torch 2.8.0 / Python 3.12 instead of the release's torch 2.1.1 / Python 3.10,
    which has no sm_120 kernels for this GPU. Equivalence between the two versions is shown on CPU samples only, not on the
    full conditions.
  - NOTSOFAR-1 reference (post-hoc decision `diarizen-nsf-challenge-reference`): chosen after the score against the raw
    annotations (s80 20.480, v2 19.314) was known. Its basis is independent of the score: it is the official NOTSOFAR challenge
    evaluation reference (Microsoft's annotations with the CHiME-8 normalization of `chime-utils`, `notsofar1.py`), and it equals
    DiariZen's released training RTTMs on 526/526 sessions; the re-audit accepts it on that basis. Inferred, not shown: that the
    meeting-level reference applies to each single-channel device.
  - Scoring of NOTSOFAR-1, MSDWild and VoxConverse (re-audit CF7): the release publishes no scoring command for these corpora.
    Its recipe scores only AMI, AliMeeting and AISHELL-4 (`recipes/diar_ssl/run_stage.sh:85-91`: dscore, collar 0, no UEM). The
    same setting is applied here to the other three, from the first run on, so their scoring is our extension, not an official
    protocol. The MSDWild v2 PASS depends on it: with a whole-recording UEM, MSDWild v2 would be 15.694 (0.106 from 15.8, outside
    the tolerance) and s80 15.523 (inside), because the output extends about 21 s past the audio end; NOTSOFAR-1 and
    VoxConverse move by less than 0.005.
- Use as a research baseline: offline, single channel, up to 4 (v2) / 2 (s80-md) overlapping speakers per local window; batch 32
  needs the 16 GB GPU alone (about 13.5 GB with `expandable_segments`).
- Withdrawn from the approved scope:
  - v2 AISHELL-4, INVALID: the earlier PASS rested on a fixed SoX seed registered after the clock-seeded independent run had failed.
  - s80 AISHELL-4, MISMATCH: the clock-seeded pair is 9.824 / 9.984 against 9.8; of 8 dither draws, 5 are inside.
  - RAMC (both checkpoints), PROTOCOL_UNVERIFIED: the publisher RTTM gives 11.516 / 11.474 against 11.0 (reason as Community-1).
  - DIHARD3: licensed data (BLOCKED_ACCESS).

## LS-EEND (AMI checkpoint) — INVALID as claimed; 0 Strict PASS
- Official scorer restored: the released `metrics.py` with 10 ms labels. This is the README's "4. Evaluation" step, which also sets
  no collar and no median filter for AMI; the first author confirms it in FS-EEND issue #5 (2023-10-26).
- AMI eval 21.213, dev 21.568, test with oracle SAD 17.597 (paper 20.76 / 20.97 / 16.66): MISMATCH in both installations.
- Withdrawn: the earlier PASSes counted the test step's 100 ms `preliminary_DER` (20.736 / 21.050 / 16.654). That count was adopted
  in commit eec25f943 after the results were known, because it matched the paper (audit/diarization C1). It is kept only as an
  unscored intermediate diagnostic.
- Oracle SAD also runs a locally patched `sad_post_process.py` (line 61 changes the label resolution).
- Author question prepared: which scorer produced Table VII.

## DiCoW v3.3 — BASELINE READY (16 Strict PASS)
- Version: `BUT-FIT/DiCoW_v3_3` @ c34b64d9; the release's code TS-ASR-Whisper 4f100c0, untouched, exported twice
  (`src/ts-asr-pristine-4f100c039dd1` for A, `-b` for B; every file equal to the commit's blob, nothing else but bytecode); the
  release's pinned torch 2.7.0 stack in two separately built environments, `dicow-official-torch270` (A) and `-b` (B), which share
  no file (both venvs run the one base CPython 3.11 interpreter, as every venv does).
- Setting: the release's decode profile `+decode=dicow_v3_beam_joint` (`_diar` for DiariZen segments), per-device eval batch 2,
  ONE `src/main.py` process over each whole condition (`tools/dicow_official_full.py`); tcpWER with a 5 s collar is main.py's own
  result. DiariZen segments come from the release's driver (`utils/diarizen_diar.py`, `BUT-FIT/diarizen-wavlm-large-s80-md`
  @ 6285693d, hub config batch 32, then `utils/prepare_diar_cutset_from_rttm_dir.py`) run in each installation, labels used as
  written.
- Strict PASS (A = B, every recording of the condition; tcpWER %, paper value in brackets):

  | condition | A = B | under the release's 8-process batching (a / b) |
  |---|---|---|
  | AMI SDM, oracle | 14.430 [14.5] | 14.434 / 14.434 (last batch differs, re-scored) |
  | AMI SDM, DiariZen segments | 18.581 [18.6] | 18.582 / 18.582 (re-scored) |
  | AMI IHM-mix, oracle | 10.983 [11.0] | 10.983 / 10.983 (re-scored, same count) |
  | AMI IHM-mix, DiariZen segments | 15.256 [15.2] | even item count: the same batches |
  | LibriSpeechMix 1 speaker, oracle | 1.696 [1.7] | even item count |
  | LibriSpeechMix 1 speaker, DiariZen segments | 1.773 [1.8] | identical last batch |
  | LibriSpeechMix 2 speakers, oracle | 2.144 [2.1] | even item count |
  | LibriSpeechMix 2 speakers, DiariZen segments | 3.089 [3.1] | identical last batch |

- Launcher (hardware-forced: the release decodes with `torchrun --nproc-per-node=8`). The measurement is the single-process run;
  the release's 8-process batch split (accelerate 1.8.1 / transformers 4.55, files byte-identical to a real 8-process run, and
  re-run in both environments by the independent re-audit) differs from it only in the last batch of an odd item count. That
  batch was decoded by the official process for every odd condition and installation, and every 8-process value is inside the
  tolerance (`evidence/inputs/dicow-launcher-batch[-b]-*.json`, `evidence/inputs/dicow-launcher-rule-basis-20261130.json`).
- Independent re-audit (fresh context; `audit/reaudit-dicow/`, phases 1, 2a, 2b): VERIFIED, all eight conditions (`audit/reaudit-dicow/VERDICT.json`, 2026-11-30); the binding is in `audit/REAUDIT.json`. It verified every value
  from the stored outputs, the references against the official sources (AMI: every ref.json equal to the EMMA reference, EMMA's
  own evaluator gives the official counts; LibriSpeechMix: the official lists) and the audio digests. Its seven Major findings
  on the approval code (DC-M1..M3, P2A-M1..M2, P2B-M1, P2B2-M1) were fixed before approval (amendments v3-v6), and v7 made the
  reader of audited conditions robust (PROTOCOL.md 2026-11-30).
- New inference from empty folders (official tree, installation a, LibriSpeechMix 2): 16 recordings oracle, the same with
  DiariZen segments, and the segment driver on 4: all 100 compared files byte-identical
  (`evidence/inputs/fresh-sample-check-20261130-0912.json`).
- Limitations and disclosed points:
  - AMI SDM DiariZen segments: the registered target is the paper's Table 1 value 18.6 (set 2026-11-26, before any score). The
    checkpoint card's "Performance Snapshot" says 18.7; against 18.7 the measured 18.581 is outside the tolerance (0.119). This
    PASS holds against the paper value only.
  - AMI DiariZen-segment drivers: run with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (hardware-forced: batch 32 runs out
    of the 16 GB otherwise; the approved DiariZen measurement uses the same setting); captured from each running driver
    (`evidence/inputs/dicow-official-diarizen-driver-allocator-20261130.json`). The first attempts failed (kept as
    `*-failed-oom-20261130-0210.json`). LibriSpeechMix drivers ran without it.
  - The segment driver runs in the DiariZen environments `diarizen-gpu` / `diarizen-independent`, which share 26,518 files as hard
    links: driver A = B is a repetition, not two independent installations (the DiCoW decode installations are independent).
    torch 2.8 in those environments (the release's 2.1.1 has no RTX 5080 kernels) needs a checkpoint-type allowlist shim
    (`locks/dicow-diarizen-driver-overlay-sitecustomize.py`).
  - Roster precondition: the official measurement tools read the earlier modified-tree scored folders as each condition's
    recording list before they decode (they refuse otherwise). No PASS check reads them; a fresh checkout needs them first (the
    modified-tree worker is the first command), and the table build still asserts on some modified-tree history records (it fails
    closed, never a false PASS). For the same roster precondition, the freeze and acceptance also check the modified source trees
    (`src/ts-asr`, `-cuda-ctc`, `-compact-ctc`) and their environments `dicow-paper` / `dicow-independent` as part of the package.
    The modified-tree runs (torch 2.8, local trees) are history only.
  - LibriSpeechMix and LibriMix: the release's manifest preparation writes cuts in a non-repeatable order (a thread pool), so the
    authors' exact batch pairing is unknown; the measurement uses the prepared manifest's order (one-process and 8-process agree on
    it, as above).
  - Disclosed post-hoc decision (research_baseline/post_hoc_decisions.json): AMI SDM DiariZen segments use the DiariZen RTTM labels
    directly, as the official `diarize.sh` does.
  - Outside the approved scope, measured on the same official path (2026-11-30 / 12-01, re-audited 2026-12-01,
    audit/reaudit-dicow-20261201/VERDICT.json): LibriSpeechMix 3 speakers, Libri2Mix clean and both, Libri3Mix clean, oracle and
    DiariZen segments (all 8 inside the tolerance in A and B, A = B; all even item counts, so the 8-process value equals the
    one-process value). They count in the master-table total; the approved scope stays the 8 conditions above. NOTSOFAR-1 and Libri3Mix both:
    no official measurement (incomplete rosters).
- Use as a research baseline: offline target-speaker ASR, one channel, oracle or DiariZen segments, beam 5 with CTC joint
  decoding, about 13 GB of GPU memory for the official decode (both GPU leases).

## Dixtral — BASELINE READY (3 Strict PASS)
- Version: `BUT-FIT/Dixtral_QA` @ 83d1ee56, Dixtral 5f5a57f (unmodified), the release's pinned runtime (torch 2.10.0+cu128). These
  are Table 3's "QA+Summ ft" row (`docs/dixtral.pdf`), evaluated with the release's `+decode=qa_ft` (`configs/decode/qa_ft.yaml`).
- Strict PASS (A = B, byte-identical files): LibriSpeechMix 1 / 2 / 3 speakers 2.154 / 3.103 / 5.604 (paper 2.2 / 3.1 / 5.6),
  oracle segments, cpWER, all 2620 recordings per split.
- Launcher (hardware-forced: the release's `torchrun --nproc-per-node=8` would need 8 copies of the 9.3 GB model). The single
  process is shown equivalent on every split:
  - a real 8-process `torchrun` of the official data path (CPU, gloo, only generate stubbed): every batch the 8 ranks feed the
    model is byte-identical to a batch the control decodes; padding copies are discarded by the official first-occurrence rule
    (`evidence/inputs/dixtral-torchrun-datapath-*.json`);
  - the 8 rank shards decoded on the GPU by the official code: 2620/2620 hypothesis and reference files per split byte-identical
    to the scored run (`evidence/inputs/dixtral-launcher-control-*.json`);
  - not measured, code argument only: GPU rank placement and the NCCL gather (no DDP wrapper in evaluation, `synced_gpus=False`).
- Independent re-audit (fresh context, 2026-11-29): VERIFIED 3/3, no Critical or Major finding (`audit/reaudit-dixtral/VERDICT.json`).
  The binding is in `audit/REAUDIT.json`.
- New inference from an empty folder (README command path): LibriSpeechMix-2 recordings 32-63, all files byte-identical
  (`evidence/inputs/fresh-sample-check-20261129-0201.json`).
- Disclosed (minor, from the re-audit):
  - installation B shares 17,581 package files with A as hard links (contents verified);
  - the official manifest preparation writes cuts in a non-repeatable order, so the authors' batch pairing is unknowable for
    LibriSpeechMix 1 and 3 (effect small against the tolerance margin);
  - the control's shards pair cuts differently from the literal ranks, with identical batches;
  - the scored runs load the checkpoint through a different path than the README command, with no output effect (CPU rebuild).
- Use as a research baseline: oracle speaker segments, offline, one far-field channel, beam 1, up to 4000 new tokens; about 9.6 GB
  of GPU memory.
- The master notes of these rows do not cite the launcher evidence above (re-audit minor; values unaffected).
- Not in scope: NOTSOFAR-1 24.3 and AMI 19.4 (MISMATCH in A), Mixer 6 (licensed), the NSF-QA tasks (judge or unpublished
  assets).

## Not in any approved scope

### Nemotron 3 Diarization — PROVISIONAL (11 conditions inside the tolerance in both pinned stacks)
- Why PROVISIONAL (audit/notready N1):
  - Every scored run passes `max_batch_dur=3000` instead of the card's 36000, and equivalence was shown on one 4-meeting batch only.
    On that batch, composition alone moves DER by 0.26 points.
  - The earlier sentence "so the change is output-neutral" is withdrawn.
- Judgment (N2): the AliMeeting near-field headset mix is built here as the equal-weight mean; the card does not publish its mix.
- Memory: under the card's value, one batched STFT of the first AMI or AliMeeting sub-batch needs 15.7-15.8 GiB, more than the GPU's
  15.44 GiB.
- Resolution, scheduled (PROTOCOL.md "Nemotron: the card's command on a 16 GB GPU"): the card's command in both stacks.
  NOTSOFAR-1 runs as it is; AMI and AliMeeting run under a unified-memory allocator. The gates are an allocator smoke test,
  default-vs-unified-memory controls and one representative run first.
- Inside the tolerance, PROVISIONAL: AMI headset mix at 4 latencies; AliMeeting near at 1.04 / 0.64 / 0.32 s; AliMeeting far at
  30.4 / 1.04 / 0.32 s; AMI SDM at 30.4 s. Confirmed failures (9) are unchanged.

### SPATEX — BLOCKED (independent reproduction only)
- The authors' saved test sets are unpublished.
- 1_4ch_fixed and 3_var_match:
  - the released builder with the per-scene seed 42 + index (recovered from the published demo metadata) rebuilds scenes that equal
    the published demos up to PCM16 rounding;
  - the per-scene comparison is ID-aligned (500/500 equal IDs, microphone counts and keys). SI-SNRi agrees to a median 0.014 dB,
    but up to 1.47 dB on one scene, with 20 of 500 scenes beyond 0.1 dB;
  - matched dITD 6.26 against 6.00 comes from 14 GCC-PHAT near-ties, each reproducing the authors' value when one pair (two in one
    scene) moves to its second peak.
- 4_var_unmatch: the microphone counts match 500/500, but the random microphone coordinates do not. The published unmatched demo is
  off by up to 0.14 m and matches only with the authors' coordinates, so these are not the authors' scenes. (Corrected: an earlier
  line blamed microphone counts.)
- The GPU environment is torch 2.8.0, not the release's pins.

### PhaseCoder — BLOCKED
- Released: the 6M spatial encoder. The full system with Gemma 3n is not released.
- Table 1 needs the RSL2019 dev list, the speech-frame rule, the LOCATA lists, the coordinate and decoding conventions, and, for 3 of
  the 7 conditions, the unreleased 1.5M checkpoint. The README's loader cannot read `checkpoints/v1` as released.
- The official checkout carries uncommitted edits (`jnp.repeat` → `jnp.tile`) that change outputs; scored diagnostics restore the
  released code (`recipes/phasecoder_release_layout.py`).
- Author requests are prepared, not sent (`AUTHOR_REQUESTS.md`).

### MOSS, ArrayDPS
- Excluded by the user.
