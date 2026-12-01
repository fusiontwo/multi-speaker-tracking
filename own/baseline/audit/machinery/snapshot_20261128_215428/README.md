# Research baseline package (frozen 2026-11-28)

Five official models, six checkpoints, each reproduced with the authors' code, checkpoint, data and protocol in two independent
installations ("Strict PASS": every published metric of the condition inside the registered tolerance, 0.10 for DER/WER/CER %,
0.01 for MAE). A model is listed only for the exact setting on its card in `BASELINE_CARDS.md`.

| model (checkpoint) | setting | Strict PASS (A = B) | common table |
|---|---|---|---|
| pyannote Community-1 | default pipeline, speakers estimated, one channel | 7 (AMI SDM/IHM, AISHELL-4, AliMeeting, VoxConverse, RAMC, AVA-AVD) | `DIARIZATION.md` |
| DiariZen s80-md, s80-md-v2 | release pipeline, speakers estimated, first channel | 6 + 7 | `DIARIZATION.md` |
| LS-EEND (AMI checkpoint) | online, 8 kHz headset mix, at most 4 speakers | 3 | `DIARIZATION.md` |
| DiCoW v3.3 | oracle or DiariZen segments; AMI SDM/IHM-mix, LibriSpeechMix 1-2 speakers | 8 | `saasr/summary.csv` |
| Dixtral (Dixtral_QA) | oracle segments; LibriSpeechMix 1-3 speakers | 3 | `saasr/summary.csv` |

Judgment-dependent passes are named on the cards (scorer resolution, reference identification, the registered fixed-seed
AISHELL-4 conversion, the publisher's VoxConverse audio).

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

Fresh-sample result (2026-11-28 17:25-17:52, `evidence/inputs/fresh-sample-check-20261128-1725.json`, `-1747.json`): every
inference path reproduced its stored scored output from nothing.
- pyannote AMI SDM EN2002a: RTTM byte-identical.
- LS-EEND IS1009a: logits identical.
- DiariZen s80 and v2, EN2002b: RTTMs byte-identical.
- DiCoW, LibriSpeechMix-2 recordings 256-511: 256/256 speaker batches with identical input tensors, settings and tokens.
- Dixtral, LibriSpeechMix-2 recordings 32-63: 64/64 hypothesis and reference files byte-identical.

Reuse result (2026-11-28 18:06-18:12, `evidence/inputs/reproduce-baselines-reuse-20261128-1812.log`): all 59 commands of the
five models finished with exit 0. All 43 metric rows of the frozen conditions are unchanged.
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

Run 2026-11-28 18:28 (`evidence/inputs/acceptance-test-20261128-1828.json`): 98/100 checks passed. The two failures are the
RTTM re-score of pyannote MSDWild, a condition that does not pass (23.305 against the benchmark's in-memory 23.416, both
outside 22.8 ± 0.1). They are recorded on its card.

Every condition of the zero-cost scope that does not pass is listed in `REMAINING_CONDITIONS.md`, with its measured values,
cause and resume command.

## Not in the package

Each item below keeps its measured results, the exact blocker and what would remove it (8 models in scope, 5 ready).
- **Nemotron 3 Diarization:** Strict PASS in both pinned stacks on 11 conditions, but only 4 of the 12 far-field ones.
  - Blocker: on AMI and AliMeeting, the card's command needs 15.7-15.8 GiB for one batched STFT, more than this 15.44 GiB GPU
    (`evidence/inputs/nemotron-card-stft-memory.json`). So its equivalence with the scored `max_batch_dur=3000` runs is shown
    only on a 4-meeting subset.
  - Scheduled: the card's command in both stacks. NOTSOFAR-1 runs as it is; AMI and AliMeeting use a unified-memory allocator,
    gated by a smoke test and a bitwise end-to-end control (PROTOCOL.md "Nemotron: the card's command on a 16 GB GPU").
  - Needed for READY: a far-field setting inside the tolerance in both stacks with the card's command.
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
