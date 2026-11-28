# Evidence by model (compiled 2026-11-29 00:00 KST from files on disk, tables regenerated about 00:11; no new GPU run, no new audit)

`.artifacts` = `/home/yereum/speech-official-XyMSS1`. Every hash below was recomputed on disk at 23:58-00:00 (`sha256sum`,
`git rev-parse HEAD`, `git status --porcelain`, `git diff --stat HEAD`), not copied from a report. Per-condition results with
their scored folders are in the tables at the end, generated directly from `master_evaluation.csv`.

The four kinds of evidence are kept apart in every section:
- **Official paper reproduction**: official code and weights, full split, official scorer, environments A and B.
- **Equivalence of a modified path**: needed only where a deviation from the release is hardware-forced.
- **New-inference check**: fresh inference into an empty folder on a representative sample.
- **Research-baseline approval**: computed by `tools/status_levels.py` from `research_baseline/approved_scope.json`; needs an
  independent re-audit (`audit/REAUDIT.json`).

## Summary

| model | official reproduction (Strict PASS / conditions) | modified-path equivalence | new-inference check | BASELINE READY |
|---|---|---|---|---|
| pyannote Community-1 | 6 / 12 (AMI SDM, AMI IHM, AISHELL-4, AliMeeting ch1, VoxConverse, AVA-AVD) | not needed (official code unmodified) | all 6 corpus input paths byte-identical (`evidence/inputs/fresh-sample-check-20261129-0007.json`) | **yes, 2026-11-29 01:20** (re-audit VERIFIED, acceptance 0 approved-scope failures) |
| DiariZen s80-md / v2 | 0 / 16 (10 PROVISIONAL, inside tolerance at batch 4) | not pursued: the official batch 32 is run instead | EN2002b both checkpoints | no |
| Nemotron 3 | 0 / 32 (scored runs used max_batch_dur 3000) | allocator equivalence only (unified memory vs PyTorch's allocator): cu12 PASSED, cu13 pending repeat | none | no |
| LS-EEND | 0 / 17 (AMI: MISMATCH with the official metrics.py) | loader patch, not proven on the whole condition | IS1009a logits | no |
| DiCoW v3.3 | 0 / 20 (modified-tree results are history) | not pursued: the unmodified official tree runs instead | LSMix-2 256 batches (modified tree, superseded) | no |
| Dixtral | 1 / 10: LSMix-1 Strict PASS at 00:05 (launcher evidence complete); LSMix-2, LSMix-3 PROVISIONAL until their GPU controls finish | launcher (1 GPU instead of torchrun x8): data path measured on all 3 splits; GPU control LSMix-1 passed, 2 and 3 running | LSMix-2 group-00032 | no |
| SPATEX | 0 / 12, BLOCKED: the authors' test sets are unpublished | – | – | no |
| PhaseCoder | 0 / 7, BLOCKED: evaluation lists, conventions and the 1.5M checkpoint are unpublished | – | – | no |

## pyannote Community-1

1. **Code**: https://github.com/pyannote/pyannote-audio, commit a1ed3bb0440d33d18622e1cb6b138431cfaf4f7a (tag 4.0.0), from
   `locks/sources.json`. Checkout `.artifacts/src/community`: HEAD = a1ed3bb, clean (0 modified files). At run time
   `recipes/community_benchmark.py:244-252` asserts that the imported `pyannote/audio/__main__.py` is byte-equal to the git blob
   at that commit.
2. **Checkpoint**: https://huggingface.co/pyannote/speaker-diarization-community-1, revision 3533c8cf8e369892e6b79ff1bf80f7b0286a54ee
   (`locks/hub.json`). On disk, `.artifacts/models/community/`:
   - `segmentation/pytorch_model.bin`: 7ad24338d844fb95985486eb1a464e32d229f6d7a03c9abe60f978bacf3f816e;
   - `embedding/pytorch_model.bin`: 6f10ff60898a1d185fa22e1d11e0bfa8a92efec811f11bca48cb8cafebefd929;
   - `plda/plda.npz`: 9b77bcd8…, and `plda/xvec_transform.npz`: 325f1ce8… (lock).
   All equal the lock.
3. **Command**:
   - Official: the model card's `Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")` and the release's benchmark
     (`pyannote.audio.__main__`).
   - Actual, e.g. `.artifacts/outputs/community-benchmark-sdm/command.json`:
     `env/community/bin/python recipes/community_benchmark.py sdm <out>`.
   - The only differences: a local checkpoint path (offline), a pyannote.database registry per corpus, and the corpus input
     definitions AISHELL-4 channel 0, AliMeeting `--alimeeting-channel 1` and AVA-AVD `--ava-excerpts`. These were adopted after
     failing scores, on the authors' published posteriors: `research_baseline/post_hoc_decisions.json`.
   - Raw outputs per run: `<out>/Eval<corpus>.SpeakerDiarization.Benchmark.test.csv`, plus the RTTM folder.
   - Noted for the re-audit: AISHELL-4 B ran with `--microphone1-wav`, A without
     (`.artifacts/outputs/community-benchmark{,-independent}-aishell4/command.json`).
4. **Modifications**: none to the official code. Environments `env/community`, `env/community-independent` (torch 2.8.0+cu128).
5. **Data / split / scorer**: `evidence/inputs/pyannote-scorer-protocol.json`, `community-benchmark-protocol-first-divergence.json`,
   `community-msd-vox-protocol.json`; references, UEMs and lists per condition in the `evidence_path` column (table below).
6. **Results**: table below. 6 Strict PASS (A = B): 19.909 / 17.049 / 11.691 / 20.321 / 11.143 / 44.611 against
   19.9 / 17.0 / 11.7 / 20.3 / 11.2 / 44.6.
7. **Blocking READY**:
   - the independent re-audit (running; `audit/reaudit-community/`);
   - the verifier repair: the reviewer's harness `audit/reaudit-verifiers/harness-output.txt` found 40 of 41 cases bypassing the
     verifiers at 23:18;
   - the new-inference check on the corpus-specific inputs (AISHELL-4 ch0, AliMeeting ch1, AVA excerpts), about 0.3 GPU-h.
8. **GPU left**: about 0.3 h (that check).

## DiariZen s80-md and s80-md-v2

1. **Code**: https://github.com/BUTSpeechFIT/DiariZen, commit 844f5555b0a98acd0931511fc641a8c5b8ba92c7. `.artifacts/src/diarizen`:
   HEAD = 844f5555, clean. The official scorer is `.artifacts/src/diarizen/dscore/score.py`.
2. **Checkpoints**:
   - BUT-FIT/diarizen-wavlm-large-s80-md @ 6285693d, `pytorch_model.bin` 0252b5d9…a675;
   - BUT-FIT/diarizen-wavlm-large-s80-md-v2 @ 027b3e22, 689a10f0…196b;
   - the embedding pyannote/wespeaker-voxceleb-resnet34-LM @ 837717dd, 366edf44…3c56.
   On disk = lock.
3. **Command**:
   - Official: the hub card's `DiariZenPipeline.from_pretrained(<id>)`, then `diar_pipeline(wav)`, scored by dscore with collar 0.
   - Actual: `recipes/ami.py <model> <corpus> <out>` builds `DiariZenPipeline(<local checkpoint dir>, <embedding>,
     config_parse=None)`, i.e. the checkpoint's own `config.toml` (`recipes/ami.py:80-95`), and scores with the release's
     `dscore/score.py --collar 0` (`recipes/ami.py:259-266`).
   - Every scored run so far passed `--diarizen-batch 4`, overriding the config's 32 (`recipes/ami.py:85-88`). That is the
     PROVISIONAL cause.
   - Running next: `recipes/remediation_diarizen_batch32.sh`, the same command without the override, both installations.
4. **Modifications**: none to the code. torch 2.8.0 because the release's torch 2.1.1 has no kernels for this GPU
   (hardware-forced).
5. **Data / scorer**: `evidence_path` column. NOTSOFAR-1 reference rebuilt from the official annotations with the CHiME-8 normalization of `chime-utils`
   (disclosed: `post_hoc_decisions.json`, `diarizen-nsf-challenge-reference`).
6. **Results**: table below. 10 inside the tolerance at batch 4 (PROVISIONAL). AISHELL-4 is a MISMATCH (clock-seeded SoX
   dither, all 8 draws in the master notes). RAMC is PROTOCOL_UNVERIFIED.
7. **Blocking READY**: the batch-32 runs of the 10 approved conditions in A and B, then the re-audit.
8. **GPU left**: about 17.6 h. Estimate from the measured batch-4 durations in each `recordings.json`: s80 5.1 h and v2 3.7 h for
   A, the same again for B.

## Nemotron 3 Diarization

1. **Code**: https://github.com/NVIDIA-NeMo/Speech, commit 9b3fd8024303b2605990f4d07b86a43c204e32bb. `.artifacts/src/nemotron`:
   HEAD = 9b3fd80, clean. Script `examples/speaker_tasks/diarization/neural_diarizer/e2e_diarize_speech.py`.
2. **Checkpoint**: https://huggingface.co/nvidia/Nemotron-3-Diarization @ 52a43267, `Nemotron-3-Diarization.nemo`
   867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d. On disk = lock.
3. **Command**:
   - Official: the card's command (`.artifacts/models/nemotron/README.md:193-204`), `pretrained_name=nvidia/Nemotron-3-Diarization
     dataset_manifest=… batch_size=32 collar=0 precision=bf16 compile_encoder=false spkcache_len=264 spkcache_update_period=300
     fifo_len=40 chunk_len=340 chunk_right_context=40`.
   - Scored (`.artifacts/outputs/nemo-official-cu13-sdm-30.4/command.json`): the same plus `model_path=<local .nemo>`,
     `ignore_overlap=false`, `max_batch_dur=3000` (card default 36000), `chunk_left_context=0`, and output paths.
   - The max_batch_dur change is the PROVISIONAL cause. Under the card's value one batched STFT needs 15.7-15.8 GiB, more than
     the GPU's 15.44 GiB (`evidence/inputs/nemotron-card-stft-memory.json`).
   - Running: the card's command with a unified-memory allocator (`tools/nemo_managed.py`, `tools/nemo_managed_alloc.c`); the
     official code is unchanged.
4. **Modifications**: none to the code. The only change is where PyTorch allocates (the allocator).
5. **Data / scorer**: `evidence/inputs/nemo-nsf-mhm-protocol.json`, `nemo-first-score-card-dependencies.json`, `evidence_path`
   column. AliMeeting near is built as an equal-weight mix, which the card does not publish (disclosed judgment).
6. **Results**: table below. 11 inside the tolerance in both stacks at 3000 (PROVISIONAL); 9 MISMATCH.
7. **Equivalence evidence (exact scope)**:
   - allocator smoke test: `evidence/inputs/nemotron-managed-allocator-smoke-cu12.json` passed (bitwise STFT, mel and GEMM;
     allocator call counters > 0; an 18 GiB oversubscribed sum). The cu13 run (`…-cu13.json`) was stopped by the swap guard
     before any comparison; it is repeated once (`PROTOCOL.md`, 23:36 registration).
   - controls on AMI SDM 30.4 s, whole test set, bitwise equal to the scored run with both allocators:
     `nemotron-card-control-{default,managed}-cu12-sdm-30.4.json` and `…-default-cu13-sdm-30.4.json`. cu13 managed is pending
     the repeat.
   - full-batch feature equivalence: cu12 passed on AMI SDM, AliMeeting far, NOTSOFAR, IHM; cu13 pending
     (log `.artifacts/logs/remediation-gpu-queue.log`).
   - This shows the allocator does not change outputs. The card-command runs themselves (the official full-batch evaluation)
     have not run yet.
8. **Blocking READY**:
   - the card-command runs in both stacks inside the tolerance (`recipes/remediation_gpu_queue.sh` "nemotron representatives",
     "card runs"; `recipes/remediation_gpu_followup.sh`);
   - no approved scope has been defined for Nemotron yet;
   - the re-audit.
   GPU left: about 2 h. The stored full-condition runs take minutes: the AMI SDM 30.4 s control took 18 s of decode.

## LS-EEND (AMI checkpoint)

1. **Code**: https://github.com/Audio-WestlakeU/FS-EEND, commit adcdde13. `.artifacts/src/lseend`: HEAD = adcdde13, 2 files
   modified (item 4).
2. **Checkpoint**: Google Drive id 1Zbc-8fXr_9kydjYS5SAeIaYDr6O1Ik74 (the README link), `ami.ckpt`
   5b1df8f050faabda0432a650567c0e4db9826e54ba7d709677bfe3e62db5a73e. On disk = `locks/direct.json`.
3. **Command**:
   - Official, README steps 3-4 (`.artifacts/src/lseend/LS-EEND/README.md:20-35`): `train_dia_fintun_real.py --configs …infer.yaml
     --test_from_folder …`, then `gen_h5_output.py`, then `metrics.py` (no collar, no median filter for AMI).
   - Actual: `.artifacts/outputs/lseend-native-{test,dev}` (A) and `lseend-native-independent-*` (B), scored with the released
     `metrics.py`.
4. **Modifications**:
   - `train_dia_fintun_real.py`: the checkpoint loader. The released code loads `ckpt["state_dict"]`, but the release file has
     no such key; the decoder keys are renamed as the release's own streaming entry point does.
   - `sad_post_process.py:61`: one commented-out line restored (`label = label[::subsampling]`), oracle-SAD rows only.
   - Neither is shown output-equivalent on the whole condition.
5. **Data**: AMI mixed headset at 8 kHz. The authors' 8 kHz files and conversion recipe are not identified (the master
   root_cause column).
6. **Results**: AMI eval 21.213, dev 21.568, test with oracle SAD 17.597, dev with oracle SAD 17.922 (paper 20.76 / 20.97 / 16.66 /
   16.74), A = B, MISMATCH with the official metrics.py. Recorded as is.
7. **Blocking READY**: MISMATCH under the official scorer, with the cause unconfirmed (the 8 kHz data). An author question is
   prepared, not sent.
8. **GPU left**: 0 (no run is pending that could change the verdict).

## DiCoW v3.3

1. **Code**: https://github.com/BUTSpeechFIT/TS-ASR-Whisper, commit 4f100c039dd14e4a329afb9e5159eba70bd634aa. The baseline path
   is `.artifacts/src/ts-asr-pristine-4f100c039dd1` (A) and `…-b` (B). Both are 82 files, all equal to the commit's git blobs,
   none extra, none missing (recomputed with `git hash-object` at 23:59). The modified trees `ts-asr`, `ts-asr-compact-ctc`,
   `ts-asr-cuda-ctc` are history only.
2. **Checkpoint**: https://huggingface.co/BUT-FIT/DiCoW_v3_3 @ c34b64d9, `model.safetensors`
   73dee45746bb4a6e5e99d8553f582a70b21b6f1499dea68433d6a7178eb4183b. On disk = lock.
3. **Command**:
   - Official: `sbatch scripts/submit_slurm.sh +decode=dicow_v3_beam_joint[_diar]`, which runs
     `torchrun --standalone --nnodes=1 --nproc-per-node=8 src/main.py "$@"` (`scripts/submit_slurm.sh:34`).
   - Actual official runs (`tools/dicow_official_tree_check.py`): `env/dicow-official-torch270/bin/python src/main.py
     +decode=dicow_v3_beam_joint[_diar] model.whisper_model=<local> data.eval_cutsets=[<manifest>] training.do_train=false
     training.decode_only=true`, in one process.
   - **Launcher difference, found during this compilation**: the release decodes with 8 processes at per-device batch 2. The
     pinned transformers 4.55.0 / accelerate 1.8.1 deal batches round-robin and fill an incomplete last batch with input 0. The
     evaluation keeps the first occurrence (`src/utils/evaluation.py:257-260`).
     - LibriSpeechMix 1 and 2 have 2,620 and 5,240 speaker inputs (even): one process sees exactly the 8-process batches.
     - AMI SDM and IHM-mix have 63 speaker inputs (odd): under 8 GPUs, input 62 is decoded paired with input 0, here alone.
     - Effect on 1 of 63 inputs: not yet measured.
4. **Modifications**: none on the baseline path. Environments are pinned torch 2.7.0
   (`locks/environments/dicow-official-torch270-b.txt`; B built with copied files, `evidence/inputs/dicow-official-torch270-b-build.json`).
5. **Data / scorer**: manifests from mt-asr-data-prep 276833f; main.py's own MeetEval tcpWER with a 5 s collar. Paths in the
   `evidence_path` column.
6. **Results**:
   - Official-tree checks so far are samples only (32 recordings or 1 AMI session), byte-identical to the modified tree:
     `evidence/inputs/dicow-official-tree-torch270-*.json`.
   - No whole-condition official result yet. The 14 values inside the tolerance (table) come from the modified trees: PROVISIONAL,
     history.
7. **Blocking READY**:
   - official A and B decodes of the 8 approved conditions;
   - for AMI, the batch [62, 0] decoded once in its 8-process composition;
   - the re-audit.
8. **GPU left**: about 60 h, the largest item.
   - Oracle conditions, 4 per installation: ~15 h × 2 = ~30 h. Extrapolated from the official-tree checks: AMI 13.4 min per
     meeting, LSMix-2 5.9 min per 32 recordings, LSMix-1 3 min per 32.
   - DiariZen-segment conditions: the official driver `utils/diarizen_diar.py` (about 2 h per installation) plus decodes of the
     same size: ~30 h.

## Dixtral (Dixtral_QA)

1. **Code**: https://github.com/BUTSpeechFIT/Dixtral, commit 5f5a57f1b99cea3d5cb3bedd80f0efd470b0e453. `.artifacts/src/dixtral`:
   HEAD = 5f5a57f, clean. Every decode records `source_modified: false` (`<attempt>/runtime.json`).
2. **Checkpoint**: https://huggingface.co/BUT-FIT/Dixtral_QA @ 83d1ee56. `model-00001-of-00002.safetensors`
   ed7c357a…63ca and `model-00002-of-00002.safetensors` 341e1387…ff50. On disk = lock.
3. **Command**:
   - Official: `sbatch ./scripts/submit_slurm.sh +decode=…`, i.e. `torchrun --nproc-per-node=8 src/main.py`
     (`.artifacts/src/dixtral/scripts/submit_slurm.sh:34`).
   - Actual: `recipes/dixtral_asr.sh <cutset> <out>`, which runs the same `src/main.py +decode=qa_ft` in one process on the
     pinned torch 2.10.0+cu128 runtime.
4. **Modifications**: none to the code. Launcher: 1 process instead of 8; hardware-forced, since 8 copies of the 9.3 GB model
   cannot share 16 GB.
5. **Data**: `evidence/inputs/dixtral-asr-protocol.json` (manifest SHA-256, cut counts, paper PDF SHA-256).
6. **Results**: LSMix 1 / 2 / 3: 2.154 / 3.103 / 5.604 (paper 2.2 / 3.1 / 5.6), A = B; PROVISIONAL only for the launcher.
   AMI 19.685 and NOTSOFAR 25.677: MISMATCH (A).
7. **Equivalence evidence (exact scope)**:
   - Data path, measured with a real `torchrun --nproc-per-node=8` on CPU (gloo) of the official `main.py`, with only the model's
     generate stubbed: `evidence/inputs/dixtral-torchrun-datapath-lsmix-{1,2,3}.json` (tool `tools/dixtral_torchrun_datapath/`).
     - For 1310 / 2620 / 3930 batches, the inputs the model receives (features, ids, masks, `stno_mask`, labels, generate settings)
       are byte-identical to the batches the control decodes.
     - The real launcher's padding copies of batches 0-5 are discarded by the first-occurrence rule.
     - No hypothesis comes from a differently composed batch.
   - GPU decodes: `evidence/inputs/dixtral-launcher-control-dixtral-asr-torch210-lsmix-1-primary.json`. 8 rank shards decoded
     by the official code; 2620/2620 hypothesis and reference files are byte-identical to the scored single-process run. LSMix-2
     and LSMix-3 are running (`.artifacts/logs/remediation-gpu-followup.log`).
   - Not covered, code argument only:
     - that rank placement does not change a batch's GPU output (no DDP wrapper in eval, `generate` with `synced_gpus=False`,
       `transformers/trainer_seq2seq.py:305-306`);
     - the NCCL gather.
   - Probe, not a split of the paper: AMI SDM, with 423 speaker inputs (odd), would differ in its last batch under 8 GPUs; the
     mechanism is shown on the first 21 cuts of lsmix-3
     (`evidence/inputs/dixtral-torchrun-datapath-lsmix-3-first21-probe.json`).
8. **Blocking READY**: the LSMix-2 and LSMix-3 controls (running, about 1 GPU-h), the verifier repair and the re-audit.

## SPATEX

1. **Code**: https://github.com/Wenanzhi/SPATEX, commit 9d0cd2d5. `.artifacts/src/spatex`: clean.
2. **Checkpoint**: `checkpoints/spatex_variable.pt` in the repository (git blob 379699dc),
   99d873350c1346f6ded2bb1fc45c055381412b8f2d1bf1f2e4f2f7324896d815. On disk = lock.
3-5. Released builder and evaluator. Scenes rebuilt with the seed recovered from the demo metadata equal the authors' only up to
   PCM16 rounding, so this is an independent reproduction (`evidence/inputs/spatex-golden-comparison.json`,
   `spatex-demo-lsb-rounding.json`).
6. **Results**: table below. 4ch fixed SI-SNRi 13.213 (paper 12.9); 2-8 matched 14.414 (14.23).
7. **Blocking**: the authors' test sets `data/Testset/seg_2s/*` are unpublished. Request drafted, not sent:
   `research_baseline/AUTHOR_REQUESTS.md`.
8. **GPU left**: 0. The 2 h of SPATEX GPU runs were removed from the queue on 2026-11-29 00:00 (blocked on assets).

## PhaseCoder

1. **Code**: https://github.com/google-deepmind/phasecoder, commit 7db2e47c. `.artifacts/src/phasecoder` carries 2 modified files:
   - `checkpoint_utils.py`: the README loader cannot read `checkpoints/v1` (missing Orbax `_METADATA`); it is read with
     tensorstore and the names, shapes and dtypes are checked;
   - `phasecoder_model.py`: `jnp.repeat` → `jnp.tile` and a positional-encoding extension. These change outputs.
   Scored diagnostics restore the release code (`recipes/phasecoder_release_layout.py`).
2. **Checkpoint**: `checkpoints/v1` in the repository (`locks/git-weights.json`).
3-6. No condition can be scored: the RSL2019 dev list, the speech-frame rule, the LOCATA lists and the azimuth convention are
   unpublished, and the 1.5M checkpoint is unreleased (`research_baseline/AUTHOR_REQUESTS.md` items 1-9).
7. **Blocking**: the same; the full system with Gemma 3n is not released.
8. **GPU left**: 0.

## GPU-hours left (00:00), by model and step

| model | step | est. GPU-h | why it is needed |
|---|---|---:|---|
| Dixtral | launcher control LSMix-2, LSMix-3 (running) | 1 | the official launcher (8 GPUs) cannot run here; this covers the GPU side of every batch |
| Nemotron | allocator steps, then the card command in both stacks (cu12: main queue; cu13: follow-up) | 2 | the scored runs used 3000; the card command is the official evaluation |
| pyannote | new-inference check on the corpus-specific inputs | 0.3 | a READY condition never exercised on AliMeeting ch1 / AVA / AISHELL-4 |
| DiariZen | batch 32, 5 corpora × 2 checkpoints × A, B | 17.6 | the scored runs used batch 4; the config's 32 is the official setting |
| DiCoW | official tree, 4 oracle conditions × A, B | 30 | no whole-condition official result exists |
| DiCoW | official DiariZen driver + decode, 4 conditions × A, B | 30 | the same, for the estimated-diarization rows |
| DiCoW | AMI batch [62, 0] in its 8-process composition (cut list [EN2002c (3 speakers), TS3003d, EN2002a]), SDM and IHM-mix | 0.5 | the only batch where one process differs from the release's launcher |
| total | | about 81 | |

What the queue no longer contains:
- modified-tree DiCoW decodes (stopped 2026-11-28 23:27);
- SPATEX GPU runs (removed 00:00).

No queued step re-runs a verified result. Nothing equates a path that will not be used:
- the Nemotron controls test only the allocator;
- the DiCoW comparison with the modified tree is kept only as a by-product field.

## Every condition (generated from master_evaluation.csv at about 00:11)

#### pyannote Community-1

| dataset | condition | metric | paper | A | B | status | scored folders / evidence (first 2) |
|---|---|---|---:|---:|---:|---|---|
| AMI test | sdm | DER_percent | 19.9 | 19.9086 | 19.9086 | PASS | `.artifacts/outputs/community-benchmark-sdm`<br>`.artifacts/outputs/community-benchmark-independent-sdm` |
| AMI test | ihm | DER_percent | 17.0 | 17.0485 | 17.0485 | PASS | `.artifacts/outputs/community-benchmark-ihm`<br>`.artifacts/outputs/community-benchmark-independent-ihm` |
| AISHELL-4 test | microphone 1, collar 0, overlap incl | DER_percent | 11.7 | 11.6911 | 11.6911 | PASS | `.artifacts/outputs/community-benchmark-aishell4`<br>`.artifacts/outputs/community-benchmark-independent-aishell4` |
| AliMeeting test channel 1 | collar 0, overlap included | DER_percent | 20.3 | 20.3208 | 20.3208 | PASS | `.artifacts/outputs/community-benchmark-alimeeting-channel1`<br>`.artifacts/outputs/community-benchmark-independent-alimeeting-channel1` |
| VoxConverse v0.3 test | collar 0, overlap included | DER_percent | 11.2 | 11.1428 | 11.1428 | PASS | `.artifacts/outputs/community-benchmark-voxconverse`<br>`.artifacts/outputs/community-benchmark-independent-voxconverse` |
| MSDWild few.val | collar 0, overlap included | DER_percent | 22.8 | 23.4161 | 23.4161 | MISMATCH | `.artifacts/outputs/community-benchmark-msdwild`<br>`.artifacts/outputs/community-benchmark-independent-msdwild` |
| RAMC test | collar 0, overlap included | DER_percent | 20.8 | 20.6332 | 20.6332 | PROTOCOL_UNVERIFIED | `.artifacts/outputs/community-benchmark-ramc`<br>`.artifacts/outputs/community-benchmark-independent-ramc` |
| AVA-AVD test | collar 0, overlap included | DER_percent | 44.6 | 44.6106 | 44.6106 | PASS | `.artifacts/outputs/community-benchmark-ava-excerpts`<br>`.artifacts/outputs/community-benchmark-independent-ava-excerpts` |
| CALLHOME Part 2 | collar 0, overlap included | DER_percent | 26.7 | – | – | BLOCKED_ACCESS | `evidence/inputs/callhome/origin.json`<br>`evidence/ACCESS.md` |
| DIHARD 3 full | collar 0, overlap included | DER_percent | 20.2 | – | – | BLOCKED_ACCESS | `evidence/ACCESS.md`<br>`locks/dihard-catalog.json` |
| Ego4D dev | collar 0, overlap included | DER_percent | 46.8 | – | – | BLOCKED_ACCESS | `evidence/inputs/community-repere-ego4d-protocols.json`<br>`evidence/inputs/community-repere-ego4d-protocols.json` |
| REPERE phase2 | collar 0, overlap included | DER_percent | 8.9 | – | – | BLOCKED_ACCESS | `evidence/inputs/community-repere-ego4d-protocols.json`<br>`evidence/inputs/community-repere-ego4d-protocols.json` |

#### DiariZen

| dataset | condition | metric | paper | A | B | status | scored folders / evidence (first 2) |
|---|---|---|---:|---:|---:|---|---|
| AMI SDM | WavLM Large 80%, 16 s, 2-speaker ove | DER_percent | 14.0 | 13.9872 | 13.9872 | PROVISIONAL | `.artifacts/outputs/diarizen-gpu-batch4-sdm`<br>`.artifacts/outputs/diarizen-independent-sdm-3` |
| AMI SDM | WavLM Large 80%, 16 s, 4-speaker ove | DER_percent | 13.9 | 13.9212 | 13.9212 | PROVISIONAL | `.artifacts/outputs/diarizen-v2-sdm`<br>`.artifacts/outputs/diarizen-v2-independent-sdm` |
| AliMeeting test | WavLM Large 80%, 16 s, 2-speaker ove | DER_percent | 12.5 | 12.4854 | 12.4854 | PROVISIONAL | `.artifacts/outputs/diarizen-alimeeting`<br>`.artifacts/outputs/diarizen-independent-alimeeting` |
| AliMeeting test | WavLM Large 80%, 16 s, 4-speaker ove | DER_percent | 10.8 | 10.7450 | 10.7449 | PROVISIONAL | `.artifacts/outputs/diarizen-v2-alimeeting`<br>`.artifacts/outputs/diarizen-v2-independent-alimeeting` |
| AISHELL-4 test | WavLM Large 80%, 16 s, 2-speaker ove | DER_percent | 9.8 | 9.82408 | 9.98411 | MISMATCH | `.artifacts/outputs/diarizen-aishell4-sox`<br>`.artifacts/outputs/diarizen-independent-aishell4` |
| AISHELL-4 test | WavLM Large 80%, 16 s, 4-speaker ove | DER_percent | 10.1 | 10.0113 | 9.90600 | MISMATCH | `.artifacts/outputs/diarizen-v2-aishell4-sox`<br>`.artifacts/outputs/diarizen-v2-independent-aishell4` |
| NOTSOFAR-1 SC | WavLM Large 80%, 16 s, 2-speaker ove | DER_percent | 17.9 | 17.8882 | 17.8882 | PROVISIONAL | `.artifacts/outputs/diarizen-nsf`<br>`.artifacts/outputs/diarizen-independent-nsf` |
| NOTSOFAR-1 SC | WavLM Large 80%, 16 s, 4-speaker ove | DER_percent | 16.7 | 16.7290 | 16.7308 | PROVISIONAL | `.artifacts/outputs/diarizen-v2-nsf`<br>`.artifacts/outputs/diarizen-v2-independent-nsf` |
| MSDWild few.val | WavLM Large 80%, 16 s, 2-speaker ove | DER_percent | 15.6 | 15.5800 | 15.5800 | PROVISIONAL | `.artifacts/outputs/diarizen-msdwild`<br>`.artifacts/outputs/diarizen-independent-msdwild` |
| MSDWild few.val | WavLM Large 80%, 16 s, 4-speaker ove | DER_percent | 15.8 | 15.7492 | 15.7492 | PROVISIONAL | `.artifacts/outputs/diarizen-v2-msdwild`<br>`.artifacts/outputs/diarizen-v2-independent-msdwild` |
| DIHARD3 full | WavLM Large 80%, 16 s, 2-speaker ove | DER_percent | 14.5 | – | – | BLOCKED_ACCESS | `locks/dihard-catalog.json` |
| DIHARD3 full | WavLM Large 80%, 16 s, 4-speaker ove | DER_percent | 14.5 | – | – | BLOCKED_ACCESS | `locks/dihard-catalog.json` |
| RAMC test | WavLM Large 80%, 16 s, 2-speaker ove | DER_percent | 11.0 | 11.5161 | 11.5161 | PROTOCOL_UNVERIFIED | `.artifacts/outputs/diarizen-ramc`<br>`.artifacts/outputs/diarizen-independent-ramc` |
| RAMC test | WavLM Large 80%, 16 s, 4-speaker ove | DER_percent | 11.0 | 11.4743 | 11.4743 | PROTOCOL_UNVERIFIED | `.artifacts/outputs/diarizen-v2-ramc`<br>`.artifacts/outputs/diarizen-v2-independent-ramc` |
| VoxConverse v0.3 test | WavLM Large 80%, 16 s, 2-speaker ove | DER_percent | 9.2 | 9.18708 | 9.18708 | PROVISIONAL | `.artifacts/outputs/diarizen-voxconverse`<br>`.artifacts/outputs/diarizen-independent-voxconverse` |
| VoxConverse v0.3 test | WavLM Large 80%, 16 s, 4-speaker ove | DER_percent | 9.1 | 9.16202 | 9.16202 | PROVISIONAL | `.artifacts/outputs/diarizen-v2-voxconverse`<br>`.artifacts/outputs/diarizen-v2-independent-voxconverse` |

#### Nemotron 3

| dataset | condition | metric | paper | A | B | status | scored folders / evidence (first 2) |
|---|---|---|---:|---:|---:|---|---|
| DIHARD III | 30.4 s | DER_percent | 12.73 | – | – | BLOCKED_ACCESS | `locks/dihard-catalog.json` |
| DIHARD III | 1.04 s | DER_percent | 13.18 | – | – | BLOCKED_ACCESS | `locks/dihard-catalog.json` |
| DIHARD III | 0.64 s | DER_percent | 13.28 | – | – | BLOCKED_ACCESS | `locks/dihard-catalog.json` |
| DIHARD III | 0.32 s | DER_percent | 13.55 | – | – | BLOCKED_ACCESS | `locks/dihard-catalog.json` |
| CALLHOME-Part2 | 30.4 s | DER_percent | 9.1 | – | – | BLOCKED_ACCESS | `evidence/ACCESS.md` |
| CALLHOME-Part2 | 1.04 s | DER_percent | 10.29 | – | – | BLOCKED_ACCESS | `evidence/ACCESS.md` |
| CALLHOME-Part2 | 0.64 s | DER_percent | 10.66 | – | – | BLOCKED_ACCESS | `evidence/ACCESS.md` |
| CALLHOME-Part2 | 0.32 s | DER_percent | 11.32 | – | – | BLOCKED_ACCESS | `evidence/ACCESS.md` |
| AliMeeting Test Near | 30.4 s | DER_percent | 6.4 | 6.41006 | – | MISMATCH | `.artifacts/outputs/nemo-official-cu13-ali-near-30.4`<br>`evidence/inputs/nemo-count-region-matrix.json` |
| AliMeeting Test Near | 1.04 s | DER_percent | 6.59 | 6.58041 | 6.59584 | PROVISIONAL | `.artifacts/outputs/nemo-official-cu13-ali-near-1.04`<br>`.artifacts/outputs/nemo-official-cu12-ali-near-1.04` |
| AliMeeting Test Near | 0.64 s | DER_percent | 6.74 | 6.73753 | 6.71727 | PROVISIONAL | `.artifacts/outputs/nemo-official-cu13-ali-near-0.64`<br>`.artifacts/outputs/nemo-official-cu12-ali-near-0.64` |
| AliMeeting Test Near | 0.32 s | DER_percent | 7.19 | 7.20852 | 7.21274 | PROVISIONAL | `.artifacts/outputs/nemo-official-cu13-ali-near-0.32`<br>`.artifacts/outputs/nemo-official-cu12-ali-near-0.32` |
| AliMeeting Test Far | 30.4 s | DER_percent | 10.47 | 10.4731 | 10.4848 | PROVISIONAL | `.artifacts/outputs/nemo-official-cu13-ali-far-30.4`<br>`.artifacts/outputs/nemo-official-cu12-ali-far-30.4` |
| AliMeeting Test Far | 1.04 s | DER_percent | 10.8 | 10.8209 | 10.8376 | PROVISIONAL | `.artifacts/outputs/nemo-official-cu13-ali-far-1.04`<br>`.artifacts/outputs/nemo-official-cu12-ali-far-1.04` |
| AliMeeting Test Far | 0.64 s | DER_percent | 11.03 | 11.0197 | 11.0386 | MISMATCH | `.artifacts/outputs/nemo-official-cu13-ali-far-0.64`<br>`.artifacts/outputs/nemo-official-cu12-ali-far-0.64` |
| AliMeeting Test Far | 0.32 s | DER_percent | 11.6 | 11.6391 | 11.6280 | PROVISIONAL | `.artifacts/outputs/nemo-official-cu13-ali-far-0.32`<br>`.artifacts/outputs/nemo-official-cu12-ali-far-0.32` |
| AMI Test MHM | 30.4 s | DER_percent | 9.25 | 9.20002 | 9.24067 | PROVISIONAL | `.artifacts/outputs/nemo-official-cu13-ihm-30.4`<br>`.artifacts/outputs/nemo-official-cu12-ihm-30.4` |
| AMI Test MHM | 1.04 s | DER_percent | 9.48 | 9.51028 | 9.48696 | PROVISIONAL | `.artifacts/outputs/nemo-official-cu13-ihm-1.04`<br>`.artifacts/outputs/nemo-official-cu12-ihm-1.04` |
| AMI Test MHM | 0.64 s | DER_percent | 9.62 | 9.68980 | 9.60755 | PROVISIONAL | `.artifacts/outputs/nemo-official-cu13-ihm-0.64`<br>`.artifacts/outputs/nemo-official-cu12-ihm-0.64` |
| AMI Test MHM | 0.32 s | DER_percent | 10.05 | 10.0148 | 10.0448 | PROVISIONAL | `.artifacts/outputs/nemo-official-cu13-ihm-0.32`<br>`.artifacts/outputs/nemo-official-cu12-ihm-0.32` |
| AMI Test SDM | 30.4 s | DER_percent | 11.14 | 11.1104 | 11.1284 | PROVISIONAL | `.artifacts/outputs/nemo-official-cu13-sdm-30.4`<br>`.artifacts/outputs/nemo-official-cu12-sdm-30.4` |
| AMI Test SDM | 1.04 s | DER_percent | 12.8 | 12.8154 | 12.6974 | MISMATCH | `.artifacts/outputs/nemo-official-cu13-sdm-1.04`<br>`.artifacts/outputs/nemo-official-cu12-sdm-1.04` |
| AMI Test SDM | 0.64 s | DER_percent | 13.06 | 13.1759 | – | MISMATCH | `.artifacts/outputs/nemo-official-cu13-sdm-0.64`<br>`locks/ami-audio.json` |
| AMI Test SDM | 0.32 s | DER_percent | 12.95 | 13.3917 | – | MISMATCH | `.artifacts/outputs/nemo-official-cu13-sdm-0.32`<br>`locks/ami-audio.json` |
| NOTSOFAR1 MHM | 30.4 s | DER_percent | 6.77 | 6.84176 | 6.84176 | PROTOCOL_UNVERIFIED | `.artifacts/outputs/nemo-nsf-mhm-30.4`<br>`.artifacts/outputs/nemo-independent-nsf-mhm-30.4-tiled` |
| NOTSOFAR1 MHM | 1.04 s | DER_percent | 7.7 | 7.62326 | 7.62326 | PROTOCOL_UNVERIFIED | `.artifacts/outputs/nemo-nsf-mhm-1.04`<br>`.artifacts/outputs/nemo-independent-nsf-mhm-1.04` |
| NOTSOFAR1 MHM | 0.64 s | DER_percent | 7.99 | 8.09729 | 8.09729 | PROTOCOL_UNVERIFIED | `.artifacts/outputs/nemo-nsf-mhm-0.64`<br>`.artifacts/outputs/nemo-independent-nsf-mhm-0.64` |
| NOTSOFAR1 MHM | 0.32 s | DER_percent | 8.65 | 8.69976 | 8.69976 | PROTOCOL_UNVERIFIED | `.artifacts/outputs/nemo-nsf-mhm-0.32`<br>`.artifacts/outputs/nemo-independent-nsf-mhm-0.32` |
| NOTSOFAR1 SC | 30.4 s | DER_percent | 11.0 | 10.9943 | 10.9562 | MISMATCH | `.artifacts/outputs/nemo-card-card-default-cu13-nsf-sc-30.4`<br>`.artifacts/outputs/nemo-card-card-default-cu12-nsf-sc-30.4` |
| NOTSOFAR1 SC | 1.04 s | DER_percent | 12.77 | 12.8947 | – | MISMATCH | `.artifacts/outputs/nemo-official-cu13-nsf-sc-1.04`<br>`locks/nsf-audio.json` |
| NOTSOFAR1 SC | 0.64 s | DER_percent | 13.35 | 13.3204 | – | MISMATCH | `.artifacts/outputs/nemo-official-cu13-nsf-sc-0.64`<br>`locks/nsf-audio.json` |
| NOTSOFAR1 SC | 0.32 s | DER_percent | 14.53 | 14.4062 | – | MISMATCH | `.artifacts/outputs/nemo-official-cu13-nsf-sc-0.32`<br>`locks/nsf-audio.json` |

#### LS-EEND

| dataset | condition | metric | paper | A | B | status | scored folders / evidence (first 2) |
|---|---|---|---:|---:|---:|---|---|
| AMI eval | mixed headsets, 8 kHz, no median fil | DER_percent | 20.76 | 21.2126 | 21.2126 | MISMATCH | `.artifacts/outputs/lseend-native-test`<br>`.artifacts/outputs/lseend-native-independent-test` |
| AMI dev | mixed headsets, 8 kHz, no median fil | DER_percent | 20.97 | 21.5679 | 21.5679 | MISMATCH | `.artifacts/outputs/lseend-native-dev`<br>`.artifacts/outputs/lseend-native-independent-dev` |
| AMI test | mixed headsets, 8 kHz, oracle SAD | DER_percent | 16.66 | 17.5973 | 17.5973 | MISMATCH | `.artifacts/outputs/lseend-native-test-oracle-sad`<br>`.artifacts/outputs/lseend-native-independent-test-oracle-sad` |
| AMI dev | mixed headsets, 8 kHz, oracle SAD | DER_percent | 16.74 | 17.9218 | 17.9218 | MISMATCH | `.artifacts/outputs/lseend-native-dev-oracle-sad`<br>`.artifacts/outputs/lseend-native-independent-dev-oracle-sad` |
| CALLHOME Part 2 | 8 kHz, 0.25 s collar, median filter | DER_2_spk_perc | 7.03 | – | – | BLOCKED_ACCESS | `evidence/ACCESS.md` |
| DIHARD II eval | 8 kHz, no median filter | DER_at_most_4_ | 20.52 | – | – | BLOCKED_ACCESS | `locks/dihard-catalog.json` |
| DIHARD II eval | 8 kHz, no median filter, oracle SAD | DER_at_most_4_ | 13.05 | – | – | BLOCKED_ACCESS | `locks/dihard-catalog.json` |
| DIHARD III eval | 8 kHz, no median filter | DER_at_most_4_ | 13.96 | – | – | BLOCKED_ACCESS | `locks/dihard-catalog.json` |
| DIHARD III eval | 8 kHz, no median filter, oracle SAD | DER_at_most_4_ | 9.23 | – | – | BLOCKED_ACCESS | `locks/dihard-catalog.json` |
| Sim1spk test | 500 mixtures, 8 kHz, 0.25 s collar,  | DER_percent | 0.34 | – | – | BLOCKED_ASSET | `evidence/inputs/lseend-paper-population.json` |
| Sim2spk test | 500 mixtures, 8 kHz, 0.25 s collar,  | DER_percent | 2.84 | – | – | BLOCKED_ASSET | `evidence/inputs/lseend-paper-population.json` |
| Sim3spk test | 500 mixtures, 8 kHz, 0.25 s collar,  | DER_percent | 6.25 | – | – | BLOCKED_ASSET | `evidence/inputs/lseend-paper-population.json` |
| Sim4spk test | 500 mixtures, 8 kHz, 0.25 s collar,  | DER_percent | 8.34 | – | – | BLOCKED_ASSET | `evidence/inputs/lseend-paper-population.json` |
| Sim5spk test | 500 mixtures, 8 kHz, 0.25 s collar,  | DER_percent | 11.26 | – | – | BLOCKED_ASSET | `evidence/inputs/lseend-paper-population.json` |
| Sim6spk test | 500 mixtures, 8 kHz, 0.25 s collar,  | DER_percent | 15.36 | – | – | BLOCKED_ASSET | `evidence/inputs/lseend-paper-population.json` |
| Sim7spk test | 500 mixtures, 8 kHz, 0.25 s collar,  | DER_percent | 19.53 | – | – | BLOCKED_ASSET | `evidence/inputs/lseend-paper-population.json` |
| Sim8spk test | 500 mixtures, 8 kHz, 0.25 s collar,  | DER_percent | 23.35 | – | – | BLOCKED_ASSET | `evidence/inputs/lseend-paper-population.json` |

#### DiCoW v3.3

| dataset | condition | metric | paper | A | B | status | scored folders / evidence (first 2) |
|---|---|---|---:|---:|---:|---|---|
| AMI SDM | oracle tcpWER, 5 s collar | tcpWER_percent | 14.5 | 14.4300 | 14.4300 | PROVISIONAL | `.artifacts/outputs/dicow-ami-sdm-oracle-ctc-native`<br>`.artifacts/outputs/dicow-independent-ami-sdm-oracle-native` |
| AMI SDM | DiariZen tcpWER, 5 s collar | tcpWER_percent | 18.6 | 18.5813 | 18.5813 | PROVISIONAL | `.artifacts/outputs/dicow-ami-sdm-diar-direct-ctc-native`<br>`.artifacts/outputs/dicow-independent-ami-sdm-diar-direct-native` |
| AMI IHM-mix | oracle tcpWER, 5 s collar | tcpWER_percent | 11.0 | 10.9830 | 10.9830 | PROVISIONAL | `.artifacts/outputs/dicow-ami-ihm-oracle-ctc-native`<br>`.artifacts/outputs/dicow-independent-ami-ihm-oracle-native` |
| AMI IHM-mix | DiariZen tcpWER, 5 s collar | tcpWER_percent | 15.2 | 15.2556 | 15.2556 | PROVISIONAL | `.artifacts/outputs/dicow-ami-ihm-diar-direct-ctc-native`<br>`.artifacts/outputs/dicow-independent-ami-ihm-diar-direct-native` |
| NOTSOFAR-1 Small-SDM | oracle tcpWER, 5 s collar | tcpWER_percent | 16.0 | – | – | PARTIAL | `locks/nsf-audio.json`<br>`locks/nsf-forced.json` |
| NOTSOFAR-1 Small-SDM | DiariZen tcpWER, 5 s collar | tcpWER_percent | 26.6 | – | – | NOT_STARTED | `locks/nsf-audio.json`<br>`locks/nsf-forced.json` |
| LibriSpeechMix 1 speaker | oracle tcpWER, 5 s collar | tcpWER_percent | 1.7 | 1.69628 | 1.69628 | PROVISIONAL | `.artifacts/outputs/dicow-lsmix-1-oracle-ctc-native`<br>`.artifacts/outputs/dicow-independent-lsmix-1-oracle-native` |
| LibriSpeechMix 1 speaker | DiariZen tcpWER, 5 s collar | tcpWER_percent | 1.8 | 1.77347 | 1.77347 | PROVISIONAL | `.artifacts/outputs/dicow-lsmix-1-diar-direct-ctc-native`<br>`.artifacts/outputs/dicow-independent-lsmix-1-diar-direct-native` |
| LibriSpeechMix 2 speakers | oracle tcpWER, 5 s collar | tcpWER_percent | 2.1 | 2.14436 | 2.14436 | PROVISIONAL | `.artifacts/outputs/dicow-lsmix-2-oracle-ctc-native`<br>`.artifacts/outputs/dicow-independent-lsmix-2-oracle-native` |
| LibriSpeechMix 2 speakers | DiariZen tcpWER, 5 s collar | tcpWER_percent | 3.1 | 3.08852 | 3.08852 | PROVISIONAL | `.artifacts/outputs/dicow-lsmix-2-diar-direct-ctc-native`<br>`.artifacts/outputs/dicow-independent-lsmix-2-diar-direct-native` |
| LibriSpeechMix 3 speakers | oracle tcpWER, 5 s collar | tcpWER_percent | 3.3 | 3.29342 | 3.29342 | PROVISIONAL | `.artifacts/outputs/dicow-lsmix-3-oracle-ctc-native`<br>`.artifacts/outputs/dicow-independent-lsmix-3-oracle-native` |
| LibriSpeechMix 3 speakers | DiariZen tcpWER, 5 s collar | tcpWER_percent | 21.7 | 21.7053 | 21.7053 | PROVISIONAL | `.artifacts/outputs/dicow-lsmix-3-diar-direct-ctc-native`<br>`.artifacts/outputs/dicow-independent-lsmix-3-diar-direct-native` |
| Libri2Mix both | oracle tcpWER, 5 s collar | tcpWER_percent | 9.7 | 9.69319 | 9.69319 | PROVISIONAL | `.artifacts/outputs/dicow-libri2-both-oracle-ctc-native`<br>`.artifacts/outputs/dicow-independent-libri2-both-oracle-native` |
| Libri2Mix both | DiariZen tcpWER, 5 s collar | tcpWER_percent | 9.7 | 9.67363 | 9.67363 | PROVISIONAL | `.artifacts/outputs/dicow-libri2-both-diar-direct-ctc-native`<br>`.artifacts/outputs/dicow-independent-libri2-both-diar-direct-native` |
| Libri2Mix clean | oracle tcpWER, 5 s collar | tcpWER_percent | 3.8 | 3.75811 | 3.75811 | PROVISIONAL | `.artifacts/outputs/dicow-libri2-clean-oracle-ctc-native`<br>`.artifacts/outputs/dicow-independent-libri2-clean-oracle-native` |
| Libri2Mix clean | DiariZen tcpWER, 5 s collar | tcpWER_percent | 3.5 | 3.45220 | 3.45220 | PROVISIONAL | `.artifacts/outputs/dicow-libri2-clean-diar-direct-ctc-native`<br>`.artifacts/outputs/dicow-independent-libri2-clean-diar-direct-native` |
| Libri3Mix both | oracle tcpWER, 5 s collar | tcpWER_percent | 27.7 | – | – | PARTIAL | `locks/librimix-test.json` |
| Libri3Mix both | DiariZen tcpWER, 5 s collar | tcpWER_percent | 38.6 | – | – | NOT_STARTED | `locks/librimix-test.json`<br>`evidence/inputs/dicow-direct-predicted-ids.json` |
| Libri3Mix clean | oracle tcpWER, 5 s collar | tcpWER_percent | 16.0 | 16.0318 | 16.0318 | PROVISIONAL | `.artifacts/outputs/dicow-libri3-clean-oracle-ctc-native`<br>`.artifacts/outputs/dicow-independent-libri3-clean-oracle-native` |
| Libri3Mix clean | DiariZen tcpWER, 5 s collar | tcpWER_percent | 31.6 | 31.5642 | – | PARTIAL | `.artifacts/outputs/dicow-libri3-clean-diar-direct-ctc-native`<br>`locks/librimix-test.json` |

#### Dixtral

| dataset | condition | metric | paper | A | B | status | scored folders / evidence (first 2) |
|---|---|---|---:|---:|---:|---|---|
| NSF-QA eval | far-field, QA fine-tuned, content QA | content_accura | 73.0 | – | – | BLOCKED_ASSET | `evidence/inputs/dixtral-eval-roster.json`<br>`locks/nsf-qa.json` |
| NSF-QA eval | far-field, QA fine-tuned, emotion QA | emotion_accura | 47.6 | – | – | BLOCKED_ASSET | `evidence/inputs/dixtral-eval-roster.json`<br>`locks/nsf-qa.json` |
| NSF-QA eval | far-field, QA fine-tuned, gender QA | gender_accurac | 95.5 | – | – | BLOCKED_ASSET | `evidence/inputs/dixtral-eval-roster.json`<br>`locks/nsf-qa.json` |
| NSF-QA eval | far-field, QA fine-tuned, speaker su | ROUGE-L | 41.4 | 38.2754 | – | PROTOCOL_UNVERIFIED | `.artifacts/outputs/dixtral-summary-complete`<br>`locks/nsf-qa.json` |
| LibriSpeechMix 1 speaker | Table 3, oracle diarization, target- | cpWER_percent | 2.2 | 2.15377 | 2.15377 | PASS | `.artifacts/outputs/dixtral-asr-torch210-lsmix-1-primary`<br>`.artifacts/outputs/dixtral-asr-torch210-lsmix-1-independent` |
| NOTSOFAR-1 Small-SDM | Table 3, oracle diarization, target- | cpWER_percent | 24.3 | 25.6772 | – | MISMATCH | `.artifacts/outputs/dixtral-asr-torch210-nsf-primary`<br>`locks/nsf-audio.json` |
| AMI SDM | Table 3, oracle diarization, target- | cpWER_percent | 19.4 | 19.6851 | – | MISMATCH | `.artifacts/outputs/dixtral-asr-torch210-ami-sdm-primary`<br>`locks/ami-audio.json` |
| LibriSpeechMix 2 speakers | Table 3, oracle diarization, target- | cpWER_percent | 3.1 | 3.10264 | 3.10264 | PROVISIONAL | `.artifacts/outputs/dixtral-asr-torch210-lsmix-2-primary`<br>`.artifacts/outputs/dixtral-asr-torch210-lsmix-2-independent` |
| LibriSpeechMix 3 speakers | Table 3, oracle diarization, target- | cpWER_percent | 5.6 | 5.60408 | 5.60408 | PROVISIONAL | `.artifacts/outputs/dixtral-asr-torch210-lsmix-3-primary`<br>`.artifacts/outputs/dixtral-asr-torch210-lsmix-3-independent` |
| Mixer 6 CH4 | Table 3, oracle diarization, target- | cpWER_percent | 26.1 | – | – | BLOCKED_ACCESS | `evidence/inputs/dixtral-asr-protocol.json`<br>`evidence/inputs/dixtral-asr-protocol.json` |

#### SPATEX

| dataset | condition | metric | paper | A | B | status | scored folders / evidence (first 2) |
|---|---|---|---:|---:|---:|---|---|
| LibriSpeech test-clean, 500 ge | 4ch fixed | reference_scal | 12.9 | 13.2127 | 13.2134 | BLOCKED_ASSET | `.artifacts/outputs/spatex-gpu-regenerated`<br>`.artifacts/outputs/spatex-cpu-repeat/1_4ch_fixed` |
| LibriSpeech test-clean, 500 ge | 2–8 matched | reference_scal | 14.23 | 14.4136 | 14.4136 | BLOCKED_ASSET | `.artifacts/outputs/spatex-gpu-regenerated`<br>`.artifacts/outputs/spatex-cpu-repeat/3_var_match` |
| LibriSpeech test-clean, 500 ge | 2–8 unmatched | reference_scal | 13.82 | 13.4709 | – | BLOCKED_ASSET | `.artifacts/outputs/spatex-gpu-regenerated`<br>`evidence/inputs/spatex-recovered-table-comparison.json` |
| LibriSpeech test-clean, 1,000  | 9–10 matched | reference_scal | 15.04 | – | – | BLOCKED_ASSET | `evidence/inputs/spatex-recovered-table-comparison.json`<br>`evidence/inputs/spatex-source-export-hashes.json` |
| LibriSpeech test-clean, 1,000  | 9–10 unmatched | reference_scal | 15.98 | – | – | BLOCKED_ASSET | `evidence/inputs/spatex-recovered-table-comparison.json`<br>`evidence/inputs/spatex-source-export-hashes.json` |
| LibriSpeech test-clean, 500 ge | 4ch fixed, fixed-array training | reference_scal | 13.22 | – | – | BLOCKED_ASSET | `evidence/inputs/spatex-checkpoint-coverage.json`<br>`evidence/inputs/spatex-figure2-targets.json` |
| LibriSpeech test-clean, 500 ge | 4ch fixed, absolute DOA cue error 5  | reference_scal | 12.07420798420906 | 12.3270 | 12.3269 | BLOCKED_ASSET | `.artifacts/outputs/spatex-figure2-cuda`<br>`.artifacts/outputs/spatex-figure2-cpu` |
| LibriSpeech test-clean, 500 ge | 4ch fixed, absolute DOA cue error 10 | reference_scal | 9.119324382901194 | – | 9.34198 | BLOCKED_ASSET | `evidence/inputs/spatex-figure2-targets.json`<br>`.artifacts/outputs/spatex-figure2-cpu` |
| LibriSpeech test-clean, 500 ge | 4ch fixed, absolute DOA cue error 15 | reference_scal | 4.69989420068264 | – | 4.89653 | BLOCKED_ASSET | `evidence/inputs/spatex-figure2-targets.json`<br>`.artifacts/outputs/spatex-figure2-cpu` |
| LibriSpeech test-clean, 500 ge | 4ch fixed, fixed-array training, abs | reference_scal | 11.422658498950302 | – | – | BLOCKED_ASSET | `evidence/inputs/spatex-figure2-targets.json`<br>`evidence/inputs/spatex-recovered-table-comparison.json` |
| LibriSpeech test-clean, 500 ge | 4ch fixed, fixed-array training, abs | reference_scal | 6.468272947445512 | – | – | BLOCKED_ASSET | `evidence/inputs/spatex-figure2-targets.json`<br>`evidence/inputs/spatex-recovered-table-comparison.json` |
| LibriSpeech test-clean, 500 ge | 4ch fixed, fixed-array training, abs | reference_scal | 1.2788319929242133 | – | – | BLOCKED_ASSET | `evidence/inputs/spatex-figure2-targets.json`<br>`evidence/inputs/spatex-recovered-table-comparison.json` |

#### PhaseCoder

| dataset | condition | metric | paper | A | B | status | scored folders / evidence (first 2) |
|---|---|---|---:|---:|---:|---|---|
| RSL2019 dev | 6M, development recordings | MAE_deg | 4.33 | – | – | BLOCKED_ASSET | `.artifacts/outputs/phase-rsl-dev-fractional`<br>`evidence/inputs/phase-rsl-distribution.json` |
| RSL2019 test | 6M, 80 recordings | MAE_deg | 11.63 | – | – | BLOCKED_ASSET | `.artifacts/outputs/phase-rsl-fractional`<br>`evidence/inputs/phase-rsl-distribution.json` |
| LOCATA dev+eval | 6M, NAO first 8, tasks 1+2 | MAE_deg | 7.44 | – | – | BLOCKED_ASSET | `.artifacts/outputs/phase-locata-tracked`<br>`evidence/inputs/phase-static-tracked-geometry.json` |
| LOCATA dev+eval | 6M, NAO first 8, task 3 | MAE_deg | 9.85 | – | – | BLOCKED_ASSET | `.artifacts/outputs/phase-task3-tracked`<br>`locks/locata-task3.json` |
| RSL2019 dev | 1.5M small, Table 1 | MAE_deg | 22.12 | – | – | BLOCKED_ASSET | `evidence/inputs/phase-checkpoint-availability.json`<br>`evidence/inputs/phase-rsl-distribution.json` |
| RSL2019 test | 1.5M small, Table 1 | MAE_deg | 27.77 | – | – | BLOCKED_ASSET | `evidence/inputs/phase-checkpoint-availability.json`<br>`evidence/inputs/phase-rsl-distribution.json` |
| LOCATA dev+eval | 1.5M small, Table 1 | MAE_deg | 12.87 | – | – | BLOCKED_ASSET | `evidence/inputs/phase-checkpoint-availability.json`<br>`evidence/inputs/phase-static-tracked-geometry.json` |
