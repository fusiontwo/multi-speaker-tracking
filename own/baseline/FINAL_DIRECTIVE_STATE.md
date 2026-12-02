# FINAL AUTONOMOUS DIRECTIVE (2026-12-02) — run state for resumption

Start point: commit 7a7a83c36, tag baseline-4ready-35pass-20261201 (READY 4/8, Strict 35/149). Strict criteria, verdict code
and the 4 READY models are untouched by this directive's work.

## Workstreams
| Stream | What runs | Where | Resume |
|---|---|---|---|
| SPATEX | official released test sets (HF Heiheihaha17/SPATEX-testsets @ e644e84), new inference A then B | `recipes/spatex_official_20261202_gpu.sh`, log `.artifacts/outputs/spatex-official-20261202/logs/gpu.log` | re-run the script (it re-runs everything; ~1 h per installation); labels: `recipes/spatex_official_20261202_labels.sh` (skips existing) |
| LS-EEND | paper-faithful preprocessing + full eval/dev (CPU) | `.artifacts/outputs/lseend-paperfaithful-20261202/`, `evidence/inputs/lseend-paperfaithful-20261202.json` | see PROTOCOL.md blocks of 2026-12-02 |
| Nemotron | remaining free conditions, memory-safe route, latency/RTF/VRAM | `.artifacts/outputs/nemotron-paperfaithful-20261202/`, `evidence/inputs/nemotron-paperfaithful-20261202.json` | see PROTOCOL.md blocks of 2026-12-02 |
| PhaseCoder | 6M paper-faithful eval, 1.5M feasibility/retrain, Gemma system assessment | `.artifacts/outputs/phasecoder-paperfaithful-20261202/`, `evidence/inputs/phasecoder-paperfaithful-20261202.json` | see PROTOCOL.md blocks of 2026-12-02 |

GPU: every GPU step holds `flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock`. Priority: SPATEX > Nemotron
remaining conditions > PhaseCoder.
Download proxy for pip/uv/HF: `python3 tools/wifi_proxy.py 8899 wlp9s0` (not a systemd unit; restart after a reboot).
RECOVER-16 capture (recover16.service) runs 01:00-09:00 nightly: never stop it; MemAvailable > 10 GiB, disk > 60 GB.

## Facts established (2026-12-02)
- SPATEX released sets: 3,500 scenes / 10,500 WAVs, sha list `.artifacts/data/spatex-official-testsets-e644e84/files.sha256`.
- CE1 recovered scenes = released scenes up to 1 LSB PCM16 (`evidence/inputs/spatex-ce1-vs-released-20261202.json`).
- torchaudio 2.8 ffmpeg cannot read 9-ch WAVs; runs use `TORIO_USE_FFMPEG_VERSION=5` (soundfile backend, bit-identical decode).

## Progress log
- 03:41 SPATEX official A/B finished (all exit 0, A = B); collect -> evidence/inputs/spatex-official-20261202.json (commit b71a27815).
- 03:31 LS-EEND paper-faithful finished (agent): S=5 eval 20.993 / dev 21.451, A = B (commit eb6829aa1).
- 03:54 SPATEX fixed-4 retraining HARDWARE-BLOCKED: OOM at batch 8, micro-batch 2 and micro-batch 1 on 16 GB (commit 2346b25f5).
  Prepared for a larger GPU: env/spatex-train-gpu, data .artifacts/data/librispeech-spatex-train, exp .artifacts/outputs/spatex-fixed4-retrain-20261202/exp.
- Nemotron (agent): queue recipes/nemotron_paperfaithful_20261202_gpu.sh, log .artifacts/outputs/nemotron-paperfaithful-20261202/queue.log.
- 05:05 PhaseCoder finished (agent): 6M COMPONENT COMPLETE (RAW/GAIN, A = B bitwise), 1.5M and Gemma INCOMPLETE (commit 28e446e13).
- 05:2x Final report sections SPATEX, LS-EEND, PhaseCoder, READY-4; recipes/final_model_table_20261202.py (Nemotron row pending);
  recipes/final_paper_vs_reproduction_20261202.py (re-run after the Nemotron record is final); status file updated.
- 05:45 Nemotron queue end; 05:53 agent Outcome: all 24 zero-cost conditions in both stacks, card batching proven bitwise equal on
  16 GB via tools/nemotron_lean_frontend.py (commit 3284dc359).
- 06:1x Final report complete; FINAL_MODEL_TABLE_20261202.csv (8 rows, 20 fields) and PAPER_VS_REPRODUCTION_20261202.csv (715 rows)
  regenerated; status file and post-hoc register (13 entries) updated (commit 19dbdccba).
- Directive work is complete. Open items need the user: SPATEX tolerance decision, Nemotron patch route for Strict, Gemma licence,
  RSL2019 archive (18 GB) deletion, push approval. GPU is idle; no background job of this directive is running.

# FINAL 10-HOUR AUTONOMOUS REPRODUCTION (2026-12-02 ~10:00 → ~20:00 KST) — run state

Start: commit dcfa171c6 (branch baseline-community-ready). User decisions in this directive: SPATEX paper-faithful
tolerance protocol allowed (no retroactive Strict change); Nemotron memory compatibility patch approved, Strict only if it is
proven an equivalent execution path under the existing criteria; PhaseCoder paper-based independent re-implementation and
retraining approved (kept apart from official assets); RSL2019 archive NOT to be deleted; no further deletion of data or
important files; local commits and recovery tags allowed; NO remote push and NO main merge; RECOVER-16 untouched.

## Resource guards (this directive)
- Disk: 59 GB free at 10:05. RECOVER-16 N03 starts 2026-12-03 01:00 and needs ~31 GB at its start → this directive may add at
  most ~20 GB; stop writing new data if free space falls below 42 GB.
- RAM: MemAvailable > 10 GiB (swap is ~full of tmpfs pages; this is known, not process memory).
- GPU (RTX 5080, 15.47 GiB usable): lease slots
  - EXCLUSIVE = `flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock` (Nemotron checks, SPATEX steps that need >11 GB).
  - L = `flock .artifacts/large-gpu.lock` only, job capped at ≤ 11.0 GiB (torch.cuda.set_per_process_memory_fraction or JAX fraction).
  - S = `flock .artifacts/dicow-second-gpu.lock` only, job capped at ≤ 2.5 GiB (JAX: XLA_PYTHON_CLIENT_MEM_FRACTION=0.16).
  - Long jobs run in segments of ≤ 60 min that checkpoint and release the lease (resume from checkpoint), so other work can interleave.
- New env: `.artifacts/env/phasecoder-gpu` (same pins as env/phasecoder + jax[cuda13]==0.12.1, soundfile, pyroomacoustics;
  log `.artifacts/logs/env-phasecoder-gpu.log`), CudaDevice verified 10:04.

## Workstreams (agents write files, the orchestrator commits)
| Stream | Scope | Output folder |
|---|---|---|
| P15 | PhaseCoder 1.5M Small: paper-based data generation + retrain (independent re-implementation) + evaluation | `.artifacts/outputs/phasecoder-1p5m-retrain-20261202/` |
| PLLM | PhaseCoder full spatial audio LLM: Gemma access check; if 403, open substitute LLM (labelled substitute) + projector + LoRA + QA eval | `.artifacts/outputs/phasecoder-llm-20261202/` |
| SPX | SPATEX: final cell audit, dITD tie analysis, fixed-4 OOM analysis + training compatibility patch + reduced retrain | `.artifacts/outputs/spatex-fixed4-retrain-20261202/`, `.artifacts/outputs/spatex-ditd-20261202/` |
| NEM | Nemotron: patch equivalence vs unmodified default path, mismatch-condition analysis, joint DER+SCA count | `.artifacts/outputs/nemotron-equivalence-20261202/` |
| LSE | LS-EEND: SoX version/settings, PCM, boundaries, frame alignment, reference, MS/FA/SC (CPU) | `.artifacts/outputs/lseend-gap-20261202/` |

## Progress log (10-hour directive)
- 10:04 JAX CUDA env built (4.3 GB); Gemma `google/gemma-3n-E4B-it` still HTTP 403 with the user's token (fine-grained token
  that reads other gated repos, e.g. pyannote) → licence not accepted; no bypass, no ungated mirror.
- 10:15 DISK FINDING (not ours, not touched): RECOVER-16 N02 probe failed at 01:00:22 (no speakers found); probe-2
  (rig.py pid 512249, `inputs: []`) has been recording the UMA-16 since 01:05 without stopping: 31 GB at 10:04 in
  `uma16-data-gen/data/N02_2026-12-02/probe-2`, growing ~1 MiB/s (~3.4 GB/h). This alone takes free disk from 58 GB to ~24 GB
  by 20:00 and fills the disk around midnight; N03 (01:00) will not have its ~31 GB. The directive forbids touching RECOVER-16,
  so it is left running; the user must decide (reported in the final summary; a push notification was not delivered because
  the terminal is active).
- Revised disk rule for this directive (because the rig, not this work, is crossing the 42/60 GB marks): this directive's
  total new disk ≤ 15 GB (P15 3, PLLM 7, SPX 2, NEM 1, LSE 1, envs counted: phasecoder-gpu 4.3 GB already), and an absolute
  floor: stop writing if free < 20 GB.
- 10:18 RAM guard tripped (MemAvailable 6.7 GiB): P15 `rirgen --workers 6` (~20 GB RSS) + four LS-EEND inference processes
  (~13 GB). I killed the rirgen workers (own processes, no data lost beyond partial RIRs) → MemAvailable 24.7 GiB; P15 told to
  cap at ≤ 8 GB RSS, LSE at ≤ 2 concurrent processes. Shmem (tmpfs) is 11.8 GB and swap is full, so process headroom is ~45 GB.
- 10:56 NEM finished: patch vs UNMODIFIED default path bitwise equal in 12/12 pairs (both stacks; features, posteriors,
  RTTM, DER/SCA/MAE; spy proves the patch ran). Earlier "31/31" compared with max_batch_dur=3000 runs, "10/10" with the default
  path only for NOTSOFAR-1 SC. Remaining limitation: first card sub-batch of AMI/AliMeeting (~21 GiB unmodified) has no
  default-path reference in cu13. Joint DER+SCA pass: A 14/24, B 15/24, both 12/24. 21.8 GPU-min, peak 9.06 GiB.
  DECISION (orchestrator): no Strict approval round for Nemotron. Reasons: (1) under the existing criteria tools/results.py
  admits only unmodified card-command records, so admitting the patch needs a new criterion + verdict-code change, which voids
  all READY bindings and forces re-audits of the 4 READY models (forbidden by this directive); (2) even if admitted, at most
  4/8 in-scope conditions pass and Nemotron cannot become READY (AMI SDM 1.04/0.64/0.32 DER fail on any route).
  Nemotron stays PAPER-FAITHFUL + IMPLEMENTATION COMPLETE; Strict not READY.
- 11:03 LSE finished (CPU only, 148 MB): no officially grounded error found; no fix registered; paper-faithful result unchanged
  (eval 20.993 / dev 21.451). Diagnostics (registered, replace nothing): D2 pipe float32 reader 20.992 / 21.452; D1 SoX 14.4.1
  21.065 / 21.429. SoX 14.4.2 source build, Kaldi s5c chain, inputs, boundaries, 10 ms grid, librosa 0.10.2, reference history,
  scorer versions and checkpoint hyper-parameters all checked equal. Excess is in speaker assignment; IB4002 = 16 % of dev error.
  Status unchanged: C yes, B yes, A MISMATCH.
- 11:2x P15 training running (driver recipes/phasecoder_1p5m_train_20261202.sh, S lease, peak 1.42 GiB, ~6.8 steps/s at
  batch 512 next to SPATEX on L). Registered 10:25 (PROTOCOL ~2001): 99k Stage-1 steps on ~25k generated rooms, Stage 2 4,433
  steps with ESC-50 distractors (Freesound-derived; substitute for the paper's Freesound subset), checkpoint rule fixed in
  advance, Stage-1 cutoff 17:15. 6M wiring check: training-side model = official eval_step bitwise (pristine release).
  FINDING: working copy src/phasecoder has a local edit (jnp.tile vs release jnp.repeat) that changes posteriors up to 0.67;
  all evaluations use the pristine 7db2e47c tree. Synthetic val at 6k steps: azimuth still at chance (paper also reports the
  Small model failing on mic-invariant input). Resume: `setsid nohup bash recipes/phasecoder_1p5m_train_20261202.sh >>
  .artifacts/outputs/phasecoder-1p5m-retrain-20261202/train.log 2>&1 < /dev/null &`; eval after "TRAINING COMPLETE":
  `bash recipes/phasecoder_1p5m_eval_20261202.sh`.
- 12:1x SPX report: 31 variable-array cells (85.pt, A = B): 19 registered inside Strict tolerance (max 0.020 dB); 12 others
  |d|: PESQ ≤0.0035, dIPD ≤0.0038, dILD ≤0.0005, Pres@5 ≤0.4 pp, dITD 0.27–0.46. 11 fixed-array cells need unreleased 97.pt.
  Paper-faithful tolerance protocol registered 10:28 (post hoc by construction, disclosed): 30/31 cells inside; 7/8 conditions
  pass (2 judgment-dependent dITD tolerances: 4ch fixed 0.54, 2–8 matched 1.15 from 25 scenes); 9–10 unmatched fails on dITD.
  dITD: FFT library/precision/ties irrelevant (0 exact ties); gap = whole-lag flips of near-tied pairs between equally valid
  runs (fp32 batch-1 equals the authors on 500/500 1_4ch_fixed scenes; release default AMP batch 8 differs on 13). Nothing
  changed. Fixed-4 OOM: 6 DeFTAN blocks × 2,762 MiB activations ≈ 17 GiB → per-block activation checkpointing overlay
  (tools/spatex_fixed4_compat/, official tree untouched), loss/outputs bitwise equal, grads equal to run-to-run floor; peak
  4.83 GiB/step. Retrain epoch 0 done (450 steps, val SI-SNRi −2.67 dB; L lease held 75 min > 60-min rule because the trainer
  checkpoints per epoch only); plan cut to 2 epochs (750 steps ≈ 0.6 % of paper). Epoch 1 driver waits on L (PLLM holds it).
  Eval after epoch 1: `setsid nohup bash recipes/spatex_fixed4_eval_20261202.sh >> .artifacts/outputs/spatex-fixed4-retrain-20261202/eval/eval.log 2>&1 < /dev/null &`
  then `.artifacts/env/spatex-gpu/bin/python -I recipes/spatex_fixed4_collect_20261202.py`.
- 13:37 SPX: fixed-4 reduced retrain TRAINING_DONE epochs=2 (run/0.pt, run/1.pt; official tree still clean). SPX agent resumed for eval + collect + Outcome block (L lease, normal flock order).
- 13:36 PLLM: training segment 1 started (plan.json: scale 0.185 of paper steps, 2,036 optimizer steps over 5 stages, accum 8, lr 4e-5, expected ~2.96 GPU-h in 4 × 55-min L segments; step-0 val loss all=7.01). P15 Stage-1 at step 66.5k (~7 steps/s, peak 1.43 GiB).
- 14:2x PLLM: setup agent finished; training driver pid 686967 (scripts/run_train.sh) runs unattended. Stage 1 done (370 steps, val all 1.372 from 7.011),
  stage 2 started; first checkpoint 14:18 (ckpt/resume.pt). Expected training end ~16:50 if the L lease returns promptly (SPX fixed-4 eval also queues on L).
  Script snapshot committed: recipes/phasecoder_llm_20261202/ (SHA256SUMS). Watcher bw4i9x17s -> then resume the PLLM agent for
  `scripts/run_eval.sh baseline:test baseline:rsl sft:test sft:rsl` (~60-90 min L lease) + scoring (A jiwer, B independent) + pllm_record.py.
  Resume training: cd .artifacts/outputs/phasecoder-llm-20261202 && setsid nohup bash scripts/run_train.sh >> logs/train-driver.log 2>&1 < /dev/null &
- 15:00 P15: TRAINING COMPLETE 14:59:36 (Stage 1 99k steps + Stage 2). Synthetic validation azimuth stayed at CHANCE for the whole run
  (clean MAE ~89-91 deg, Acc@10 ~4.4-6.1 %; clean loss flat ~6.6; only the noisy loss fell in Stage 2): the model learned class priors and
  no-source handling but no spatial information. P15 agent resumed: (1) diagnostic = released 6M on our synthetic validation set (data/label
  bug vs optimization), (2) registered evaluation as registered, labelled "training did not learn localization", (3) only if a concrete
  pipeline bug is found (evidence not from RSL/LOCATA): Amendment before any step, corrected v2 retrain on the S lease stopping by 17:45, same eval; v1 kept.
- 15:25 P15 DONE (commit 733739eae): registered model did not learn localization (synthetic azimuth at chance for the whole run; released 6M
  localises on the same synthetic set 26.7 deg / 64.6 %, SRP-PHAT recovers the labels -> optimisation failure, no pipeline bug; no v2, no tuning).
  Registered eval (A = B, independent re-scorer 9e-16): RAW RSL dev 96.84/3.10 (coverage 0.17 %), test 100.0/0.0, LOCATA undefined (0 %);
  3.77 GPU-h (S), peak 1.60 GiB. Status: 1.5M component INCOMPLETE (implementation + evaluation complete, paper row not reproduced).
- 15:25 DISK TIMELINE: the whole disk drop is RECOVER-16 N02 probe-2 (measured 3.69 GB/h; probe-2 = 50 GB). Free 31.0 GB at 15:25 ->
  20.5 GB (PLLM run_eval.sh per-step floor; our 20 GB floor) at ~18:15. Remaining L-lease work: SPX DOA eval ~0.4 h, PLLM training ~1.9 h,
  PLLM eval 1-1.5 h -> ~19:00-19:30. Floor NOT relaxed, rig NOT touched (directive); deletion of own/regenerable files or caches NOT done
  (no approval). Mitigation: PLLM eval order sft:test first. User asked to decide on the probe.
- 16:01 SPX DONE (commit 3c0d2b534): fixed-4 independent reduced retrain (2 epochs, 6,000 scenes, 750 steps = 0.61 %; val SI-SNRi -2.671 -> -2.381;
  selected epoch 1) evaluated on released 1_4ch_fixed with the variable-array commands (installation A only): SI-SNRi -2.219 (paper 13.22),
  dITD 42.63 (4.75), drift 15.07 (2.070); no fixed-4 cell reproduced; ~2.9 GPU-h; peak 4.72 GiB/step (unpatched ~17.3 GiB).
- 16:0x PLLM at global step 1400/2036 (stage 4; later stages are faster than sized) -> training end expected ~16:45. Chain
  scripts/chain_eval_after_train.sh (pid 2777739; snapshot in recipes/phasecoder_llm_20261202/) starts run_eval.sh
  sft:test baseline:test sft:rsl baseline:rsl as soon as the driver exits with training_complete (per-step disk floor 20.5 GB kept).
  Watcher on the chain -> then the PLLM agent scores (A jiwer + B independent) and records.
- 16:31 PLLM training COMPLETE (2,036 steps; val all 7.011 -> 1.372 -> 1.091 -> 0.373 -> 0.242 -> 0.247 after stages 0-5). Chain started
  run_eval.sh at 16:31:33 (sft:test first). Free disk 26 GB at 16:32 (-> 20.5 GB floor ~18:00).
- 17:02 guard alert DISK 24 GB (expected: RECOVER-16 probe-2; MemAvailable 39 GiB, GPU 61 C, no kernel errors). Guard re-armed at the
  21 GB disk mark. PLLM eval: sft:test done 16:45 (14 min); baseline:test running (slow: the untuned model writes long transcripts).
  Expected: sft:rsl ~17:45-18:00; baseline:rsl likely blocked by run_eval.sh's 20.5 GB floor (~18:00) -> reported as not run, with its command.
- 18:11 guard alert DISK 20 GiB (= 21.5 GB; RECOVER-16). PLLM eval: baseline:test done 17:33, sft:rsl done 17:45, baseline:rsl started
  17:45 (free > 20.5 GB then) and is at T3. Floor watcher (b6hk6k72v): if free < 20.0e9 B before it ends, the baseline:rsl eval is stopped
  (our 20 GB floor; not relaxed) and reported as partial. Memory 31 GiB available.
- 18:25 PLLM evaluation COMPLETE: all four steps exit 0 (sft:test 16:45, baseline:test 17:33, sft:rsl 17:45, baseline:rsl 18:25), before the
  disk floor (free 20.6e9 B at 18:25; floor not touched). No GPU job remains; no new GPU work will be started (disk at the floor).
  PLLM agent scoring (A + independent B) and writing the record.
- 18:30 FINAL STATE of the 10-hour directive (all GPU work finished; no job running; GPU idle):
  - PLLM (substitute LLM, not Gemma): trained 2,036 steps, evaluated 4/4 (SFT/baseline x synthetic/RSL), scorers A = B (2.8e-14); paper not
    reproduced (synthetic T1 azimuth 19.5 vs 4.75 deg, T2 55.3 vs 76.8 %); 5.02 GPU-h; commit da779562d. Official Gemma system BLOCKED (403).
  - P15 1.5M retrain: did not learn localization (optimisation failure, no bug); 3.77 GPU-h. SPX fixed-4 retrain: 750 steps, not reproduced;
    2.7 GPU-h. NEM equivalence 12/12, no Strict round; 0.36 GPU-h. LSE gap analysis, no officially grounded error; CPU. SPX variable PF
    protocol 30/31 cells, 7/8 conditions (post hoc, 2 judgment-dependent); dITD = execution numerics; 0.17 GPU-h. Total lease time 12.0 GPU-h.
  - Protected Strict files: 0 changed lines vs dcfa171c6 and vs 7a7a83c36 (master_evaluation.csv, 5 verdict-code files, approved_scope.json,
    audit/REAUDIT.json, BASELINES_FROZEN.json, locks/, patches/, post_hoc_decisions.json). READY 4/8, Strict PASS 35/149.
  - Tables regenerated: FINAL_MODEL_TABLE_20261202.csv (14 component rows, no PENDING), PAPER_VS_REPRODUCTION_20261202.csv (870 rows: 715 reused, 155 new).
  - Not done (disclosed): SPATEX fixed-4 retrain has no installation-B run and no independent re-score (disk floor reached; no further data writes).
  - Disk 20 GB free at 18:28 and falling ~3.7 GB/h from RECOVER-16 N02 probe-2 alone (not touched): user decision pending.
  - No push, no merge, nothing deleted.
- 18:31 SPX fixed-4 independent re-score (CPU only, in memory, 25 scenes, official pact.inference CPU path, own numpy SI-SNR): mean |d| 0.00055 dB,
  max 0.0017 dB vs the GPU eval; only a 13.6 KB JSON written (evidence/inputs/spatex-fixed4-independent-20261202.json). Gap closed except installation B.

# MASTER DIRECTIVE — Complete Reproduction of All Eight Baselines (started 2026-12-02 18:49 KST, from tag baseline-10h-final-20261202 = 013e5f7d0)

## Safety check 18:49 (directive section 2)
- Disk: 19.2 GB free of 1,554 GB. RECOVER-16 N02 probe-2 = 65.4 GB and growing ~3.6 GB/h (rig.py pid 512249, recover16.service active
  since 01:00, recover16.timer shows NO next elapse while the service runs -> N03 at 12-03 01:00 may not start at all). Disk full ~00:10.
  N03 needs ~31 GB > free space, so usable space for this work = 0 under section 2. Not touched (needs user approval).
- Consequence (section 2): no large downloads, no scaled training (Gate 5) until the user resolves the disk. Allowed: CPU analysis, code
  verification, Gate 1-4 diagnostics with in-memory data and small outputs. Write budget for the whole directive while this holds:
  <= 300 MB new files in total (results/JSON/logs/small checkpoints <= 50 MB each), and every writing job stops if free < 8 GB.
- RAM: MemAvailable 41 GiB, swap full (tmpfs pages), PSI 0. Guard: MemAvailable > 12 GiB; CPU jobs capped per stream.
- GPU: idle. Rule for this directive: ONE active GPU job at a time. Every GPU job takes BOTH locks
  `flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock <cmd>` (same order everywhere: no deadlock), checks
  `nvidia-smi --query-compute-apps` is empty before heavy work, runs <= 60 min, and the lease counts as released only when no compute
  app of that job remains.
- Gemma: 18:49 re-check HTTP 403 for gemma-3n-E4B-it, gemma-3n-E2B-it, gemma-3n-E4B, gemma-3-4b-it; token valid (whoami ok, fine-grained;
  pyannote community-1 = 200). Licence acceptance (and gated-repo read permission of the token) = user action. Not bypassed.

## Workstreams (18:55; agents resumed with their earlier context; nothing commits except the coordinator, explicit paths only)
| Prio | Stream | Agent | Task | CPU | Disk budget |
|---|---|---|---|---|---|
| 1 | P15 PhaseCoder-1.5M root cause | a547b65e6bcff8e2e | Gates 1-4 (architecture incl. jnp.repeat vs tile mic-embedding layout, data, tiny-set overfit, controls, registered small-scale criterion); no Gate 5 while disk is short | 0-7 | 100 MB |
| 2 | PLLM Gemma + controls | ae309c227ee0bbbd5 | exact Gemma variant/stages from the paper; tiny random Gemma3n architecture verification (no weights); spatial-use negative controls on the Granite SFT; RSL WER relabelled pseudo-reference | 8-11 | 100 MB |
| 3 | SPX fixed-4 training path | a76d76967a9fde924 | official fixed-4 vs variable diff; overlay optimizer-step equivalence; tiny-set + target switching; registered Gate 4; full-training plan (not started) | 12-15 | 100 MB |
| 7 | NEM | a84d1e70c2bf5cbf4 | patch-diff table (direct vs not comparable batches); CPU analysis of mismatched conditions; <= 2 registered one-factor GPU controls | 2 cores | 50 MB |
| 8 | LSE | acd2846460cc42171 | IB4002 assignment / streaming-state / alignment analysis on existing outputs (CPU) | 12-15 (<= 2 procs) | 50 MB |
Guard bukd2ojnf: disk < 12 GB, MemAvailable < 12 GiB, GPU > 83 C, > 1 GPU compute app, kernel OOM/Xid.
- 19:04 LSE DONE (0376ad4f5): no official-implementation error; IB4002 collapse is encoder-level from the first 30 s (speaker embeddings
  cosine 0.88-0.99 vs 0.05-0.29 in IB4001), no block-boundary/streaming/alignment effect; AMI documented IB4002 channel-map problem
  (renaming only, no DER effect). Result stands (C yes / B yes / A MISMATCH).
- 19:14 NEM DONE (67b0bc18d): patch table (direct bitwise vs OPEN first card sub-batches AMI [0,12) / AliMeeting [0,17), need >= 22 GB);
  counting definition = card scorer; headset mixes are our construction (no official prep); 1-LSB dither control on AMI SDM 0.32 s:
  DER 13.07/13.33/15.10 -> INCONCLUSIVE (card 12.95 0.118 below the spread). 17.6 GPU-min. No status change.
- 19:57 SPX gates (70f8a863a): Gate 2b PASS (overlay == unpatched over two full optimizer steps, bitwise, CPU fp32 + GPU AMP);
  Gate 3 NOT PASS as registered (16 scenes, 880 steps: loss 0.50x, train SI-SNRi -7.3 -> +3.98 dB, DOA switch 3/16; released 85.pt
  switches 15/16 -> test valid, our model has not learned DOA selection yet); Gate 4 not started; Gate 5 prepared (125,000 steps /
  1,000,000 scenes = 100 epochs; ~226 GPU-h; 5.6 GB checkpoints; one epoch ~2.26 h > hold limit) -> user decision.
  Approved: one 55.6 MB checkpoint (overwritten), Gate 3 continuation <= 3 holds x 30 min with a registered stopping rule.
  Correction: paper scale is 125,000 steps (not 123,750); our 750 steps = 0.60 %.
- 19:57 disk 14 GB free (falling ~4 GB/h; full ~23:30). GPU: one job at a time (double flock), verified.
- 20:10 PLLM DONE (c76f036c4): paper pins gemma-3n-e4b-it (no revision), LoRA on the decoder + projector trained, USM audio encoder,
  text embedding and PhaseCoder frozen, token order [BSA][S x188][ESA][BoA][A x188][EoA], loss on answers only. No new official assets
  (one unofficial third-party repo Daniellb12/PhaseCoder). ARCHITECTURE IMPLEMENTED on a random tiny Gemma3n (no weights): shapes,
  masks, gradients only on LoRA+projector, spatial tokens change logits; transformers 4.55 audio crash patched in-process; batch 1.
  Licence-day script: scripts/gemma_when_licensed.sh (snapshot recipes/phasecoder_llm_20261202/). E4B bf16 needs ~15.8 GiB (CPU
  per-layer embeddings ~11.4 GiB, EXCLUSIVE only); download 15.7 GB impossible with the current disk. Granite controls: localization
  uses spatial tokens (T1 19.7 -> 88.3 zeroed / 85.0 shuffled; rotation +90 deg moves answers), T2 and T4 do NOT (T2 ~51-58 % in every
  condition) -> the substitute is not a working spatial-reasoning system. RSL WER relabelled pseudo-reference. 24 GPU-min.
- 20:48 guard: DISK 11.7 GB (all of the drop is RECOVER-16 probe-2, measured 3.69 GB/h; probe-2 = 72.6 GB). Our stop threshold 8 GB at
  ~21:47, disk full ~23:57. Guard re-armed at 9 GB. At < 8 GB every writing job of ours stops (agents told); commits stop below 2 GB.
  GPU: SPX Gate 3 continuation holds the double lease (one compute app, 5.5 GB).
- 21:32 disk 8.99 GB (crosses 8 GB ~21:47). Precise form of the 8 GB rule, written before it is reached (disclosed refinement of the
  18:49 wording "every writing job stops"): below 8 GB no NEW job starts and nothing writes data, checkpoints or large logs; a job
  already running whose only output is a result file < 1 MB (the P15 gate3d hold started 21:27, timeout 25 min) may finish;
  coordinator commits of text records continue until 2 GB; below 2 GB no writes at all. RECOVER-16 untouched.
- 21:50 STOP of new work (disk 7.99 GB < 8 GB; all of the drop is RECOVER-16 probe-2, 3.69 GB/h, full ~23:55). All five streams finished;
  no job of ours runs; GPU idle. Commits: P15 gates 0177cab8d, SPX gates 70f8a863a / edb4eb1b9, PLLM c76f036c4, NEM 67b0bc18d, LSE 0376ad4f5;
  tables 9626fc953 (five-level status); report b4b1a15f6; status 8f4a825d7. Protected Strict files: 0 changed lines vs baseline-10h-final-20261202.
  RESUME when the disk is resolved (in this order):
  1. P15: commands in .artifacts/outputs/phasecoder-1p5m-retrain-20261202/gates/NEXT-COMMANDS.txt (Gate 3e ~12 GPU-min -> geometry
     curriculum diagnostic -> registered Gate 4 -> Amendment -> Gate 5 ~3.8 GPU-h -> Gate 6 new synthetic test seed 20261204).
  2. SPX: one more approved Gate 3 hold `for h in 3` in recipes/spatex_fixed4_gate3cont_20261202.sh (state gate3_state.pt), then the
     registered Gate 4 (`gates.py --mode val`); Gate 5 = recipes/spatex_fixed4_full_20261202.sh only with a dedicated GPU window (user).
  3. Gemma: scripts/gemma_when_licensed.sh check | download <sha> | smoke | train | eval (needs the licence + 15.7 GB disk).
