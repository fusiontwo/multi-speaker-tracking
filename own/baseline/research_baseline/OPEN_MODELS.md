# Models not yet BASELINE READY: what blocks them, what would unblock them, how to resume (2026-11-30 10:30 KST)

Goal: all eight models of the zero-cost scope BASELINE READY (MOSS and ArrayDPS excluded). Finishing DiCoW does not complete the
project. Computed status: `evidence/status-levels-by-model.csv`; per condition: `research_baseline/REMAINING_CONDITIONS.md`.
"Public implementation runs" says only that the released code and checkpoint execute end to end here. It is not a Strict PASS
or a READY claim.

| model | status now | blocking evidence | what would unblock it (who) | resume | public implementation runs? |
|---|---|---|---|---|---|
| Community-1, Dixtral, DiariZen | BASELINE READY | – | – (protected, no re-run) | `python3 tools/reproduce.py --baselines` (reuse) | yes |
| DiCoW v3.3 | BASELINE READY since 2026-11-30 (8 approved conditions) | – | outside the approved scope: 8 zero-cost conditions with a complete roster run on the official path now (`recipes/dicow_official_queue_20261130_zero_cost.sh`, about 25 GPU-h, estimate); NOTSOFAR-1 and Libri3Mix both need their rosters first | `python3 tools/reproduce.py dicow` | yes (official tree, both installations) |
| Nemotron 3 | approved scope (AMI SDM, AliMeeting Far x 4 latencies): 4 MISMATCH, 4 PROVISIONAL | the card's `max_batch_dur` 36000 needs 15.7-15.8 GiB for the first STFT, more than the GPU's 15.44 GiB. The unified-memory route failed its smoke test on swap growth (PROTOCOL.md 13:01). The scored runs use 3000 (audit N1) | the user's root action `sudo sysctl -w vm.swappiness=1`; then, automatically at a DiCoW step boundary, the memory gate (PROTOCOL.md 19:32), one smoke test and the card runs (about 2 h, estimate); afterwards `sudo sysctl -w vm.swappiness=60`. If the smoke test fails: BLOCKED (resource), and the only further route is a GPU with more memory (not free). The card's runs may change the 4 MISMATCH; that is unknown until they run | `recipes/gpu_boundary_20261129.sh` (waiting); then `python3 tools/reproduce.py nemotron` | yes: the official script in both pinned stacks (24 conditions run, at `max_batch_dur` 3000) |
| LS-EEND | 4 MISMATCH (AMI eval 21.213, dev 21.568, test oracle-SAD 17.597, dev oracle-SAD 17.922 against 20.76 / 20.97 / 16.66 / 16.74); no approved scope | no stage contradicts an official specification. The 8 kHz preprocessing and the Table VII scoring details are unpublished (`audit/lseend-divergence/REPORT.md`) | the authors' answers to the 5 points in `AUTHOR_REQUESTS.md` (LS-EEND): 16→8 kHz command or their wav.scp/segments with SHA-256, AMI reference, metrics.py settings, max_speakers, oracle-SAD post-processing. Draft ready, NOT SENT: the user decides | `python3 tools/reproduce.py lseend` with the authors' files or command | yes: released AMI checkpoint and code, both installations (4 conditions measured) |
| SPATEX | BLOCKED (asset); no approved scope | the authors' saved test sets are unpublished; the 4_var_unmatch microphone coordinates are not the authors' (BASELINE_CARDS.md) | the authors' `data/Testset/seg_2s/*`, scene manifest, fixed-array `97.pt` and 9-10-microphone assets (`AUTHOR_REQUESTS.md` SPATEX items 1-3). Draft ready, NOT SENT | `python3 tools/reproduce.py spatex` | yes: released checkpoint and evaluation code on rebuilt scenes (independent reproduction only) |
| PhaseCoder | BLOCKED (asset); no approved scope | Table 1 needs unpublished lists and conventions, and 3 of 7 conditions need the unreleased 1.5M checkpoint; the full Gemma 3n system is unreleased | RSL2019 dev list, speech-frame rule, LOCATA lists, coordinate and decoding conventions, 1.5M checkpoint (`AUTHOR_REQUESTS.md` PhaseCoder items 1-4, 7, 8). Draft ready, NOT SENT | `python3 tools/reproduce.py phasecoder` | partly: the released 6M encoder runs with the JAX loader (loader equivalence: `evidence/inputs/phasecoder-official-loader-equivalence.json`); the README's loader cannot read `checkpoints/v1` as released; 0 conditions measured |

- Public official material was last re-checked on 2026-11-29 at 12:30 (`AUTHOR_REQUESTS.md`), and nothing new was found. Without new
  evidence the same search or failed experiment is not repeated.
- Needs the user: (1) `vm.swappiness` for the one Nemotron attempt; (2) whether to send the four author requests (no mail or issue
  is sent without approval); (3) the Ego4D licence key (Community-1 extra condition, outside the approved scope).

## On receipt of the missing material: exact resume procedure (prepared 2026-11-30; nothing runs before the material exists)
Common to all three: verify the received files against what the authors state (SHA-256 recorded in a new `locks/<model>-authors.json`),
register in PROTOCOL.md what will run and what decides PASS before any run, then run installation A, and B only if A is inside the
tolerance, with the environments already locked; score with the official scorer; record any condition the material does not settle as
not passing. "Public implementation runs" (last column of the table above) stays separate from any Strict PASS.
- **LS-EEND** (environments `lseend` / `lseend-independent`, AMI checkpoint, official FS-EEND adcdde1):
  1. the authors' 16 -> 8 kHz command, or their wav.scp / segments with SHA-256: build the 8 kHz inputs exactly that way
     (`.artifacts/data/lseend-authors/`), compare file by file with ours (`audit/lseend-divergence/` records where they differ);
  2. their AMI reference, `metrics.py` settings, max_speakers and oracle-SAD post-processing: set exactly those in
     `recipes/lseend_official_test_step.py` (its `--split test|dev`, `--full`) and `tools/lseend_frame_rescore.py`;
  3. `python3 tools/reproduce.py lseend` (A: test, dev; B the same in `lseend-independent`), then `python3 tools/results.py --model lseend`.
  An approved scope must be proposed to the user before any READY.
- **SPATEX** (environments `spatex-gpu` / `spatex`, official SPATEX 9d0cd2d5):
  1. the authors' `data/Testset/seg_2s/{1_4ch_fixed,3_var_match,4_var_unmatch}` and scene manifest: place them where the release's
     evaluation reads them and check that every scene is identified (the rebuilt scenes stay an independent reproduction);
  2. the official evaluation of the release on those sets (the same entry `recipes/spatex_recovered_table.py SUBSET --count 500
     --default-batch` uses, pointed at the authors' sets instead of the rebuilt ones; registered before the run);
  3. `97.pt` and the 9-10 microphone sets only for the out-of-scope rows.
- **PhaseCoder** (environments `phasecoder` / `phasecoder-independent`, official 7db2e47c, released 6M encoder; the README loader
  cannot read `checkpoints/v1`, our JAX loader is shown equivalent in `evidence/inputs/phasecoder-official-loader-equivalence.json`):
  1. the RSL2019 dev list, the speech-frame rule, the LOCATA lists, the coordinate and decoding conventions (or the Table 1 script):
     encode them as the corpus lists and frame rule of `recipes/phasecoder_release_layout.py {rsl_dev,rsl,locata}` (registered first);
  2. `python3 tools/reproduce.py phasecoder` (A, then B), `python3 tools/results.py --model phasecoder`;
  3. the 1.5M checkpoint for its 3 conditions; the full Gemma 3n audio LLM is unreleased and stays out of scope.

## Track B (verified official implementation; never counted as Strict PASS or READY), 2026-11-30
| model | Track B status | result | evidence |
|---|---|---|---|
| SPATEX | VERIFIED (independent review) | released variable-array model, official generator scenes (500 each): reference SI-SNRi 13.205 / 14.404 / 13.460 dB (fixed-4 / 2-8 matched / 2-8 unmatched; paper 12.9 / 14.23 / 13.82) | evidence/inputs/spatex-trackb-20261130.json |
| PhaseCoder 6M encoder | VERIFIED (independent review) | public LOCATA Task 1/2 (31 recordings, 540 frames): registered colab grid MAE 155.4 deg / Acc@10 0 %; adopted post-hoc signed grid MAE 12.0 deg / Acc@10 59.6 % (paper 6M LOCATA 7.44 / 86.96) | evidence/inputs/phasecoder-trackb-20261130.json |
| LS-EEND | VERIFIED (independent review), result MISMATCH | official code + released AMI checkpoint, existing new inference, official metrics.py (10 ms): AMI eval / dev DER 21.213 / 21.568 (paper 20.76 / 20.97); A = B is repeatability (installations share files by hard link); the official run's 100 ms DER 20.736 / 21.051 disclosed, not adopted | audit/trackb-review-lseend-20261130/VERDICT.json |
| Nemotron | VERIFIED (independent review); Strict not achievable on this GPU | official NeMo 9b3fd80 + checkpoint 52a4326, card arguments + max_batch_dur=3000 (memory-forced), A cu13 / B cu12, approved scope (AMI SDM, AliMeeting Far x 30.4/1.04/0.64/0.32): 4 of 8 inside +-0.10 in both, MISMATCH SDM 1.04 (B), 0.64 (A), 0.32 (A +0.44, B +0.14), Ali Far 0.64 (B speaker count) | audit/trackb-review-nemotron-20261130/VERDICT.json |

### Nemotron: research execution path (Track B, not a Strict reproduction)
- Command (installation A, the primary stack): `python3 -u tools/run_nemo_latencies.py <sdm|ali-far> --latencies <30.4|1.04|0.64|0.32> --stack cu13`
  (env/nemotron-official-cu13; recipes/nemotron.py = the official e2e_diarize_speech.py of NeMo 9b3fd80 with the card's arguments,
  checkpoint 52a4326, max_batch_dur=3000; scorer recipes/nemo_score.py: collar 0, overlap included, whole recording). Installation
  B: the same with `--stack cu12` (not through `tools/reproduce.py`, which skips B when A is outside the tolerance).
- Use with these numbers and limitations: A = cu13 values above; low-latency AMI SDM is worse than the paper (0.64 s +0.12, 0.32 s
  +0.44 in A); the A/B stacks differ by up to 0.30 points per corpus and up to 15 points per meeting (GPU numerics); max_batch_dur
  3000 instead of 36000 (feature equivalence shown for B on the full AMI / AliMeeting batches and on a 4-meeting subset for A;
  end-to-end card DER not measurable here); AliMeeting Far = array channel 0; A and B share hard-linked files (repeatability, not
  full independence). Outside this scope (AMI IHM-mix, AliMeeting Near, NOTSOFAR-1): measured but not reviewed in Track B.

