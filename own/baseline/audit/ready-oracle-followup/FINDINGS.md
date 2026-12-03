# Dixtral oracle inputs and DiariZen runtime comparisons

The three READY Dixtral scores use ground-truth speaker activity during decoding. DiariZen’s dedicated torch 2.1.1 environment has completed outputs for two distinct s80-md recordings. The ten READY DiariZen condition pairs use torch 2.8. This audit reconstructed masks, compared saved outputs, and ran scoring on CPU. All generated files are in this directory.

## Dixtral

| Table 3 LibriSpeechMix split | Recordings | Target-speaker inputs | Unique two-input batch masks matched | Word errors / reference words | cpWER | Paper |
|---|---:|---:|---:|---:|---:|---:|
| 1 speaker | 2,620 | 2,620 | 1,310 | 1,144 / 53,116 | 2.153777% | 2.2% |
| 2 speakers | 2,620 | 5,240 | 2,620 | 3,296 / 106,232 | 3.102643% | 3.1% |
| 3 speakers | 2,620 | 7,860 | 3,930 | 8,930 / 159,348 | 5.604087% | 5.6% |

1. **Which annotations entered the scored runs.** For both installations, all 82 completed groups per split used `+decode=qa_ft` and the original evaluation cutset subset. I checked the saved Hydra configs, subset content and runtime hashes. All 492 group receipts/configurations examined here correspond to code `5f5a57f1` and checkpoint `83d1ee56`. The ASR evaluation loader defaults `use_diar` to false and takes its speaker list and supervisions directly from these cuts. The release also supports externally predicted diarization via a separate cutset path. The oracle finding applies to these Table 3 runs. [Launch script](../../tools/run_dixtral_asr.py) · [ASR wrapper](../../recipes/dixtral_asr.sh) · [Eval loader](../../.artifacts/src/dixtral/src/data/local_datasets.py) · [Release README, Diarized Cutsets](../../.artifacts/src/dixtral/README.md#diarized-cutsets) · [Archived paper, Table 3](../machinery/papers/dixtral.txt)
2. **What the encoder received.** I verified the three publisher mixture lists against the archived Git blob IDs at `NaoyukiKanda/LibriSpeechMix@869aa26a`. Across every source track, speaker ID, utterance, duration and text matched, and the cut offset agreed with the published delay to eight decimal places. Each oracle interval covers the placed source utterance, including pauses. The loader converts these intervals into 20 ms frames, rounding starts down and ends up and padding to multiples of 30 seconds. Each target gets its own four-channel silence, target-only, non-target-only and target-overlap mask. The encoder applies the mask through its frame-level diarization-dependent transformations. [Publisher tree](../../.artifacts/docs/librispeechmix-test-tree.json) · [Mask construction](../../.artifacts/src/dixtral/src/data/local_datasets.py) · [Encoder](../../.artifacts/src/dixtral/src/models/dixtral/modeling_dixtral.py)
3. **Where the independent check ends.** Reconstructing those masks from the annotation data produced exactly the archived float32 shapes and SHA-256 values at both the collator and generation boundary in all 7,860 distinct pairs. The traces came from a historical eight-process CPU control with generation stubbed. Its 7,872 recorded steps include 12 padding repeats. The transcript scores above use separate, completed inference outputs. For the 1-speaker split, I also verified all 1,310 archived text-substitution receipts against the traces. Replacing reference words changed the label tensor and preserved all four generation inputs. In the source, the long-form collator builds prompt-only input IDs and the trainer removes labels and speaker lookup IDs before generation. [Trace generator](../../tools/dixtral_torchrun_datapath/instrumented_main.py) · [Collator](../../.artifacts/src/dixtral/src/data/collators.py) · [Trainer](../../.artifacts/src/dixtral/src/utils/trainers.py) · [Text control](../../tools/verify_dixtral_asr_reference_inputs.py)
4. **How the outputs scored.** Each A/B pair had byte-identical normalized reference and hypothesis files. For each recording I computed word edit distance for every speaker pairing, minimized the total across permutations, and checked it against the native CSV. Summing errors and reference words reproduced both run summaries. The word-error component columns use the native scorer’s edit alignment. The stored hypothesis time spans cover the cut, and cpWER uses speaker transcripts without timing constraints. [Native metric](../../.artifacts/src/dixtral/src/utils/wer.py) · [Independent results and source hashes](dixtral-summary.json)

### Per-recording debug files

The compressed TSVs have one row per recording. Speaker-indexed columns follow the order of `speakers` and use `|` as the separator. For example, `T152 O50` means 152 target-only frames followed by 50 target-overlap frames. The runs include padding. `duration_s` is the maximum annotation end before sample rounding. Each row includes source utterances and oracle intervals, both saved attempt paths, the native optimal assignment, fixed-ID errors, and cpWER numerator and denominator. The `session` column resolves the native transcript folder, including the 1-speaker case where cut ID and scoring ID differ. [1 speaker](lsmix-1-recordings.tsv.gz) · [2 speakers](lsmix-2-recordings.tsv.gz) · [3 speakers](lsmix-3-recordings.tsv.gz)

Eight recordings had fewer errors after permutation than with the supplied speaker IDs held fixed. The largest difference was `test-clean-3mix-2051`. The two speakers 2830 and 8455 received each other’s transcripts. Swapping them yields one insertion in 21 reference words. Holding their IDs fixed yields 18 errors. The plot shows each source waveform at its mixture offset over the oracle mask for that target, cropped to the audio duration. [Worked transcript and alignment](test-clean-3mix-2051.json) · [Mask and waveform plot](test-clean-3mix-2051.png)

The first scored cut of each split also has a plain JSON example with reference words, decoded words, zero-based word edit positions and the original output directory. [1 speaker](example-1mix.json) · [2 speakers](example-2mix.json) · [3 speakers](example-3mix.json)

## DiariZen

The dedicated `diarizen-official-torch211` archive contains three completed s80-md runs. It used Python 3.10 and torch 2.1.1 CPU wheels. The release README specifies cu121 wheels. An archived cu121 kernel probe failed on the RTX 5080 (sm_120). I rehashed the original RTTMs and checked the inputs by recording. For AISHELL-4, I rescored with the pinned dscore at collar zero, overlap included, against the 535 published reference lines for this meeting. The reference slice preserves each line’s content with LF line endings. [Release installation](../../.artifacts/src/diarizen/README.md) · [Historical GPU probe](../../evidence/inputs/diarizen-official-torch211-gpu-probe.json) · [Compared paths, hashes and scores](diarizen-comparisons.json)

| Recording and input | Official 2.1.1 CPU | Historical 2.8 CPU | Historical 2.8 GPU | DER against reference |
|---|---|---|---|---|
| README `EN2002a_30s` | Batch 32, 4 speakers, 13 turns | — | Batches 32 and 4 both byte-identical | Example, output comparison only |
| AISHELL-4 `L_R004S02C01`, SoX A | Batch 4, 6 speakers, 402 turns | Batch 4 byte-identical | Scored batch 4, 6 speakers, 401 turns | 9.176541% for all three |
| Same meeting, SoX B | Batch 4, 5 speakers, 405 turns | Batch 4 byte-identical | Scored batch 4 byte-identical | 12.037691% for all three |

On conversion A the official CPU output gives speaker 5 a 0.180 s turn at 2,198.432 s, followed by speaker 2 for 0.260 s. The scored 2.8 GPU output assigns one 0.440 s turn to speaker 2. Scoring the GPU RTTM against the official CPU RTTM gives **0.008024% pairwise DER**. Both have the same DER against the human reference. The two official CPU WAV inputs share the recorded source hash and differ at 16,035,832 PCM samples by at most two PCM16 units. The archived B WAV matches its original conversion receipt and the stored comparison’s PCM hash. Its original FLAC symlink is now dangling. [RTTM line differences and input evidence](diarizen-comparisons.json)

The separate historical 2.8 README-call controls on these two WAVs also appear in the JSON. For A, GPU segmentation batches 4, 8 and 16 match the official CPU hash, and batch 32 matches the scored GPU variant. B matches the official CPU hash at every tested batch. Three of these ten control entries retain only the prior receipt hash. The formal environment comparison and all four scored CPU/GPU comparisons in the table above have actual RTTMs available. [README-call receipts](../../evidence/inputs/diarizen-official-call-check.json) · [Per-comparison evidence type](diarizen-comparisons.json)

The third stored README-clip comparator, `diarizen-example-2`, also matches. Its log and freeze identify an earlier local **2.1.1+cpu** environment. That earlier environment also produced an s80-md RTTM for full AMI recording `EN2002b` that matches the 2.8 READY output on the same WAV. The dedicated official environment has no v2 result or full READY corpus run. Its AISHELL batch-32 attempt hit the 7 GiB memory limit. [Earlier environment freeze](../../evidence/environments/diarizen.txt) · [Official run records](../../.artifacts/env/diarizen-official-torch211/check) · [AMI and example comparisons](diarizen-comparisons.json)

Across the ten READY conditions, all **1,836 paired recording outputs** had identical RTTM hashes in the two 2.8 installations, matching both receipts. The per-recording TSV includes the saved dscore DER and the common RTTM hash for each pair. The full-corpus evidence establishes repeatability under 2.8. Cross-version evidence is limited to the recordings and checkpoints identified above. [2.8 per-recording comparisons](diarizen-ready-28-recordings.tsv.gz)

## Reproduce the audit

From the baseline directory, the first two commands rebuild the tables and JSON from the existing archive. The last command renders a debug plot for any cut ID in the Dixtral tables. All three commands write inside this audit directory.

```sh
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 .artifacts/env/dixtral/bin/python -B audit/ready-oracle-followup/dixtral.py
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 .artifacts/env/dixtral/bin/python -B audit/ready-oracle-followup/diarizen.py
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 .artifacts/env/diarizen-independent/bin/python -B audit/ready-oracle-followup/plot_recording.py test-clean-3mix-2051
```
