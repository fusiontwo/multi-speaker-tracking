# DiCoW v3.3

One 16 kHz mono clip + speaker-activity intervals → one transcript per target. The four-state activity mask includes overlap.

[Paper or release](https://doi.org/10.1016/j.csl.2025.101841) · [Official code at 4f100c039](https://github.com/BUTSpeechFIT/TS-ASR-Whisper/tree/4f100c039dd14e4a329afb9e5159eba70bd634aa) · [Checkpoint revision](https://huggingface.co/BUT-FIT/DiCoW_v3_3_large/tree/e4198692189ff6058eaa1e7b63401911e0d78974)

## Environment and execution

Python 3.10, transformers 4.55.0, torch float16; upstream short-form model package and four-state mask. Greedy English decoding without gold transcript or word alignment.

From the baseline root, install the upstream package at the recorded commit in a dedicated environment. Download the selected revision into `WEIGHTS`. Use an empty output directory.

```bash
python -m baselines.dicow.run WEIGHTS mono.wav segments.json
```

## Verified weight files

- `model-00001-of-00002.safetensors` · 4,984,865,208 bytes · `b66df5235d4ba96507a6b6f5b6643e832e4f3e2cf2e4d66901b053f24dfcca8a`
- `model-00002-of-00002.safetensors` · 1,521,740,944 bytes · `674dc925b83723d23582867fe09eb0c23d41d4d6c70006964028a9489db82c57`

## Reproduction and limitations

Three mask conditions on 30 s crops. Oracle activity, estimated offline Community-1 and a one-second delay measured separately. The local checkpoint package import resolves the release’s nested relative imports. [Measured scores and bootstrap intervals](../../docs/rebuild/scores.json) · [Selection and benchmark requirements](../../docs/rebuild/selection.md)

**Local Dataset Evaluation Completed.** Scoring English segment boundaries on the same 12 NOTSOFAR clips (1,425 words) gave 25.54% cpWER with oracle activity, 41.12% with Community-1 masks, and 45.12% with those masks shifted by +1 s. Estimated minus oracle was +15.58 percentage points [7.65, 23.83]. Delayed minus estimated was +4.00 points [0.00, 8.35]. All 145 literal tokenizer streams across the 36 clip-condition pairs matched the original run. The earlier whitespace-removal scores were 37.05%, 42.32% and 46.32%. [Corrected paired scores and tokenizer controls](../../docs/rebuild/dicow_mask_words.json) · [Per-target output and costs](../../results/rebuild/dicow_word_boundaries/dicow_conditions/)

On all 16 AMI SDM test meetings (9.06 h), v3.3 large with estimated DiariZen v2 activity and greedy decoding reached **18.99% cpWER** [16.36, 21.45], 17,070 errors over 89,875 words. Lhotse supervision and the authors’ Whisper normalizer supplied the reference. All 16 raw speaker transcripts matched the earlier independent inference. Deleting timestamp boundaries had yielded 25.23% cpWER on the same text. The paired correction was −6.24 percentage points [−7.35, −5.26]. The rerun took 1,093.36 s, RTF 0.0335, peak CUDA allocation 3.69 GB and process RSS 8,124,064 KiB. Six meetings had excess estimated streams, contributing 582 of 4,480 insertions. **Local Dataset Evaluation Completed.** [Corrected large transfer and original-output checks](../../docs/rebuild/ami_dicow_segment_words.json) · [Previous tokenizer-only run](../../docs/rebuild/ami_dicow.json)

The turbo release uses the same interface with the --paper-joint option. The author inference checkout is pinned to 801e2130d00142a7da5845754f87b97550053a75. The training recipe sets joint CTC weight 0.2, five beams, length penalty 0.1, two target streams per batch and English transcription. The checkpoint has 3,568,074,944 bytes and SHA-256 73dee45746bb4a6e5e99d8553f582a70b21b6f1499dea68433d6a7178eb4183b. [Turbo snapshot and hashes](../../docs/rebuild/dicow_turbo_weights.json) · [DiariZen v1 activity release](../../docs/rebuild/dicow_diarizen_v1_weights.json)

For the turbo paper recipe, the feature extractor pads to multiples of 30 seconds. STNO masks use the sample occupancy in each 320-sample frame. Computing the fractions from interval unions avoids allocating a per-speaker mask at 16 kHz. A dense sample-mask check used 61 seconds and 13 samples of AMI, explicit overlapping boundary cases, and padding to 90 seconds. All 18,000 speaker frames matched bit for bit, including 74 fractional values. The large greedy transfer retains its original rounded 50 Hz masks. [Training data processing](https://github.com/BUTSpeechFIT/TS-ASR-Whisper/blob/4f100c039dd14e4a329afb9e5159eba70bd634aa/src/data/local_datasets.py)

The turbo model card reports 18.7% AMI SDM tcpWER. Table 1 in the paper reports 18.6%. The public EMMA real-diarization track distributes its 16-meeting scoring reference, and the author submission script specifies the five-beam, 0.2-CTC, two-target recipe. [Model card at the pinned revision](https://huggingface.co/BUT-FIT/DiCoW_v3_3/blob/c34b64d9a9c5148c65fd355bb188d60343a6b44f/README.md) · [Retrieved scoring reference](../../docs/rebuild/emma_ami_reference.json) · [Submission workflow](https://github.com/BUTSpeechFIT/TS-ASR-Whisper/blob/4f100c039dd14e4a329afb9e5159eba70bd634aa/scripts/create_emma_submission_dicow.sh)

The v1 mask pipeline writes the estimated start and duration in RTTM at millisecond precision, then Lhotse reconstructs the end time. The turbo cohort follows this path before constructing its soft frame masks. All 3,046 intervals in four AMI meetings matched the actual pyannote writer and Lhotse reader. For the front end's 0.25 s collar DER, the authors use pyannote's total boundary collar width and infer the evaluation region. [Authors’ diarization scoring program](https://github.com/BUTSpeechFIT/TS-ASR-Whisper/blob/4f100c039dd14e4a329afb9e5159eba70bd634aa/utils/compute_der_between_cutsets.py) · [Reproduction command](../../docs/rebuild/replay.md#workstation-memory-limits-and-interrupted-sessions)

The upstream v1 diarizer reproduced the paper's 10.4% DER and 0.38 mean counting error on all 16 AMI SDM recordings. The complete 25-second GPU smoke test used four estimated tracks, five-beam search and the active 0.2-weight CTC rescorer. Two independent processes returned identical speaker transcripts and timestamps in 4.37 and 3.96 seconds, with 10.87 GB peak allocated CUDA memory. [Native diarizer score](../../docs/rebuild/ami_diarizen_v1_author.json) · [Turbo repeat and input hashes](../../docs/rebuild/dicow_turbo_repeat.json)

An independent run of the complete 838.997 s AMI IS1009a meeting reproduced all five estimated speakers’ timestamps and literal decoded text. The two ASR runs took 127.16 and 123.66 s with identical 10.92 GB peak CUDA allocation.

**Original Benchmark Reproduced on AMI SDM for DiCoW v3.3 turbo.** With estimated v1 masks and the five-beam CTC decoder, 16,697 errors on 89,875 words gave **18.5780% tcpWER** at a five-second collar, matching the 18.6% in SE-DiCoW Table 1 at its reported precision. The 16 recordings span 9.06 hours. The meeting-bootstrap interval was [15.79, 21.26]%, and resampling the four complete AMI series gave [14.83, 22.35]%. Local Lhotse supervision with MeetEval 0.4.3 and the independent EMMA reference with the pinned 0.4.2 returned identical per-meeting counts. The ASR stage took 4,952.78 s, RTF 0.152, 11.04 GB allocated CUDA memory and 6,045,388 KiB peak RSS. The upstream v1 diarizer took a further 1,229.07 s. Untimed cpWER on the same timed streams was 17.67%. Removing the timestamp tokens without restoring spaces yielded 23.84% cpWER, a 6.16-point serialization penalty [5.21, 7.30]. [Published reference and score](../../docs/rebuild/dicow_timed_ami_emma.json) · [Independent scoring run](../../docs/rebuild/dicow_timed_ami.json)

For English ASR, the adapter returns one continuous transcript per speaker with a word boundary between timestamped segments. It also returns the timed decoder output and the literal tokenizer text with timestamp tokens removed. The latter can fuse English words from adjacent turns, e.g. “automatedit” in the earlier NOTSOFAR large-model output. The timed benchmark parses words within each interval. [Reference postprocessor](https://github.com/BUTSpeechFIT/DiCoW/blob/801e2130d00142a7da5845754f87b97550053a75/pipeline.py)
