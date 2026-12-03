# Dixtral target-speaker ASR on the N01 recording

The pinned `BUT-FIT/Dixtral_QA` checkpoint produced a distinct English transcript for each of the two DiariZen speaker IDs on the existing 16-second N01 A1 crop. Cold process time was 53.95 s (RTF 3.37), with peak RSS of 8.81 GiB and two logical CPUs. The API call itself took 52.64 s, including model loading. Cold timing begins after channel selection and excludes the earlier DiariZen run and evidence hashing. [Native transcripts](transcript.json) · [Measurements and SHA-256 hashes](result.json)

## CLI integration

Use the `.artifacts/env/dixtral/bin/python` interpreter. With the repository root on the import path, call the adapter as follows.

```python
from research_baseline.inference.dixtral_recording import run

result = run(audio_path, activity_rttm, conditioning="estimated")
```

Both paths accept a string or a path-like object. Supply a nonempty mono 16 kHz WAV. The shared CLI can use its existing channel selector and keep the WAV stem. RTTM `SPEAKER` rows use that stem as their recording ID, channel 1, start and duration in recording-relative seconds, and the original speaker ID in field 8. Overlapping rows and unsorted turns are supported. Choose `estimated` for diarizer output or `oracle` for supplied ground-truth activity. The label records the caller's provenance. Both modes use the same decoder. [Adapter](../../research_baseline/inference/dixtral_recording.py)

The return value is JSON-serializable. It contains `model`, `revision`, `recording`, `conditioning`, `activity_sha256`, `audio_seconds`, `speakers` (IDs in order of first activity), and `per_speaker` (ID to whole-recording transcript). An empty or comment-only RTTM yields `[]` and `{}` for the last two fields. The caller owns output publication. The audit exercised a nonempty estimated RTTM, both labels with empty activity, and rejection of an unknown label, multichannel input, a foreign recording ID, and invalid intervals.

## Physical test and replay

The input was the existing 256,000-frame crop starting at source frame 229,830 of the N01 A1 UMA16 recording. The replay selected hardware channel 7 (zero-based) as mono PCM32 and consumed the ten turns from the separate DiariZen run on that same channel. It checked the crop and RTTM hashes against the producer's recorded hashes before decoding. Only the waveform and activity reached the transcription helper. No reference text, external LLM, or transcript scoring was used. The result verifies execution and speaker-keyed output on this recording. [DiariZen producer](../uma16-inference-20261203/replay.py) · [Producer evidence](../uma16-inference-20261203/metrics.json)

The adapter uses the upstream demo's `transcribe_speakers` with its English transcription request, 50 Hz silence/target/non-target/overlap masks, bfloat16 inference, native speaker batching, and native `max_new_tokens=1024`. The audit verifies the local model files against revision `83d1ee5649097e4b6c0bd711080aa0cabadd96db` and checks the demo and source tree against commit `5f5a57f1b99cea3d5cb3bedd80f0efd470b0e453`. Both predicted strings are preserved exactly as returned by the helper. [Checkpoint, helper and transcript digests](result.json)

From the baseline root, replay with Python 3.11 or newer.

```sh
python3 -B audit/uma16-dixtral-followup/replay.py
```

The replay confines the process tree to two available logical CPUs, uses the local CPU model environment offline, and keeps temporary audio and caches inside this audit directory. A successful run replaces `result.json` and `transcript.json`. Wall time and peak RSS can vary. [Replay script](replay.py)
