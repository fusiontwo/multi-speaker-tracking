# Common-protocol diarization benchmark

Every number on this page is measured here with one scorer (pyannote.metrics DER, collar 0, overlap scored) on the stored outputs of the official pipelines. None of them is a published number, and none is an official-reproduction result: those are in `master_evaluation.csv`. Only models with a strict official reproduction are listed. Each block uses the same recordings, input channel, evaluated region and reference for all systems.

Two reference styles are shown because they rank systems differently: forced alignments (the labels Nemotron and OpenBench score against) and the manual segment annotations (the labels DiariZen and pyannote score against). A system trained on one style is penalised on the other mainly through missed speech or false alarm, not speaker confusion.

LS-EEND is released only as corpus-specific checkpoints. Its AMI checkpoint was trained on 8 kHz headset-mix audio, so the headset-mix block is its intended condition; the single-distant-microphone row is an out-of-domain input and is shown only to document that the checkpoint does not transfer (it is not run on NOTSOFAR-1 or AliMeeting).

## AMI test (16 meetings), SDM (Array1-01)

Reference: forced alignment (NTT diar-forced-alignment). 16 recordings, 6.6 h of reference speech.

| System | DER % | Miss % | FA % | Conf % | DER % (collar 0.25) | JER % | Speaker count acc. % | Count MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pyannote Community-1 | 35.99 | 5.12 | 24.03 | 6.85 | 23.52 | 36.17 | 75.0 | 0.375 |
| DiariZen WavLM-L-s80 (2-spk overlap) | 33.51 | 3.04 | 26.47 | 4.00 | 21.73 | 30.97 | 68.8 | 0.375 |
| DiariZen WavLM-L-s80 v2 (4-spk overlap) | 33.12 | 2.65 | 26.76 | 3.70 | 21.31 | 30.41 | 62.5 | 0.500 |
| LS-EEND (AMI checkpoint, 8 kHz, max 4 speakers) | 85.78 | 53.25 | 8.08 | 24.46 | 80.78 | 91.32 | 6.2 | 2.000 |
| Nemotron 3 streaming, latency 30.4 s | 11.11 | 5.84 | 4.10 | 1.18 | 5.68 | 14.27 | 87.5 | 0.125 |
| Nemotron 3 streaming, latency 1.04 s | 12.82 | 6.67 | 3.94 | 2.20 | 7.37 | 17.77 | 87.5 | 0.125 |
| Nemotron 3 streaming, latency 0.64 s | 13.18 | 6.52 | 3.97 | 2.69 | 7.72 | 18.45 | 87.5 | 0.125 |
| Nemotron 3 streaming, latency 0.32 s | 13.39 | 7.26 | 4.03 | 2.10 | 7.84 | 17.91 | 87.5 | 0.125 |

## AMI test (16 meetings), SDM (Array1-01)

Reference: manual segments (BUT only_words). 16 recordings, 8.5 h of reference speech.

| System | DER % | Miss % | FA % | Conf % | DER % (collar 0.25) | JER % | Speaker count acc. % | Count MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pyannote Community-1 | 19.91 | 11.16 | 3.81 | 4.93 | 15.76 | 26.99 | 75.0 | 0.375 |
| DiariZen WavLM-L-s80 (2-spk overlap) | 13.99 | 7.41 | 3.58 | 3.00 | 10.69 | 19.14 | 68.8 | 0.375 |
| DiariZen WavLM-L-s80 v2 (4-spk overlap) | 13.92 | 7.12 | 3.82 | 2.98 | 10.67 | 18.87 | 62.5 | 0.500 |
| LS-EEND (AMI checkpoint, 8 kHz, max 4 speakers) | 80.45 | 58.28 | 1.00 | 21.16 | 79.25 | 90.59 | 6.2 | 2.000 |
| Nemotron 3 streaming, latency 30.4 s | 27.27 | 24.90 | 1.46 | 0.91 | 25.38 | 28.90 | 87.5 | 0.125 |
| Nemotron 3 streaming, latency 1.04 s | 28.76 | 25.64 | 1.43 | 1.69 | 26.84 | 31.71 | 87.5 | 0.125 |
| Nemotron 3 streaming, latency 0.64 s | 29.00 | 25.50 | 1.43 | 2.07 | 27.09 | 32.18 | 87.5 | 0.125 |
| Nemotron 3 streaming, latency 0.32 s | 29.10 | 26.05 | 1.44 | 1.61 | 27.12 | 31.80 | 87.5 | 0.125 |

## AMI test (16 meetings), IHM (Mix-Headset)

Reference: forced alignment (NTT diar-forced-alignment). 16 recordings, 6.6 h of reference speech.

| System | DER % | Miss % | FA % | Conf % | DER % (collar 0.25) | JER % | Speaker count acc. % | Count MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pyannote Community-1 | 34.65 | 4.15 | 24.87 | 5.62 | 22.51 | 32.82 | 75.0 | 0.250 |
| DiariZen WavLM-L-s80 (2-spk overlap) | 16.13 | 5.78 | 7.40 | 2.95 | 7.50 | 19.76 | 31.2 | 0.688 |
| DiariZen WavLM-L-s80 v2 (4-spk overlap) | 15.55 | 6.12 | 6.82 | 2.61 | 7.18 | 19.11 | 37.5 | 0.688 |
| LS-EEND (AMI checkpoint, 8 kHz, max 4 speakers) | 37.81 | 5.81 | 24.40 | 7.60 | 25.86 | 39.17 | 93.8 | 0.062 |
| Nemotron 3 streaming, latency 30.4 s | 9.20 | 4.73 | 3.65 | 0.82 | 4.54 | 12.55 | 87.5 | 0.125 |
| Nemotron 3 streaming, latency 1.04 s | 9.51 | 4.91 | 3.60 | 1.00 | 4.81 | 13.04 | 81.2 | 0.188 |
| Nemotron 3 streaming, latency 0.64 s | 9.69 | 5.03 | 3.60 | 1.06 | 4.97 | 13.37 | 81.2 | 0.188 |
| Nemotron 3 streaming, latency 0.32 s | 10.01 | 5.26 | 3.66 | 1.10 | 5.25 | 13.57 | 81.2 | 0.188 |

## AMI test (16 meetings), IHM (Mix-Headset)

Reference: manual segments (BUT only_words). 16 recordings, 8.5 h of reference speech.

| System | DER % | Miss % | FA % | Conf % | DER % (collar 0.25) | JER % | Speaker count acc. % | Count MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pyannote Community-1 | 17.05 | 9.52 | 3.58 | 3.95 | 13.10 | 22.15 | 75.0 | 0.250 |
| DiariZen WavLM-L-s80 (2-spk overlap) | 25.40 | 22.06 | 1.23 | 2.11 | 22.82 | 28.18 | 31.2 | 0.688 |
| DiariZen WavLM-L-s80 v2 (4-spk overlap) | 25.68 | 22.68 | 1.14 | 1.86 | 23.13 | 28.32 | 37.5 | 0.688 |
| LS-EEND (AMI checkpoint, 8 kHz, max 4 speakers) | 21.21 | 11.37 | 3.77 | 6.07 | 17.28 | 30.43 | 93.8 | 0.062 |
| Nemotron 3 streaming, latency 30.4 s | 25.96 | 24.10 | 1.18 | 0.68 | 24.37 | 28.01 | 87.5 | 0.125 |
| Nemotron 3 streaming, latency 1.04 s | 26.21 | 24.28 | 1.17 | 0.75 | 24.58 | 28.41 | 81.2 | 0.188 |
| Nemotron 3 streaming, latency 0.64 s | 26.36 | 24.38 | 1.17 | 0.81 | 24.72 | 28.68 | 81.2 | 0.188 |
| Nemotron 3 streaming, latency 0.32 s | 26.52 | 24.51 | 1.18 | 0.84 | 24.86 | 28.72 | 81.2 | 0.188 |

## NOTSOFAR-1 eval-small (160 sessions), single channel (device ch0)

Reference: forced alignment (FastMSS MFA). 160 recordings, 18.9 h of reference speech.

| System | DER % | Miss % | FA % | Conf % | DER % (collar 0.25) | JER % | Speaker count acc. % | Count MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pyannote Community-1 | 30.41 | 11.77 | 6.36 | 12.28 | 19.06 | 37.74 | 71.2 | 0.319 |
| DiariZen WavLM-L-s80 (2-spk overlap) | 22.91 | 5.91 | 9.51 | 7.49 | 10.17 | 26.55 | 66.9 | 0.369 |
| DiariZen WavLM-L-s80 v2 (4-spk overlap) | 21.88 | 4.70 | 10.03 | 7.14 | 9.44 | 25.38 | 69.4 | 0.356 |
| Nemotron 3 streaming, latency 30.4 s | 10.99 | 6.02 | 2.73 | 2.25 | 4.74 | 12.51 | 80.6 | 0.194 |
| Nemotron 3 streaming, latency 1.04 s | 12.89 | 6.69 | 2.66 | 3.54 | 6.42 | 15.21 | 61.9 | 0.394 |
| Nemotron 3 streaming, latency 0.64 s | 13.32 | 6.92 | 2.67 | 3.73 | 6.84 | 15.89 | 56.2 | 0.456 |
| Nemotron 3 streaming, latency 0.32 s | 14.41 | 7.50 | 2.73 | 4.17 | 7.71 | 17.26 | 53.1 | 0.475 |

## NOTSOFAR-1 eval-small (160 sessions), single channel (device ch0)

Reference: manual segments (NOTSOFAR GT, CHiME-8 normalized). 160 recordings, 20.4 h of reference speech.

| System | DER % | Miss % | FA % | Conf % | DER % (collar 0.25) | JER % | Speaker count acc. % | Count MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pyannote Community-1 | 29.78 | 15.73 | 3.33 | 10.72 | 21.90 | 37.23 | 71.2 | 0.319 |
| DiariZen WavLM-L-s80 (2-spk overlap) | 17.89 | 7.57 | 3.50 | 6.82 | 11.40 | 22.85 | 66.9 | 0.369 |
| DiariZen WavLM-L-s80 v2 (4-spk overlap) | 16.73 | 6.26 | 3.80 | 6.68 | 10.48 | 21.65 | 69.4 | 0.356 |
| Nemotron 3 streaming, latency 30.4 s | 17.33 | 12.85 | 2.41 | 2.07 | 10.05 | 18.55 | 80.6 | 0.194 |
| Nemotron 3 streaming, latency 1.04 s | 19.12 | 13.51 | 2.38 | 3.23 | 11.77 | 20.95 | 61.9 | 0.394 |
| Nemotron 3 streaming, latency 0.64 s | 19.52 | 13.73 | 2.40 | 3.39 | 12.22 | 21.60 | 56.2 | 0.456 |
| Nemotron 3 streaming, latency 0.32 s | 20.48 | 14.25 | 2.43 | 3.80 | 13.17 | 22.82 | 53.1 | 0.475 |

## NOTSOFAR-1 eval-small (160 sessions), single channel (device ch0)

Reference: manual segments (NOTSOFAR GT, all transcript segments). 160 recordings, 21.7 h of reference speech.

| System | DER % | Miss % | FA % | Conf % | DER % (collar 0.25) | JER % | Speaker count acc. % | Count MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pyannote Community-1 | 31.24 | 19.37 | 1.73 | 10.15 | 22.17 | 38.31 | 71.2 | 0.319 |
| DiariZen WavLM-L-s80 (2-spk overlap) | 20.48 | 11.87 | 2.08 | 6.53 | 12.63 | 24.88 | 66.9 | 0.369 |
| DiariZen WavLM-L-s80 v2 (4-spk overlap) | 19.31 | 10.60 | 2.31 | 6.41 | 11.69 | 23.71 | 69.4 | 0.356 |
| Nemotron 3 streaming, latency 30.4 s | 18.83 | 16.41 | 0.61 | 1.81 | 10.06 | 19.91 | 80.6 | 0.194 |
| Nemotron 3 streaming, latency 1.04 s | 20.60 | 17.07 | 0.63 | 2.90 | 11.79 | 22.27 | 61.9 | 0.394 |
| Nemotron 3 streaming, latency 0.64 s | 20.99 | 17.28 | 0.65 | 3.05 | 12.24 | 22.90 | 56.2 | 0.456 |
| Nemotron 3 streaming, latency 0.32 s | 21.89 | 17.78 | 0.69 | 3.42 | 13.11 | 24.05 | 53.1 | 0.475 |

## AliMeeting test far (20 meetings), far-field microphone 1

Reference: forced alignment (NTT diar-forced-alignment). 20 recordings, 10.7 h of reference speech.

| System | DER % | Miss % | FA % | Conf % | DER % (collar 0.25) | JER % | Speaker count acc. % | Count MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pyannote Community-1 | 30.42 | 5.96 | 16.06 | 8.40 | 17.06 | 28.95 | 90.0 | 0.100 |
| DiariZen WavLM-L-s80 (2-spk overlap) | 22.50 | 4.09 | 15.16 | 3.26 | 9.56 | 21.14 | 70.0 | 0.300 |
| DiariZen WavLM-L-s80 v2 (4-spk overlap) | 21.76 | 2.47 | 17.00 | 2.30 | 8.98 | 19.68 | 60.0 | 0.400 |
| Nemotron 3 streaming, latency 30.4 s | 10.47 | 5.63 | 4.15 | 0.69 | 3.01 | 10.17 | 100.0 | 0.000 |
| Nemotron 3 streaming, latency 1.04 s | 10.82 | 5.81 | 4.16 | 0.84 | 3.27 | 10.58 | 95.0 | 0.050 |
| Nemotron 3 streaming, latency 0.64 s | 11.02 | 5.94 | 4.18 | 0.89 | 3.47 | 10.81 | 85.0 | 0.150 |
| Nemotron 3 streaming, latency 0.32 s | 11.64 | 6.29 | 4.31 | 1.03 | 4.02 | 11.49 | 85.0 | 0.150 |

## AliMeeting test far (20 meetings), far-field microphone 1

Reference: manual segments (M2MeT TextGrid). 20 recordings, 12.5 h of reference speech.

| System | DER % | Miss % | FA % | Conf % | DER % (collar 0.25) | JER % | Speaker count acc. % | Count MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pyannote Community-1 | 21.15 | 10.18 | 4.36 | 6.60 | 15.63 | 22.12 | 90.0 | 0.100 |
| DiariZen WavLM-L-s80 (2-spk overlap) | 12.49 | 7.66 | 2.67 | 2.16 | 7.84 | 13.03 | 70.0 | 0.300 |
| DiariZen WavLM-L-s80 v2 (4-spk overlap) | 10.75 | 5.42 | 3.39 | 1.94 | 6.34 | 11.37 | 60.0 | 0.400 |
| Nemotron 3 streaming, latency 30.4 s | 18.24 | 16.71 | 0.98 | 0.54 | 12.48 | 18.24 | 100.0 | 0.000 |
| Nemotron 3 streaming, latency 1.04 s | 18.50 | 16.86 | 0.99 | 0.65 | 12.72 | 18.53 | 95.0 | 0.050 |
| Nemotron 3 streaming, latency 0.64 s | 18.68 | 16.97 | 1.01 | 0.69 | 12.91 | 18.71 | 85.0 | 0.150 |
| Nemotron 3 streaming, latency 0.32 s | 19.08 | 17.21 | 1.06 | 0.82 | 13.32 | 19.11 | 85.0 | 0.150 |

## Error by number of reference speakers

NOTSOFAR-1 eval-small, single channel, forced-alignment reference. Each cell is DER % (miss / false alarm / confusion).

| System | 3 (n=18) | 4 (n=52) | 5 (n=60) | 6 (n=14) | 7 (n=16) |
|---|---:|---:|---:|---:|---:|
| pyannote Community-1 | 31.2 (9.7 / 7.4 / 14.1) | 25.1 (9.8 / 6.3 / 9.0) | 32.3 (12.9 / 6.7 / 12.7) | 26.7 (8.1 / 6.6 / 12.0) | 39.4 (17.2 / 4.9 / 17.2) |
| DiariZen WavLM-L-s80 (2-spk overlap) | 21.2 (4.1 / 11.3 / 5.7) | 18.8 (4.9 / 9.2 / 4.6) | 23.7 (6.0 / 9.6 / 8.1) | 23.0 (5.0 / 8.8 / 9.2) | 31.3 (9.8 / 8.8 / 12.7) |
| DiariZen WavLM-L-s80 v2 (4-spk overlap) | 20.2 (3.6 / 11.8 / 4.8) | 18.2 (3.5 / 10.2 / 4.5) | 22.8 (5.0 / 9.9 / 7.9) | 21.4 (4.0 / 9.1 / 8.3) | 29.4 (8.0 / 9.2 / 12.3) |
| Nemotron 3 streaming, latency 30.4 s | 8.7 (5.2 / 2.7 / 0.8) | 7.6 (4.3 / 2.5 / 0.8) | 12.1 (6.8 / 2.6 / 2.7) | 11.6 (5.1 / 2.3 / 4.2) | 17.2 (9.2 / 3.7 / 4.2) |
| Nemotron 3 streaming, latency 1.04 s | 9.9 (5.7 / 2.6 / 1.6) | 8.6 (4.7 / 2.5 / 1.4) | 14.3 (7.6 / 2.5 / 4.2) | 13.5 (6.1 / 2.3 / 5.1) | 20.9 (10.0 / 3.6 / 7.3) |
| Nemotron 3 streaming, latency 0.64 s | 10.5 (6.0 / 2.6 / 1.9) | 9.1 (4.9 / 2.5 / 1.6) | 14.7 (7.8 / 2.6 / 4.4) | 15.3 (6.5 / 2.2 / 6.6) | 20.3 (10.3 / 3.5 / 6.5) |
| Nemotron 3 streaming, latency 0.32 s | 12.0 (6.5 / 2.8 / 2.7) | 9.7 (5.3 / 2.6 / 1.8) | 15.7 (8.5 / 2.6 / 4.6) | 15.8 (7.0 / 2.3 / 6.5) | 22.7 (11.1 / 3.7 / 7.9) |

## Error by overlap ratio of the recording

NOTSOFAR-1 eval-small, single channel, forced-alignment reference. Each cell is DER % (miss / false alarm / confusion).

| System | 0-5% (n=6) | 5-10% (n=6) | 10-20% (n=54) | 20-30% (n=56) | 30-100% (n=38) |
|---|---:|---:|---:|---:|---:|
| pyannote Community-1 | 13.4 (4.3 / 7.7 / 1.5) | 19.0 (6.5 / 7.0 / 5.5) | 24.2 (8.2 / 7.2 / 8.7) | 30.1 (11.0 / 6.5 / 12.6) | 39.8 (17.4 / 5.2 / 17.2) |
| DiariZen WavLM-L-s80 (2-spk overlap) | 10.6 (1.3 / 9.2 / 0.1) | 14.7 (2.1 / 9.9 / 2.7) | 17.8 (3.3 / 10.3 / 4.3) | 22.3 (5.0 / 9.9 / 7.4) | 30.7 (10.3 / 8.3 / 12.0) |
| DiariZen WavLM-L-s80 v2 (4-spk overlap) | 10.9 (1.5 / 9.3 / 0.2) | 15.1 (2.0 / 10.3 / 2.8) | 17.7 (2.8 / 10.6 / 4.3) | 20.9 (4.1 / 10.4 / 6.4) | 28.8 (7.8 / 9.1 / 11.9) |
| Nemotron 3 streaming, latency 30.4 s | 8.2 (2.4 / 3.1 / 2.7) | 5.7 (3.7 / 1.6 / 0.3) | 8.4 (4.5 / 2.5 / 1.4) | 10.7 (5.6 / 2.7 / 2.5) | 14.7 (8.5 / 3.1 / 3.1) |
| Nemotron 3 streaming, latency 1.04 s | 8.9 (2.0 / 2.9 / 3.9) | 6.6 (3.7 / 1.8 / 1.2) | 9.9 (5.1 / 2.5 / 2.4) | 12.8 (6.3 / 2.6 / 3.9) | 17.0 (9.5 / 3.0 / 4.5) |
| Nemotron 3 streaming, latency 0.64 s | 7.2 (2.2 / 2.8 / 2.2) | 7.4 (4.2 / 1.8 / 1.5) | 10.7 (5.3 / 2.5 / 2.9) | 13.0 (6.5 / 2.6 / 3.9) | 17.4 (9.7 / 3.0 / 4.8) |
| Nemotron 3 streaming, latency 0.32 s | 9.2 (2.4 / 2.7 / 4.1) | 7.9 (4.6 / 1.8 / 1.6) | 11.5 (5.8 / 2.5 / 3.1) | 13.9 (7.0 / 2.7 / 4.2) | 19.1 (10.5 / 3.1 / 5.5) |

## Scorer cross-check

The common scorer was compared with the scorer each model's authors ship on 26 system/dataset pairs with the same hypotheses and reference (BUT dscore, the pyannote release benchmark, NeMo DER, LS-EEND metrics.py). The largest DER difference is 0.0009 points. The 10 ms frame analysis behind the breakdown tables differs from pyannote.metrics by at most 0.18% of reference speech time on any recording (`diarization/scorer_crosscheck.csv`).

More tables: `diarization/by_frame_condition.csv` (errors in single-speaker, overlapped and non-speech frames), `diarization/missed_speech_by_turn_length.csv`, `diarization/missed_runs_by_length.csv`, `diarization/missed_speakers.csv`, `diarization/per_recording.csv`.
