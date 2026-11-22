# Six baselines for quantitative comparison

Qualification is specific to the input information, task and evaluation population. The main comparisons use two locally trained systems and different recognition tasks. The previous evaluation reports retain the training, engineering and exploratory evidence.

| Grade | Method | Eligible comparison / empirical result |
| --- | --- | --- |
| A | SpatialNet-Small | 4,479 utterances across nine test parents. Raw 26.45%; 10k energy 22.38%; transcript oracle 20.50%. |
| A | MCA-DCF-DS (local MC branch) | Four additional independent meetings, 5,194 words. Pooled tcpWER 37.79% raw, 29.21% separated. |
| B | PATSE | LOCATA evaluation, 13 recordings and 39 targets. Raw eSTOI 0.183, local output 0.252, paired gain +0.069 (95% recording interval +0.058 to +0.081). |
| B | PhaseCoder | NOTSOFAR held-out identity transfer, 12,778 probes / 129 meetings. PhaseCoder 52.52%, IPD 53.21%. |
| B | ArrayDPS | NOTSOFAR four-second two-speaker excerpt, 20 words. Raw cpWER 50%, separated 95%. Ten LibriCSS dev excerpts, 228 words, one parent: raw 74.56%, five-sample mixture-ML 81.14%. |
| C | Beyond DER (local TA) | NOTSOFAR release test, 129 meetings / 29,777 turns. Local DER 67.83%: miss 16.79, false alarm 16.16, confusion 34.88 percentage points. |

A requires verified weights, real end-to-end inference and a held-out comparison for the named task. B denotes a usable conditional extraction, separation or feature comparison. C identifies a local reproduction whose author-level or confirmatory interpretation is unresolved.

The complete machine-readable table identifies the exact weight file and SHA-256, source differences, task, evidence and replay command for each model. See results/tables/paper_baseline_qualification.csv. Results/tables/active_baseline_datasets.csv records eligibility on LibriCSS, MCoRec, NOTSOFAR and WOLF. MCoRec test provides rosters and WOLF lacks verified speaker-time labels; these sets cannot supply the same scored endpoints.

## SpatialNet on LibriCSS release excerpts

Seven synchronized channels enter the official Small architecture. Within each provided excerpt, the maximum total squared waveform energy fixes the selected stream. A tie chooses slot zero. This decision precedes ASR and has access only to the two separated waveforms. For the oracle audit both streams are independently recognized and the lower edit distance determines the output. The raw comparator is channel zero.

The original BLSTM/Kaldi decoder uses LM weight 15 and word insertion penalty 0.5, fixed on raw development. Source and asset hashes are retained for every batch. The split uses session0 for development (six recordings; 10,798 words) and sessions1–9 for test (54 recordings; 96,585 words), with no recording or parent overlap. Known excerpt boundaries are provided in every arm.

| System | Dev WER | Test WER | Test I | Test D | Test S |
| --- | --- | --- | --- | --- | --- |
| Raw ch0 | 24.96% | 26.45% | 2734 | 6636 | 16180 |
| 2,100 · energy | 25.19% | 27.01% | 2725 | 7165 | 16201 |
| 2,100 · oracle | 23.62% | 25.72% | 2312 | 6864 | 15661 |
| 10,000 · energy | 21.77% | 22.38% | 2348 | 4784 | 14481 |
| 10,000 · oracle | 19.49% | 20.50% | 2026 | 4056 | 13716 |

![paper_qualification/spatialnet_selection](../figures/paper_qualification/spatialnet_selection.png)

LibriCSS excerpts use the release utterance boundaries and the same BLSTM/Kaldi decoder. Circles select the maximum-energy output without a transcript. Diamonds select the output with fewer reference word errors. Open and filled model symbols denote 2,100 and 10,000 updates. Population WER is word-weighted. The nine paired test gains each use one distinct parent session. Positive gain indicates fewer word errors.

The first-epoch transcript-assisted advantage on test is 1.88 percentage points over the fixed energy decision. The historical first-epoch development oracle was 19.43% using a CUDA acoustic recognizer. Here both checkpoints use CUDA separation and the same CPU recognizer as the raw control, yielding 19.49% for the development oracle. The aggregate difference does not isolate a single numerical cause. Reference edits are recomputed per utterance and both complete hypotheses are archived.

## Recording independence and source reuse

The release replays some LibriSpeech utterances across recording splits. The source audit found 430 shared source IDs. The primary table preserves the official test population. Two prespecified sensitivity analyses exclude all Dev-repeated source IDs, then also exclude the 216 previously inspected 2,100-update test excerpts. The entire test split was historically scored with raw and 1,000-update weights. This is session-held-out evaluation under a frozen rule; the corpus is familiar to the project.

| Test population | Excerpts | Words | Raw | 10k energy | 10k oracle |
| --- | --- | --- | --- | --- | --- |
| Release | 4479 | 96,585 | 26.45% | 22.38% | 20.50% |
| Unseen source IDs | 3533 | 76,949 | 26.87% | 22.54% | 20.78% |
| Unseen IDs outside earlier 216 | 3361 | 73,129 | 26.95% | 22.60% | 20.88% |

Raw minus 10k energy is 4.08 percentage points on test. The paired 95% nine-parent bootstrap interval is 3.37 to 4.86. Replayed material can correlate parents. A development interval across parents cannot be estimated with one parent.

Development and test I/D/S, all three test populations and cluster intervals are in results/tables/paper_spatialnet_wer.csv. Signed sample decisions and both stream transcripts are in results/metrics/paper_qualification/spatialnet/{dev,test}/ under the corresponding update count. The paired ledgers retain parent, recording, source ID, word count and edits. One local training epoch is qualified; full author training and continuous conversation transcription are outside this result.

## MCA on NOTSOFAR meetings

A single local four-speaker-plus-noise checkpoint, estimated enrollment and activity threshold 0.50 feed the predecessor RTTM crop writer. Both arms use identical output speaker IDs and sample bounds, at least 0.20 s, one physical seven-channel array per meeting, organizer Whisper Large-v3, CHiME normalization and five-second tcpWER collar. Reference transcripts and speaker labels enter only the scoring and retrospective error audit.

| Meeting | Role | Words | Crops | Raw | Separated | Gain (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| MTG_32000 | debug | 1431 | 228 | 38.64% | 26.00% | +12.65 |
| MTG_30932 | development | 1541 | 119 | 92.86% | 82.28% | +10.58 |
| MTG_32264 | earlier independent | 1591 | 207 | 49.03% | 36.27% | +12.76 |
| MTG_32339 | additional independent | 1331 | 147 | 27.50% | 19.46% | +8.04 |
| MTG_32319 | additional independent | 1213 | 129 | 23.83% | 17.31% | +6.51 |
| MTG_32325 | additional independent | 1323 | 156 | 32.88% | 23.43% | +9.45 |
| MTG_32045 | additional independent | 1327 | 237 | 65.79% | 55.61% | +10.17 |

![paper_qualification/mca_meetings](../figures/paper_qualification/mca_meetings.png)

One physical seven-channel array per NOTSOFAR meeting. Both arms use identical estimated speaker tracks and sample boundaries, organizer Whisper Large-v3 and a five-second tcpWER collar. The meeting above the dashed line was the earlier independent test. The four other meetings were registered together before scoring. Panel (b) pools 5,194 reference words from these four additional meetings.

MTG_32000 was used for debugging despite its release-test label. MTG_30932 is release development. MTG_32264 was frozen in the prior round. Four subsequent meetings were registered by the next four hashes in the same untouched eligible ranking. No replacement, retuning or reference RTTM was used. All additional arrays are mc_plaza_0. This pool concerns local MCA development and selection; other methods previously processed some test audio.

## Meeting error accounting

| Independent cohort | Meetings | Words | Raw pooled | Sep. pooled | Raw macro | Sep. macro |
| --- | --- | --- | --- | --- | --- | --- |
| Earlier | 1 | 1,591 | 49.03% | 36.27% | 49.03% | 36.27% |
| Additional | 4 | 5,194 | 37.79% | 29.21% | 37.50% | 28.95% |
| Combined | 5 | 6,785 | 40.43% | 30.86% | 39.80% | 30.42% |

| Four new meetings | Insertions | Deletions | Substitutions | Duplicate pairs | Insertions in pairs |
| --- | --- | --- | --- | --- | --- |
| raw | 854 | 602 | 507 | 588 | 370 |
| separated | 703 | 549 | 265 | 147 | 132 |

Separation improved tcpWER in 4/4 new meetings. The pooled gain was +8.59 percentage points, with a descriptive paired meeting-bootstrap interval of 7.30 to 9.81. Individual separated tcpWER ranged from 17.31% to 55.61%. Four meetings provide limited information about corpus-wide variation.

Of 17 reference meeting-speakers, 1 lacked a matched estimated track under whole-meeting maximum-overlap assignment. Speakers with zero correctly aligned ASR words numbered 1 for raw and 1 for separated audio. A duplicate candidate is two equal normalized word tokens on different outputs with overlapping timestamps. An insertion can participate in multiple pairs. The table counts participating insertion tokens only once.

The historical 230.05% tcpWER arose when an unsupervised noise head won the maximum-mask competition and every speech stream took the same mask floor. This fault score is excluded. The repaired branch preserves SC initialization and enrollment semantics and uses native noise labels. It passed fixed-target one-, two- and four-speaker tests. Its local training used 12 train and 12 development windows and 240 updates. Official final MC weights, published all-channel NSD fusion and independent RTM-teacher adaptation are absent from this evaluated branch.

## Conditional components and limited reproduction

### PATSE

LOCATA evaluation, 13 recordings and 39 targets. Raw eSTOI 0.183, local output 0.252, paired gain +0.069 (95% recording interval +0.058 to +0.081). Local TIGER/MCFF, DOA encoder and conditioner reconstruction. 2,152 updates over 71 training rooms. Measured oracle direction and fixed reference delay. Author weights and verified per-target DOA in the four primary corpora unavailable.

### PhaseCoder

NOTSOFAR held-out identity transfer, 12,778 probes / 129 meetings. PhaseCoder 52.52%, IPD 53.21%. Official JAX model and 95 weight leaves, compatible OCDBT restore. Nominal array geometry and oracle solo enrollment for this transfer task. Physical angle/distance error needs coordinate labels; independent registered localization checks are archived separately.

### ArrayDPS

NOTSOFAR four-second two-speaker excerpt, 20 words. Raw cpWER 50%, separated 95%. Ten LibriCSS dev excerpts, 228 words, one parent: raw 74.56%, five-sample mixture-ML 81.14%. Official diffusion EMA, blind RIR inference and 400-step posterior sampler. Released-code parameter profile. Source count and crop provided; sample size and oracle inputs limit independent whole-meeting comparisons.

### Beyond DER (local TA)

NOTSOFAR release test, 129 meetings / 29,777 turns. Local DER 67.83%: miss 16.79, false alarm 16.16, confusion 34.88 percentage points. TA/EDA and loss variants reconstructed. This score uses local TA with Dev-calibrated activity 0.25, existence 0.50. No paper 80k-hour simulation pretraining. The test inputs had already informed investigation of the 95.35% result, limiting a confirmatory claim.

Beyond DER’s full-meeting identity mapping was applied consistently. A direct review of 24 waveform/timeline windows found 11 empty activity predictions at 0.50 and zero at 0.25. The largest clock discrepancy was 2.625 ms. Calibration accounts for much of the activity miss; identity confusion accounts for 34.88 points at the chosen threshold. These findings describe the trained local TA.

ArrayDPS additional acoustic evidence includes 13 source images from five simulated NOTSOFAR development crops and static LOCATA. On 13 LOCATA evaluation recordings (39 targets), eSTOI was 0.183 raw and 0.101 separated.

In the earlier registered RSL2019 single-target evaluation, the official PhaseCoder four-microphone input reached 9,107/12,220 within 10 degrees across 80 recordings. On the registered first-eight-channel LOCATA evaluation with the official Colab decoder, none of the 236 task-1 or 275 task-2 active frames met the 10-degree criterion. The geometry, signal level, frame definition and source association limit comparisons across those conditions. See results/metrics/phasecoder_rsl_test/channel_subsets/scores/summary.json and results/metrics/phasecoder_locata/analysis/summary.json.

Replay and integrity materials are in docs/paper_baseline_qualification.md, results/tables/paper_baseline_qualification.csv, results/metrics/paper_qualification/ and results/logs/paper_qualification_delivery.json. All six systems have trained weights and actual inference under the conditions recorded there.
