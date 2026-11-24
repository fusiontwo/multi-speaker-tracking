# MOSS-Transcribe-Diarize

One waveform and text instruction → generated speaker tags, time spans and transcript. Speaker IDs are local to a decode. English word and Mandarin character scoring are recorded separately.

[Paper or release](https://arxiv.org/abs/2601.01554) · [Official code at 79c675f06](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize/tree/79c675f0670cc2f824bcbcdd98263704f40f1f7e) · [Checkpoint revision](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/tree/10304d926740cf5a5cee05a268086e3265197910)

## Environment and execution

transformers==5.6.2, torch==2.7.1+cu128, Python 3.11. Original model and processor code, bfloat16 greedy decoding, sdpa.

From the baseline root, install the upstream package at the recorded commit in a dedicated environment. Download the selected revision into `WEIGHTS`. For MOSS put the upstream checkout in `vendor/moss_transcribe_diarize` or install its package. Use an empty output directory.

```bash
python -m baselines.moss_transcribe_diarize.run --weights WEIGHTS mono.wav
```

## Verified weight files

- `model-00000-of-00001.safetensors` · 1,817,113,576 bytes · `9a0ceb4ab7330357db3ff583dba8d83625d5b733b00e1d55d6970e11b07026c4`
- `tokenizer.json` · 11,423,222 bytes · `bcf03774334462d6e34b5005cb11120a62275f146ee2953e68731ecdbce84fbb`

## Reproduction and limitations

Controlled 30 s NOTSOFAR targets with six paired audio/prompt conditions, 512-token cap. The localized frontend and history experiment is separate from the default official prompt. [Measured scores and bootstrap intervals](../../docs/rebuild/scores.json) · [Selection and benchmark requirements](../../docs/rebuild/selection.md)

**Local Dataset Evaluation Completed.** 36 NOTSOFAR 30 s excerpts yielded 47.83% cpWER on the default mono prompt. On 20 AISHELL-4 excerpts, 2,373 lexical reference characters, cpCER was 9.10%. Tagged and untagged histories, formatting failures and matched unrelated history controls are scored separately. These excerpts do not reproduce the published AISHELL-4 cpCER. [English interventions](../../docs/rebuild/scores.json) · [Mandarin transfer](../../docs/rebuild/transfer.json)

**Official Inference Reproduced · Local Dataset Evaluation Completed.** Using the arithmetic mean of eight far-field channels, the pinned author file generator and the released AISHELL-4 test split, we measured 13.73% cpCER (20-meeting bootstrap 95% CI 11.61–15.84) and 14.12% onset-ordered CER. All 20 meetings returned below the output token cap. For 45,811 seconds of audio, summed generation took 6,706.09 seconds (RTF 0.146), with 7.99 GB peak allocated CUDA memory and 3,065,992 KiB peak process RSS. SGLang-Omni normalization of the same raw outputs gave 13.63% cpCER and 14.05% CER. The paper reports 15.83% cpCER and 14.84% CER. The channel mean supplies one waveform to the acoustic encoder. [Complete corpus scores and denominators](../../docs/rebuild/aishell_moss_mean.json) · [Technical report, sections 3.1 and 4.1](https://arxiv.org/pdf/2601.01554)

On all 20 AISHELL-4 test meetings (12.73 h, channel zero), the released 0.9B model achieved 14.25% cpCER (meeting bootstrap 95% CI 11.75–16.79) on 180,665 lexical characters. Interleaving utterances by onset without speaker labels yielded 13.95% CER. Greedy whole-recording decoding took 8,862.30 s, RTF 0.193, peak CUDA allocation 8.05 GB. No meeting reached the 65,536-token cap. The release reports 15.83% cpCER and 14.84% CER. Section 3.1 of the technical report specifies the mean of the far-field microphones. The first-channel result is a transfer condition. The test recording duration range, mean duration and speaker range match the paper. [Per-meeting evidence](../../docs/rebuild/aishell_moss_long.json) · [Author scores](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)

On the first meeting, the official file inference helper generated 16,218 tokens at 20.99% cpCER. A separate array-input run generated 16,010 tokens at 21.29%. The official helper autocasts feature preparation, while our array-input route used float32 features before BF16 decoding. Applying the latter consistently to all 20 gave 14.26% cpCER. [Matched first-channel results](../../docs/rebuild/aishell_moss_ch0_matched.json)

On the organizer’s 80 held-out NOTSOFAR meetings, 32 generated history tokens increased lexical next-token probability over an empty history. Same-meeting versus unrelated text on the same array yielded +0.0009 bits per lexical token (95% CI −0.0097 to +0.0117). Six free-generation arms yielded 29.65–35.67% cpWER. [All conditions and paired intervals](../../docs/rebuild/heldout_evidence.json)

On the same first microphone and full 20 AISHELL-4 meetings, the released RTTMs give 9.66% DER for generated speaker-tagged spans versus 10.61% for Nemotron (paired difference −0.94 pp, meeting 95% CI −2.93 to +0.83). During at least three simultaneous speakers the difference was −8.15 pp [−12.12, −5.07] on 221.81 reference speaker-seconds. The corresponding five-venue bootstrap interval was [−13.16, −5.07]. Both systems missed 166 of 797 long-silence returns. Including all nonempty TextGrid annotations yields different event counts and rates. The systems use different training and architectures. [Matched waveform and event scoring](../../docs/rebuild/aishell_identity.json)

With one complete meeting decoded again in fresh processes, both the first-microphone FP32 route (16,010 tokens) and eight-microphone mean author route (16,072 tokens) reproduced their transcript and attributed intervals exactly. Across 20 meetings the routes differed by −0.53 percentage points of cpCER (meeting-paired 95% CI −1.86 to +0.26). Channel selection and feature-extraction precision both vary in this comparison. [Paired differences and rerun hashes](../../docs/rebuild/aishell_channel_comparison.json)
