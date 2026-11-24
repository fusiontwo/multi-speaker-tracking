# Nemotron 3 Diarization

Mono 16 kHz → overlapping segments for up to eight identities. The streaming entry feeds ordered chunks and propagates the speaker cache, then postprocesses the assembled logits.

[Paper or release](https://arxiv.org/abs/2611.12246) · [Official code at 7133c6aa7](https://github.com/NVIDIA-NeMo/Speech/tree/7133c6aa74c2940694260a22dee0bf1da27bb24b) · [Checkpoint revision](https://huggingface.co/nvidia/Nemotron-3-Diarization/tree/52a432672732425e4c19765b9fec9b5810e6f4ba)

## Environment and execution

torch==2.7.1+cu128; transformers==5.24.0, tokenizers==0.23.3. Transformers tag commit 89c632fd826f68ecadd176320e9b2c070918f4f2. Optional NVIDIA native binary 0.3.0 at 20999cc921d2b14aa58708f61756a8b2e787ba20.

From the baseline root, install the upstream package at the recorded commit in a dedicated environment. Download the selected revision into `WEIGHTS`. Use an empty output directory.

```bash
python -m baselines.nemotron3_diarization.transformers_run --mode offline WEIGHTS OUT mono.wav
```

## Verified weight files

- `Nemotron-3-Diarization.q8_0.gguf` · 107,012,128 bytes · `08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1`
- `model.safetensors` · 396,954,592 bytes · `c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6`

- `Nemotron-3-Diarization.nemo` · 198,676,480 bytes · `867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d`

## Reproduction and limitations

Author example, 36 complete NOTSOFAR dev meetings and CPU Q8 streaming. Change --mode to low_latency to replay the cached profile. The native adapter accepts audio, output and --weights. [Measured scores and bootstrap intervals](../../docs/rebuild/scores.json) · [Selection and benchmark requirements](../../docs/rebuild/selection.md)

**Official Inference Reproduced and Local Dataset Evaluation Completed.** Full AMI SDM test with the specified forced alignments yielded 11.3478% DER against the author 11.14%, inference 35.87 s over 9.06 h. NOTSOFAR dev DER was 17.76% offline and 18.99% low latency. AISHELL-4 full test ch0 DER was 10.6083%, using the DiariZen RTTM/UEM. [AMI](../../docs/rebuild/ami_nemotron_forced.json) · [AISHELL-4](../../docs/rebuild/aishell_nemotron_full.json) · [Input interventions](../../docs/rebuild/transfer.json)

On the official NOTSOFAR 80-meeting test roster the first plaza microphone yielded 17.56% DER. An independently designated rockfall microphone yielded 16.84%. Seven plaza microphones yielded 16.72% with downstream DOVER-Lap, with a sevenfold increase in model passes. CHiME-6 transfer used identical time windows on each available array at two dinners. [Per-microphone scores](../../docs/rebuild/test_consensus.json) · [Room and device scores](../../docs/rebuild/chime_rooms.json)

The unmodified NeMo author evaluator at the pinned commit loaded the native checkpoint, used BF16 plus the 30.4 s streaming state machine and scored 11.1231% in independent dscore on all 16 AMI SDM meetings (card 11.14%). The 1.04 s native CPU Q8 stream emitted the first frame after 1.21 s median on the 80 held-out first minutes. [Native evaluation](../../docs/rebuild/ami_nemo_native.json) · [CPU latency trace](../../docs/rebuild/stream_latency.json) · [Native replay](../../docs/rebuild/replay.md)

Native AMI SDM evaluation at 1.04 s and 0.64 s yielded 12.7458% and 13.3402% DER using the corresponding published cache and chunk settings. All sixteen 1.04 s RTTMs matched across independent processes. Released values for these operating points are 12.80% and 13.06%. [1.04 s](../../docs/rebuild/ami_native_1.04s.json) · [0.64 s](../../docs/rebuild/ami_native_0.64s.json)


On the original NOTSOFAR1 SC test, all 160 released device recordings and the card's FastMSS forced-alignment RTTMs yielded 11.0605% DER (author 11.00%). For 70 three/four-speaker and 90 five/seven-speaker device recordings, the measured DERs were 7.87% and 13.38%. NVIDIA counts devices separately; uncertainty here resamples their 80 parent meetings. The same native weights on the 16 AMI headset mixes yielded 9.2586% (author 9.25%). [SC recording and gold-label identities](../../docs/rebuild/notsofar_sc_inputs.json) · [SC native score](../../docs/rebuild/notsofar_sc_native.json) · [AMI headset score](../../docs/rebuild/ami_nemo_native_headset.json)

On the same 16 AMI SDM meetings at BF16 and 30.4 s, batch one produced identical RTTMs and 11.1231% DER at feature budgets of 36,000 and 2,500 s. At the fixed 2,500 s budget the evaluator batch argument 32 (actual maximum 16) yielded 11.0601%, forward 11.999 s versus 14.187 s for batch one. All 16 hypothesis hashes changed. At batch 32 and the 36,000 s default, CUDA exhausted the available 15.44 GiB device (6.80 GiB requested with 6.37 GiB free). [Batch one](../../docs/rebuild/ami_nemo_native_single_capped.json) · [Batch 32](../../docs/rebuild/ami_nemo_native_batch32.json) · [Failure at the default budget](../../results/rebuild/ami_nemo_native_high_default/author.log)

In the CPU Q8 live posterior run, the correct recording-local slot became available within one second of 707/2,370 annotated onsets (29.83%, meeting bootstrap 27.38–32.44%) and within two seconds for 1,870/2,370. After 30 seconds, 11/84 late first appearances met one second. This uses 80 ms of contiguous activity and a retrospective first-minute permutation solely for scoring. [Full onset and deadline results](../../docs/rebuild/stream_identity.json)
