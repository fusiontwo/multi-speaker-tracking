# Community-1

The official pipeline averages multichannel input and resamples it to 16 kHz. It estimates speaker count and emits overlapping speaker turns using offline VBx clustering.

[Paper or release](https://huggingface.co/pyannote/speaker-diarization-community-1) · [Official code at 78c0d16a5](https://github.com/pyannote/pyannote-audio/tree/78c0d16a5f558adb1024d112e6857b3204b450b3) · [Checkpoint revision](https://huggingface.co/pyannote/speaker-diarization-community-1/tree/3533c8cf8e369892e6b79ff1bf80f7b0286a54ee)

## Environment and execution

pyannote.audio==4.0.4; torch==2.14.1

From the baseline root, install the upstream package at the recorded commit in a dedicated environment. Download the selected revision into `WEIGHTS`. Use an empty output directory.

```bash
python -m baselines.pyannote_community1.run WEIGHTS OUT mono.wav
```

## Verified weight files

- `embedding/pytorch_model.bin` · 26,646,242 bytes · `6f10ff60898a1d185fa22e1d11e0bfa8a92efec811f11bca48cb8cafebefd929`
- `plda/plda.npz` · 133,852 bytes · `9b77bcd840692710dd3496f62ecfeed8d8e5f002fd991b785079b244eab7d255`
- `plda/xvec_transform.npz` · 134,376 bytes · `325f1ce8e48f7e55e9c8aa47e05d2766b7c48c4b25b8de8dd751e7a4cc5fbe8f`
- `segmentation/pytorch_model.bin` · 5,906,507 bytes · `7ad24338d844fb95985486eb1a464e32d229f6d7a03c9abe60f978bacf3f816e`

## Reproduction and limitations

36 complete NOTSOFAR development meetings, mc_plaza_0 channel 0. Output uses regular diarization. [Measured scores and bootstrap intervals](../../docs/rebuild/scores.json) · [Selection and benchmark requirements](../../docs/rebuild/selection.md)

**Original Benchmark Reproduced on AMI SDM.** dscore DER 19.9095% over 16 meetings using the only_words reference and UEM. The model card reports 19.9%. Inference took 482.72 s for 9.06 h. On 36 NOTSOFAR dev meetings the same snapshot gave DER 35.11%. [AMI score and reference hashes](../../docs/rebuild/ami_community1.json)
