# LS-EEND

The author implementation predicts activity for up to eight speakers using a retained streaming state and online attractors. Input is a single 8 kHz waveform. Output is RTTM. This registration uses the simulated 1–8 speaker model. The authors also link separate domain fine-tunes for AMI, CALLHOME and DIHARD. [Paper, IEEE/ACM TASLP 2025](https://doi.org/10.1109/TASLPRO.2025.3597446) · [Pinned author release](https://github.com/Audio-WestlakeU/FS-EEND/tree/adcdde1327bc731cc4e718aa009b8d78317388e5)

Place the checkout in `vendor/ls_eend` and save the authors’ simulated checkpoint in `checkpoints/ls_eend/simu_1-8spk.ckpt`. Downloaded bytes 49,977,074. Observed SHA-256 `9cbaceeae89c0fcca6bf7e38d47f33a0bb5fd6690081bacb72a24345594c9448`. The source does not publish an independent digest. [Author-provided checkpoint](https://drive.google.com/file/d/1uWY8JvjHJJ-SvGiNS-6s3q10g4CY2ePt/view)

The upstream environment pins Torch 1.13. This adapter was run on Python 3.11, Torch 2.7.1, CPU, hyperpyyaml 1.2.2, ruamel.yaml 0.18.17, h5py 3.16.0, SciPy and librosa. It explicitly allows the two container/value classes present in the serialized, hash-checked file. Original feature extraction, recurrent state, median filtering and thresholds are used.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m baselines.ls_eend.run --compare-batch vendor/ls_eend/LS-EEND/test_samples/mix_0000176.wav output.rttm
```

**Official Inference Reproduced.** The author example produced a byte-identical RTTM; batch and streaming predictions passed the upstream match check with maximum absolute difference `4.21e-05`. End-to-end CPU process wall time 9.32 s and peak RSS 1,351,568 KiB with the batch check. On first-60-second, polyphase-downsampled clips of 36 NOTSOFAR dev meetings, DER was 63.54% with overlap, zero collar, aggregate CPU RTF 0.029. This transfer is evaluated on first minutes. No CALLHOME/DIHARD benchmark claim. [Example RTTM and per-session evidence](../../results/rebuild/ls_eend/)

The AMI adaptation uses the author checkpoint `ami.ckpt`, 49,977,074 bytes, SHA-256 `5b1df8f050faabda0432a650567c0e4db9826e54ba7d709677bfe3e62db5a73e`. The AMI config sets the capacity to four, uses 8 kHz audio, cumulative normalization, a threshold of 0.5 and no median filtering. The simulation release above retains its own settings. [Author checkpoint](https://drive.google.com/file/d/1Zbc-8fXr_9kydjYS5SAeIaYDr6O1Ik74/view) · [Original recording condition and split](https://arxiv.org/html/2410.06670v2)

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m baselines.ls_eend.ami data_external/ami_ihm/EN2002a.flac EN2002a.json
```

**Partially Reproduced on the original AMI headset-mix cohort.** On all 16 test recordings, 9.06 hours with 14.58% annotated overlap in speech time, dscore measured 21.9240% DER using the DiariZen AMI references. The paper reports 20.76%. We used the streaming API, polyphase downsampling, author domain configuration and all recording-wide slots. Source Kaldi label directories referenced by the author configuration are local paths. Replacing the scoring transcript with the AMI references shipped with DOVER-Lap yielded 25.8643% on the same output. [Meeting and cost receipts](../../docs/rebuild/ls_ami.json) · [Input checksums](../../docs/rebuild/ami_ihm.json)
