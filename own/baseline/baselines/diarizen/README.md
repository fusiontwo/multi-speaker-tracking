# DiariZen v2

Mono 16 kHz → overlapping speaker turns. Four local concurrent tracks, offline embeddings and VBx clustering. This v2 release is trained on mono input.

[Paper or release](https://arxiv.org/abs/2506.18623) · [Official code at 844f5555b](https://github.com/BUTSpeechFIT/DiariZen/tree/844f5555b0a98acd0931511fc641a8c5b8ba92c7) · [Checkpoint revision](https://huggingface.co/BUT-FIT/diarizen-wavlm-large-s80-md-v2/tree/027b3e221b9d81dce2be794084f1dbd3ba2da403)

## Environment and execution

Use the author DiariZen package and its pyannote fork with the upstream constraints.txt. This host uses Python 3.10 and a soundfile I/O compatibility shim. Both mono releases specify batch size 32 for segmentation and embedding. The runner reads the released config and records the effective values. Pass `--batch-size 4` to replay the older workstation condition.

From the baseline root, install the upstream package at the recorded commit in a dedicated environment. Download the selected revision into `WEIGHTS`. Use an empty output directory.

```bash
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python -m baselines.diarizen.run --embedding WESPEAKER_BIN WEIGHTS OUT mono.wav
```

## Verified weight files

- `plda/plda.npz` · 133,852 bytes · `9b77bcd840692710dd3496f62ecfeed8d8e5f002fd991b785079b244eab7d255`
- `plda/xvec_transform.npz` · 134,376 bytes · `325f1ce8e48f7e55e9c8aa47e05d2766b7c48c4b25b8de8dd751e7a4cc5fbe8f`
- `pytorch_model.bin` · 278,071,526 bytes · `689a10f0cbde6345b4bf9b1670cf3196488634b34e5b07bea0fe40d508e1196b`
- `speaker_embedding.bin` · 26,645,418 bytes · `366edf44f4c80889a3eb7a9d7bdf02c4aede3127f7dd15e274dcdb826b143c56`

## Reproduction and limitations

36 complete NOTSOFAR development meetings. WeSpeaker embedding is an additional required weight. [Measured scores and bootstrap intervals](../../docs/rebuild/scores.json) · [Selection and benchmark requirements](../../docs/rebuild/selection.md)

**Original Benchmark Reproduced on AMI SDM.** Author RTTM and UEM, 16 complete meetings, zero collar and overlap, dscore DER 13.9199% against the release’s 13.9%. Inference took 1,099.19 s on 32,624.30 s of input. NOTSOFAR dev DER was 23.87%. [Original benchmark](../../docs/rebuild/ami_diarizen.json)

The v1 checkpoint used by the DiCoW paper shares this adapter. BUT-FIT/diarizen-wavlm-large-s80-md at revision 6285693ddd5b38e8229acb93f864f3d04a82bee1 estimates the speaker masks independently of the AMI words. On the 16 SDM meetings, the DiCoW authors’ original segment-level pyannote scorer yielded 10.3994% DER and 0.375 mean absolute speaker-count error. Table 1 gives 10.4% and 0.38. **Original Benchmark Reproduced for the upstream diarizer.** Inference took 1,229.07 seconds, RTF 0.0377, peak CUDA allocation 1.77 GB, maximum RSS 2,472,312 KiB. Use the v1 weights with the same CLI and verified WeSpeaker embedding. [Snapshot and component SHA-256](../../docs/rebuild/dicow_diarizen_v1_weights.json) · [Native scoring output](../../docs/rebuild/ami_diarizen_v1_author.json) · [Published benchmark](https://arxiv.org/html/2601.19194v1)
