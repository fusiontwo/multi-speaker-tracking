# DOVER-Lap

DOVER-Lap reconciles speaker identities across RTTM hypotheses and votes on overlapping activity. It processes complete recordings offline. The input contains no samples, microphone coordinates or transcript. This algorithm has no learned parameters, checkpoint or checkpoint checksum. In the microphone experiment, each hypothesis came from the same frozen Nemotron acoustic model on a different microphone. This tests agreement between spatially separated observations. [Author code at 0166e2df83bc1cc32cd81fa278cc728276ca396a](https://github.com/desh2608/dover-lap/tree/0166e2df83bc1cc32cd81fa278cc728276ca396a) · [SLT paper](https://arxiv.org/abs/2011.01997)

Use Python 3.11, NumPy, SciPy, click, intervaltree and spy-der 0.4.1. Clone the pinned upstream checkout into `vendor/dover_lap` and install its requirements in the evaluation environment. The adapter calls the unmodified official CLI. Give each new run a fresh output filename.

```bash
python -m baselines.dover_lap.run combined.rttm vendor/dover_lap/egs/ami/rttm_test_*
spyder vendor/dover_lap/egs/ami/ref_rttm_test combined.rttm
```

**Original Benchmark Reproduced for the released AMI fusion example.** The three author hypotheses produced byte-identical RTTM to the supplied result, SHA-256 `cd4cdac8428d714e6ebcad96adb1238e4dfc6a61701fe8b31edf2cef0d2d269a`. DER was 19.86%, comprising 9.96% miss, 2.16% false alarm and 7.75% confusion before rounding. This replays the fusion stage from the provided hypotheses. [Original example and independent score](../../results/rebuild/dover_lap/)

**Local Dataset Evaluation Completed.** On 80 NOTSOFAR test meetings, default rank voting with released Hungarian mapping processed 3 or 7 Nemotron channel hypotheses, without gold speech activity or counts. We chose Hungarian mapping for the 7-input scaling. First microphone, seven copies of the first microphone, three physical microphones, and all seven microphones yielded 17.56%, 17.56%, 16.94% and 16.72% DER. Each extra physical channel requires a separate acoustic pass. Offline consensus cannot recover speech missed by every input. [Per-meeting metrics, events and compute](../../docs/rebuild/test_consensus.json)

## Original ensemble benchmark

The 2020 source at 81fd7b2 produced the author fusion RTTM twice from the same three archived inputs. The original md-eval gives 20.50% DER. A new x-vector run from all sixteen AMI headset mixtures covers the common frontend of two input systems. The trained AMI RPN and overlap detector are still required to reconstruct all three input hypotheses. [Paper-era evidence](../../results/reproduction/track_a/dover_paper.json) · [Raw input verification](../../results/reproduction/track_a/dover_xvector.json)
