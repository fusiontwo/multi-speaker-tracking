# SPATEX

The released variable-array epoch-85 model extracts one target image on each input microphone. It was trained with 2–8 microphones. The local CLI also accepts the paper’s 9- and 10-microphone extrapolation inputs. Supply synchronized 8 kHz signals, matching ordered microphone coordinates in metres and the target azimuth measured from +y toward +x. Target azimuth from the simulator is an oracle. The model has no speaker enrollment or long-form identity tracking. [November 2026 preprint](https://arxiv.org/abs/2611.03119) · [Official code and checkpoint](https://github.com/Wenanzhi/SPATEX/tree/9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05)

Clone that commit to `vendor/spatex`. The checkout includes `checkpoints/spatex_variable.pt`, 18,513,888 bytes, SHA-256 `99d873350c1346f6ded2bb1fc45c055381412b8f2d1bf1f2e4f2f7324896d815`. Configuration SHA-256 is `0ec5d5d8f1430ad41dec9acf233f6e3d13b26816b40a909907cb8945808c18a3`. Install its requirements in an isolated environment. The tested stack uses Python 3.11, PyTorch 2.7.1+cu128 and pyroomacoustics 0.9.0. Benchmark scoring also requires pesq and pystoi.

```bash
python -m baselines.spatex.run --mixture mix.wav --geometry array.json --azimuth 45 --output target.wav --device cuda
```

Three public 6-second examples reproduced the authors’ float estimate within 46.7–48.0 dB reference-channel SI-SDR from the distributed PCM16 inputs. The released benchmark was regenerated on LibriSpeech test-clean with 500 scenes in each of the fixed, matched and unmatched geometry conditions, at 2 s. The authors do not distribute the paper’s exact evaluation WAVs. Configuration replay and oracle cue sensitivity are documented separately. [Three benchmark tables](../../results/rebuild/spatex/metrics) · [Examples and paired cue measurements](../../results/rebuild/spatex/cues.json)


On real LOCATA benchmark2 tasks 4 and 6, the six two-talker recordings with motion, use of current optical target direction yielded 10.84 dB of target-versus-competing-speech power selectivity. A four-second-old direction yielded 5.30 dB, the initial direction −0.77 dB. Each arm uses the same complete 2 s blocks and eight real microphones. These are oracle direction conditions. The paired current-minus-lag difference was +5.54 dB [2.83, 9.15] across recordings. The metric uses separately scored target-only and competing-speaker-only intervals and has no isolated-source assumption. [Protocol and CI](../../docs/rebuild/locata_spatex.json)
