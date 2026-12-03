# Continuous rotation endpoint

The fixed 1.5M model completed 48,000 updates on 6,144,000 training examples. Both evaluation sets use the same 512 held-out utterance excerpts, source directions and ranges. Forced-direction Acc@10 was 7.62% on independent rotations of the training circle and 7.62% on the original arbitrary arrays. Their difference was +0.00 percentage points.

| Held-out set | MPE | Forced hits / n | Acc@10 | MAE | All-class hits / n | Abstentions / n | Emitted MAE (n) |
|---|---|---:|---:|---:|---:|---:|---:|
| circle | correct | 39/512 | 7.62% | 85.71° | 39/512 | 0/512 | 85.71° (512) |
| circle | deranged | 39/512 | 7.62% | 85.71° | 39/512 | 0/512 | 85.71° (512) |
| arbitrary | correct | 39/512 | 7.62% | 85.71° | 39/512 | 0/512 | 85.71° (512) |
| arbitrary | deranged | 39/512 | 7.62% | 85.71° | 39/512 | 0/512 | 85.71° (512) |

On identical waveforms, the correct-minus-deranged coordinate difference in forced Acc@10 was +0.00 points for the circle and +0.00 points for arbitrary arrays. The arbitrary-array distribution also changes aperture and vertical coordinates. These are single-seed, synthetic azimuth diagnostics. The earlier K4 record contains no measured endpoint on unseen rotations of its circle. [Registered design](PROTOCOL.md) · [Per-example predictions and geometry](predictions.npz)

The leased run took 877.6 s after 7820.7 s of queue wait. Telemetry recorded 289 samples with a process VRAM peak of 2888 MiB, a whole-device peak of 2960 MiB and a sampled worker peak RSS of 1.87 GiB. [Resource measurements](telemetry.csv) · [Verification](verified.json)

The final named parameter tree passed reload and digest verification. Load it using the existing recipe's `R.load_trained_model(checkpoint_path)` with repeat layout. The checkpoint SHA-256 is `c3baf150ceb4cd3b93777458dda2b210839684920cd42fd290259b9f8663ae78`. [Final weights](final-params.npz) · [Configuration and history](result.json)
