# Clean-input Nemotron repeatability on AMI SDM at 0.32 s

0 of 2 fresh repeats have been scored in this report.
The original jobs each logged seed 42. These repeats use the same initialization, original manifests, BF16 and the unmodified 3,000-second feature budget. The input receipt checks the WAV bytes and decoded PCM against the AMI provider for all 16 recordings. [Registration and command history](registration.json) · [Queue status](status.json)

| Observation | DER % | SCA % | Count MAE |
|---|---:|---:|---:|
| A | 13.391780 | 87.50 | 0.125 |
| B | 13.088690 | 87.50 | 0.125 |

| Left minus right | Identical RTTMs / 16 | Identical posteriors / 16 | Corpus DER difference, pp | TS3003c contribution, pp |
|---|---:|---:|---:|---:|
| A minus B | 0 | 0 | +0.303090 | +0.278113 |

## TS3003c

A minus B yielded +66.554 error speaker-seconds on TS3003c, including +44.175 missed, +21.844 confused and +0.535 false-alarm speaker-seconds. The largest absolute one-minute difference was +38.402 s in [840, 900) s.

[Per-recording metrics and hashes](baseline-recordings.csv) · [Component and timing comparisons](baseline.json)
