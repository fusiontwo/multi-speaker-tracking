# Full-duration paired-supervision diagnostic

| Split and endpoint | n | Original / switched hits | Joint | Original / switched SI-SNRi (dB) | D (dB) |
|---|---:|---:|---:|---:|---:|
| gate 85 | 16 | 16 / 15 | 15 | 14.88 / 13.98 | 79.57 |
| gate initial | 16 | 16 / 2 | 2 | 14.20 / -9.70 | 43.03 |
| gate standard | 16 | 16 / 3 | 3 | 13.73 / -9.00 | 39.11 |
| gate paired | 16 | 16 / 7 | 7 | 11.42 / -6.11 | 40.68 |
| validation 85 | 16 | 15 / 16 | 15 | 13.49 / 14.05 | 77.73 |
| validation initial | 16 | 8 / 8 | 2 | -10.20 / -5.02 | 1.75 |
| validation standard | 16 | 6 / 7 | 1 | -11.53 / -4.78 | -1.53 |
| validation paired | 16 | 7 / 10 | 3 | -8.72 / -5.43 | 2.63 |
| known4 85 | 4 | 4 / 3 | 3 | 13.34 / 9.84 | 56.71 |
| known4 initial | 4 | 4 / 0 | 0 | 13.95 / -7.49 | 40.29 |
| known4 standard | 4 | 4 / 0 | 0 | 13.60 / -7.30 | 37.07 |
| known4 paired | 4 | 4 / 4 | 4 | 12.62 / 4.46 | 52.97 |
| dev4 85 | 4 | 4 / 4 | 4 | 12.53 / 12.44 | 67.59 |
| dev4 initial | 4 | 2 / 2 | 1 | -6.76 / -6.60 | 3.63 |
| dev4 standard | 4 | 2 / 2 | 1 | -6.34 / -6.28 | 2.63 |
| dev4 paired | 4 | 2 / 4 | 2 | -4.74 / -6.01 | 6.54 |

On 16 independent dev mixtures, paired minus standard gave +2 joint handoffs, -0.66 dB switched SI-SNRi and +2.81 dB original SI-SNRi. The registered validation composite was unmet.

| Validation control | Requested joint /16 | Shuffled joint /16 | Zero joint /16 |
|---|---:|---:|---:|
| 85 | 15 | 3 | 0 |
| initial | 2 | 2 | 0 |
| standard | 1 | 2 | 0 |
| paired | 3 | 4 | 0 |

[Complete control scores, contrasts, and gate comparisons](run-eUXYFuCh/comparison.json)

Original 16-scene Gate 3: loss 0.4915 to 0.0986 (ratio 0.201), original SI-SNRi 14.20 dB, leakage -29.13 to -37.45 dB, finite recorded gradients across all three holds, normal 16/16 and switched 2/16 (required 12/16 each).

Charged GPU time 4.82 min of 50 min. Highest committed-stage allocated/reserved VRAM 4.82/5.38 GiB.

Historical Gate 3 ended NOT PASS (hold3 switch 2/16). This controlled continuation is a separate experiment.

[Lease accounting](run-eUXYFuCh/leases.jsonl) · [Resources](run-eUXYFuCh/resources.json) · [Registration](PREREG.md)
