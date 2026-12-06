# Corrected paired Gate 3 diagnostic

| Endpoint | Quiet /16 | Joint /16 | Original /16 | Switched /16 | Original / switched SI-SNRi (dB) |
|---|---:|---:|---:|---:|---:|
| release85 held-out | 15 | 15 | 16 | 15 | 14.20 / 12.85 |
| prior paired held-out | 5 | 1 | 10 | 6 | -7.35 / -8.55 |
| corrected held-out | 5 | 0 | 10 | 3 | -8.39 / -8.97 |
| corrected gate | 9 | 7 | 16 | 7 | 11.29 / -6.93 |

Release control passed = True. Registered corrected transfer criteria passed = False.

[All endpoint and control scores](run-h116Q4mE/comparison.json)

Charged GPU time 167.9 s. The historical Gate 3 switch result was 2/16. This run ends at the diagnostic gate.
