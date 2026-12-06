# Full-scene dITD results

| Condition | Scenes | Mic pairs | Independent CPU, µs | Release scorer on CPU lags, µs | Local AMP A and B, µs | Paper, µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1_4ch_fixed | 500 | 3,000 | 5.000000 | 5.000000 | 5.291667 | 5.00 |
| 9ch_unmatch | 500 | 18,000 | 7.576389 | 7.576389 | 7.930556 | pooled only |
| 10ch_unmatch | 500 | 22,500 | 6.238889 | 6.238889 | 6.777778 | pooled only |
| pooled_9_10_unmatched | 1000 | 40,500 | 6.907639 | 6.907639 | 7.354167 | 6.89 |

On the 1,000 native scenes, the independent and release lag implementations differed on 0 enhanced and 0 target pair lags. Their scene scores differed on 0 scenes. The local CPU and AMP executions agreed on 737 scene scores. The CPU value was higher on 96 and lower on 167.

The independent CPU mean differs from the printed native aggregate by +0.017639 µs. The local AMP mean differs by +0.464167 µs. The manuscript supplies the only author aggregate identified for native 9/10. Native scene-level attribution to the paper run requires author per-scene scores or corresponding enhanced outputs.

The original-release fixed-four comparison agreed with 500 of 500 public author scores on the fresh CPU path and 487 of 500 on the local AMP exports. In the same-waveform positive control, the archived local estimates recovered 500 of 500 author scores and all three scoring paths agreed on 500 scenes.

Each CSV row identifies the paper aggregate, any public author scene value, both local evaluator exports, and the hash of the CPU prediction. A WAV path identifies retained local FP32 bytes. An empty WAV path identifies a freshly scored prediction retained as a hash and signed lags. [Per-scene comparisons](scenes.csv) · [All counts and signed differences](summary.json) · [Source provenance](README.md)
