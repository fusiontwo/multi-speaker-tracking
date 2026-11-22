# Required PATSE supervision

No manifest for the original50h/6h corpus is currently available. This document defines an executable input contract, not a claim that missing data have been prepared.

The root JSON contains `schema: "patse_aligned_supervision_v1"`, `purpose: "research_training"`, and an `examples` array. Every example supplies nonempty `id`, `path` (relative to the manifest), `sha256`, `split` (`train` or `dev`), `session`, `room_id`, `target_id`, lists `speaker_ids` and `source_utterance_ids`, plus `geometry_provenance`, `reference_provenance`, `activity_provenance`. The target must belong to the speaker list. Session, room, speaker, source-utterance and file-hash groups must be disjoint between splits. This conservative room policy is an explicit local choice, not an established author split.

Each NPZ contains exactly aligned data:

| Key | Meaning / shape |
|---|---|
| `mixture` | float32 `[4,L]`, original physical microphone order |
| `reference` | float32 `[L]`, explicitly identified clean/direct/early target convention |
| `silent_mask` | bool `[L]`, true means target silent; documented annotation rule |
| `microphones_m` | `[4,3]` coordinates in metres, same order as audio |
| `source_direction` | unit vector `[3]` in the same coordinate frame, fixed over the example |
| `sound_speed_m_s` | positive scalar; provenance belongs in geometry record |
| `sample_rate` | scalar16000; no implicit resampling |

Every item must contain silent and active regions, with nonzero target energy in its active region. The paper does not define aggregation for absent regions, so the driver refuses such items rather than inventing a loss branch. Sample length is an explicit CLI choice. No cropping, per-channel gain normalization, source alignment or phase adjustment is hidden in this adapter.

`purpose: "synthetic_software_contract"` is reserved for explicit tests and is rejected by the research-training CLI. Hash verification and all split checks run before allocating the model. Train/dev loss and checkpoint selection require no test labels. A local target convention different from the paper must remain separately reported even when the full training code runs.
