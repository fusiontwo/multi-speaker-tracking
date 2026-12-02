### Nemotron 16 GB memory patch vs official code (final)

NeMo 9b3fd80 paths under `nemo/collections/asr/` (features.py sha256 e6d88e90…, sortformer_diar_models.py d50bb944…); patch = `tools/nemotron_lean_frontend.py` v3 (9483387f…).

| Aspect | Changed? | Evidence | Official file:line | Patch file:line |
|---|---|---|---|---|
| math ops | form only (2 ops) | Form only: STFT rebuilt from the same ATen ops; abs(X)^2 row by row. Features bitwise equal everywhere compared. | parts/preprocessing/features.py:452-464 (stft); parts/preprocessing/features.py:659-666 (stft call, abs(X)^2, sqrt) | lean_frontend.py:72-102 (_lean_stft); lean_frontend.py:105-124 (_lean_power_sum); lean_frontend.py:158-170 |
| tensor allocation / lifetime / device | yes (memory only) | Yes, memory only (host waveform, early frees, empty_cache). Peak 9.06 -> 6.09 GiB (NSF), AMI card 13.9 vs ~21.4 GiB. | models/sortformer_diar_models.py:2044 (test_batch .to(device)); models/sortformer_diar_models.py:877 (process_signal .to(device)); parts/preprocessing/features.py:647 (timemask kept) | lean_frontend.py:340 (host batch); lean_frontend.py:308 (.cpu()); lean_frontend.py:132 (H2D inside featurizer); lean_frontend.py:152 (del timemask); lean_frontend.py:97,123,298 (empty_cache) |
| STFT input / output | no (values) | Values no (same input, centre pad, 512-pt R2C, complex64); call path yes. | parts/preprocessing/features.py:455-464; torch/functional.py stft (centre padding) -> at::stft | lean_frontend.py:72-102 |
| padding | no | No; padded feature rows bitwise equal in all 12 pairs. | models/sortformer_diar_models.py:835 (sub-batch trim); parts/preprocessing/features.py:708-718 (mask, pad_to) | lean_frontend.py:279; lean_frontend.py:81-83 (centre pad); lean_frontend.py:211-220 |
| batch composition | no | No; split formula verbatim, spy sub-batches = formula. | models/sortformer_diar_models.py:816-835; e2e_diarize_speech.py:359-367 (presort) | lean_frontend.py:260-279 |
| precision | no | No; float32 features (autocast off) -> bf16, model bf16. | parts/preprocessing/features.py:659,683; modules/audio_preprocessing.py:92-93; e2e_diarize_speech.py:355,432 | lean_frontend.py:158,186 |
| posterior | no (official forward_streaming, same process) | No; predictions bitwise equal (12/12 pairs; 31/31 vs 3000 runs). | models/sortformer_diar_models.py:921 | not patched |
| RTTM | no | No; RTTM hashes equal. | e2e_diarize_speech.py:101,459-467; parts/utils/vad_utils.py:2139-2146 | not patched |
| DER and SCA | no | No; scorer untouched, scores bitwise equal. | metrics/der.py:527-656; metrics/der.py:221-241; recipes/nemo_score.py | not patched |

**(a) Compared directly with the unmodified default path (bitwise equal):** NOTSOFAR-1 SC all 160 recordings (both stacks; features, posteriors, RTTM, DER/SCA at 30.4 and 1.04 s); AMI SDM last card sub-batch [12,16) and AliMeeting Far [17,20) (both stacks; same, 30.4/0.32 s and 30.4 s); patched split loop vs official at max_batch_dur=3000 (AMI SDM, both stacks); cu12 AMI/AliMeeting whole conditions at feature level (2026-11-28 unified-memory features).

**(b) Not runnable unmodified on 16 GB — OPEN:** first card sub-batches AMI SDM/MHM [0,12) (12/16 meetings) and AliMeeting Far/Near [0,17) (17/20 recordings), ~21 GiB each. cu13: no unmodified-default reference at any level; cu12: features only, no end-to-end. Equality there rests on transitivity through the max_batch_dur=3000 route (per-recording features equal; 31/31 end-to-end runs equal to the stored 3000 runs). Closing it needs a >= 22 GiB GPU (not available).
