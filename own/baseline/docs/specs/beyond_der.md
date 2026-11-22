# Beyond DER — implementation specification and audit

[2026-11-22 공개 자료, 실제 감독 학습, 동일 음원의 복구·화자 ID 검증 및 실행 명령](../measured_recovery_followup.md)

Source: [target paper](https://arxiv.org/abs/2609.27315). This is a **paper-based EEND-TA/EDA architecture and objective reconstruction with supplementary local TA training, not the original pretrained reproduction**. The exact author checkpoint/repository was not found in the checked sources. Searches cover Fano's research page and public repositories, exact-title GitHub queries and Hugging Face model searches; raw responses are in `docs/sources/asset_search`. Generic EEND/EDA checkpoints are different architectures/training and are not substituted.

## Architecture and tensor interfaces

`model.py`: [B,T,23] log-Mel features → two Conv1d layers (kernels3/5, strides2/5, output256) → prepend conversational summary vector (CSV) → six Conformer layers (D256, four heads, FF1024, convolution15). CSV participates in attention/FF but bypasses the convolution module. The frame branch transposed-convolves back to T. There is no positional encoding. Equal true lengths are required; padding labels are never used as silence.

TA: nine learned queries (eight speakers plus stop), conditioned on CSV with the amplitude combiner, then three Transformer decoder layers. EDA: shuffled encoder sequence, original LSTM encoder/decoder, CSV decoder input, and an existence-loss branch that detaches only encoder features. Frame embeddings U[B,T,256], attractors A[B,9,256], existence logits z[B,9]. Normalize only A, then L=U Ahat^T. First existence sigmoid<=0.5 stops counting; all positive returns9 as the literal first-stop rule. Activity threshold0.5; gating is training-only.

The detailed reconstruction uses original [EEND-TA](https://fano.ai/wp-content/uploads/2024/11/Transformer-Attractors-for-Robust-and-Efficient-End-to-End-Neural-Diarization.pdf), conversation-summary, [Conformer predecessor](https://www.isca-archive.org/interspeech_2021/leung21_interspeech.pdf), [EEND limits](https://www.isca-archive.org/interspeech_2025/broughton25_interspeech.pdf) and [chunk-shuffling system description](https://dihardchallenge.github.io/dihard3/system_descriptions/dihard3_system_description_team106.pdf), archived under `docs/papers`.

## Equation–code correspondence

| Paper component | Code | Verification / qualification |
|---|---|---|
| Eq.1 encoder and frame upsampler | `model.Encoder`, `SummaryConformerBlock` | Full dimensions; temporal-edge and CSV bypass tests |
| Conditioned TA | `model.TransformerAttractor` | Three decoder layers; amplitude1 combiner from predecessor; separate from loss alpha |
| EDA comparison | `model.EncoderDecoderAttractor` | LSTM, shuffled frames, summary input; existence encoder-detach test |
| Eq.2 normalized-attractor product | `losses.diarization_logits`, `model.EEND` | Only A normalized, checked against explicit product |
| First-stop, III-A | `losses.first_stop`, `model.decode_segments` | No sorting of nonmonotonic existence probabilities |
| Eq.3 PIT/activity and existence BCE; Eq.4 | `losses.hungarian_match`, `components`, `objective` | Per recording; explicit candidate slot domain |
| Eq.5 gated product | `losses.components` | Stable log product/complement; gradient tests |
| Eq.6 empty-attractor regularizer | `losses.components` | Unmatched softplus mean, weight0.1 |
| Eq.7 hybrid regularizer | `losses.objective(kind='hybrid')` | Ldiar+0.1 Lexist+0.5 Lgated |
| Eqs.8/9 duration/speaker reduction | `losses.components` | Speaker reduction averages positive/negative classes equally |
| Chunk shuffle and supervision | `data.chunk_shuffle`, `targets` | Same frame permutation; shuffle whole recording before crop |
| Fine-tuning / validation / average | `train.py`, `train_cached.py`, `run.py average` | Local full-size 150-epoch baseline/alpha1/alpha2 stages, top10 Dev averaging and all 183 test recordings per setting executed; original pretrained fine-tuning absent |

Eq.9 with a speaker having zero positive or zero negative frames is undefined; the implementation raises rather than inventing an epsilon denominator. Gated calculations use float64 for numerical stability. Full architecture optimizer tests use float32. The original pretraining used bfloat16.

## Explicit implementation choices, not verified author settings

`train_config.json` records detailed Kaldi fbank defaults: 16kHz,23bins,25ms/10ms,hamming,dither0,snip_edges=false,preemphasis0.97,DC removal,power/log,20Hz toNyquist,waveform scale32768. Mean downmix is limited to this mono diarizer. No implicit resampling.

Subsampling uses padding(1,2); upsampling uses padding(1,0), output-padding(1,0), then trims the tail. Dropout0.1; gradient clip norm5; PIT matches first S slots following the TA precursor. These fine details are not established as the target authors' exact choices. Batch8 uses per-recording forwards with gradient accumulation; BatchNorm statistics differ from a simultaneous padded batch. JSON/Python config representations are canonicalized for checkpoint compatibility.

## Training and inference

Original pretraining: 800,000 LibriSpeech mixtures (~80,000h),100,000 for each1–8speakers; silence beta2,2,5,9,34,54,47,50. The precursor replaces global silences>5s with uniform1–5s. Pretrain2.5Msteps,batch256(32×8),220s crops,Adam/Noam100kwarmup. Original corpus identities and the 2.5M-step training run remain outstanding. The native simulator and real three-step pretraining pilot below verify the implementation path.

Target fine-tuning:150epochs,batch8,Adam1e-5,600s crops,10s chunk shuffle probability0.5. Alpha2 must warm-start from speaker-weighted hybrid alpha1. `train.py --profile paper_finetune` requires original-pretraining provenance; `local_supplemental` is a distinct profile. Split guards reject shared groups/audio paths. UEM limits supervision. `run.py infer` strictly loads trained checkpoints, rejects smoke/untrained weights, maintains session identities and records weight/config/input provenance and measured cost. `average` selects10 distinct checkpoints using dev DER with estimated counts; floating states are averaged, integer BN counters use max (explicit convention).

## Actual validation

Full-size CUDA forward/backward/optimizer: TA13,147,905parameters, EDA11,037,953; finite logits and gradients (`results/logs/beyond_der_architecture_smoke.json`). A repeatable 30 s MCoRec training-segment check produced 3000×23 features, hybrid loss 1.301969 and 250 finite gradient tensors (`beyond_der_real_audio_smoke_v2.json`). The `run.py real-smoke` command records the exact sample range, decoded waveform hash, full configuration and measured cost. It uses the checked-in alpha=1 configuration and saves no checkpoint. The earlier ad hoc log is retained separately. These are software validation, not trained accuracy. Tests cover shape edges, first stop, CSV bypass, conditioned queries, EDA gradient routing, aligned chunk shuffle and losses.

Still unexecuted: original simulation/pretraining, original pretrained fine-tuning and complete original counting/JER/DER ablation tables. Supplementary full-size local training, validation-ranked averaging, trained session inference and failure analysis have now executed as detailed below. Source availability and unconfirmed implementation choices remain material limits. Neither a full network nor a locally trained checkpoint establishes a faithful original trained reproduction.

## Actual full-size local training follow-up

`train_cached.py` caches real full-session features in RAM, preserving the existing model/frontend/loss/shuffle code. It trains128MCoRec/NOTSOFAR train recordings and selects checkpoints only on61separate dev recordings, with one prespecified device per meeting. Baseline duration reduction and speaker-hybrid alpha1 each run150epochs with identical seed2026,Adam1e-5,batch8 accumulated per recording. Alpha2 is a distinct150-epoch continuation from the alpha1 averaged model; its greater total training compute is disclosed. No local run is called the absent80,000h original pretraining.

The checkpoint policy retains exactly the best10dev-DER models after all150epochs and an independent latest state for exact restart (optimizer and all RNGs). Dev is never replaced by Test for selection. `scripts.finish_beyond_der_local` records successful/failed stage receipts and only starts dependent stages after successful completion. The authoritative current state is `results/logs/beyond_der_local_workflow.json`, not a claim that every scheduled stage has finished.

Before any new trained Test predictions, `configs/beyond_der_local_evaluation.json` froze the full129NOTSOFAR/54LibriCSS test cohorts,0.5existence/activity thresholds,zero collar/overlap-included scoring and per-utterance criteria. No GT crop/count/ID is supplied to inference. Actual evaluation records, matched utterance activity/damage matrices, parent-cluster CIs and vector figures are written only by successful evaluation/analysis. These estimates concern local training under missing pretraining and explicit frontend/batch choices; they cannot reproduce the paper numerical tables.

The same frozen TA models were additionally run on the two original AMI microphone conditions with independent NIST verification. `experiments/voxconverse_transfer.py` and `ramc_transfer.py` process the authors' official WAV and reference partitions, and preserve per-session receipts. Corpus totals require the full archive and a successful independent scorer. EDA has its own decoupled 150-epoch run, validation-ranked averaging and deterministic per-recording frame shuffle. [Current result and protocol links](../measured_recovery_followup.md)

| Original operation | Code | Scope verified |
|---|---|---|
| Sec. IV-A and cited Alg. 1, exponential speaker-specific pauses, RIR and additive noise | `baselines/beyond_der/simulated_pretraining.py` invokes the native `eend/bin/random_mixture.py` and `make_mixture.py` | Eight actually rendered labelled mixtures, one at each roster size with 531 verified source placements, 1.292 hours. Original EEND MUSAN package and SLR26 16 kHz RIR database. The speech source pool contains 460 h. |
| Precursor's shared-silence limit | `clipped_silence` preserves activity and time-aligns all speakers before rendering | Sample-exact comparison of planned boundaries to independently emitted native segments. The local choice is uniform integer-sample duration, endpoints 1 s and 5 s. |
| Frozen first-stop counting and source-time evaluation | `experiments/beyond_der_simulation_evaluation.py` | One prespecified original-derived scene per count. No population-level slope or improved pretraining result follows from eight rendered scenes. |

| Source or operation | Code and executed evidence | Reproduction scope |
|---|---|---|
| EEND predecessor speaker intervals, RIR and additive background noise | `baselines/beyond_der/simulated_pretraining.py` calls the cited original generators, Kaldi and SoX. `results/metrics/beyond_der_simulation_audit/complete.json` contains eight native scene receipts. | 531 placements matched native samples. The clean source inventory covers 460 h. WebRTC source trimming and random choices are documented. |
| 220 s crop, BF16 model, 100k Noam warmup, 1–8 speaker pretraining | `baselines/beyond_der/pretrain_scenes.py` uses the shared EEND, PIT and optimizer with resumable state and the public checkpoint loader. `results/metrics/beyond_der_pretraining_native_pilot/completion.json` records real optimizer steps. | Three updates at batch two. The original recipe's batch 256 and 2.5M updates have not been run. Scale 1 and local batch-normalization grouping remain explicit choices. |

The EDA baseline also completed 150 local epochs and development averaging. The same frozen four profiles have 732 independent NIST scoring checks across 129 NOTSOFAR and 54 LibriCSS recordings. All three TA profiles additionally processed the full official VoxConverse, AISHELL-4 and AliMeeting test cohorts. MCoRec test permits participant-roster comparison on 67 mono sessions. Its missing activity annotations preclude test DER. [Local scorer parity](../../results/metrics/beyond_der_local/nist_all_local/summary.json) · [EDA and TA paired errors](../../results/metrics/beyond_der_local/analysis_eda/summary.json) · [Test roster](../../results/metrics/mcorec_roster/summary.json)

AMI includes a separate frozen EEND-EDA evaluation driver. It uses original AMI audio verified against the 96 earlier TA result receipts, a shared meeting-seeded frame permutation across both microphone conditions, the same training/dev checkpoint-selection protocol and an independent NIST score per recording. Each EDA turn is joined to the same TA reference turn. The development and training sources are disjoint from AMI. The artifact records any subset chosen by local microphone availability. [Full-session driver](../../experiments/beyond_der_ami_eda.py)

### MagicData-RAMC reference labels and participant counts

The complete OpenSLR distribution contains the same bytes for all 43 test WAVs and 43 transcripts used in the frozen TA evaluation. The corpus author’s converter emits RTTM rows before filtering event text. The transcripts contain two identified participants per dialogue and a third label, G00000000, used for 2,358 unattributed events across the 43 dialogues. We processed all 23,012 rows assigned to identified participants in an additional post-hoc analysis. We retained the full waveform scoring regions, zero collar and original model decisions. The independently rescored NIST durations agree with the interval scorer under both reference definitions. [Source archive identity](../../results/metrics/ramc_official_member_identity/complete.json) · [Author conversion](../sources/original_assets_20261122/ramc_author_prepare_magicdata_180h.py.txt) · [Participant records and scores](../../results/metrics/ramc_reference_counts/ta/summary.json)

For the decoupled TA, counting MAE was 1.56 against all three RTTM tracks and 2.56 against the two participants. Hybrid α=2 gave 1.60 and 1.35 respectively. Across three local models and 43 recordings, the first-stop rule never returned two. No attribution was inferred for laughter or other tagged sounds. No threshold was chosen using these recordings. [Paired sessions and counts](../../results/metrics/ramc_reference_counts/ta/scores.csv)
