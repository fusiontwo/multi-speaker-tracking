# Local evaluation of seven multi-speaker methods

## Evaluation population and reference coverage

| Corpus | Input | Reference and split |
| --- | --- | --- |
| LibriCSS | 7 channels, 16 kHz | 6 development and 54 test recordings. Six acoustic conditions per parent. Clean playback stems have uncertain alignment. |
| MCoRec | Central microphone, mono, 16 kHz | 56 train and 25 development labeled recordings. The 67 test recordings have participant rosters. |
| NOTSOFAR | Mono or ordered 7-channel device, 16 kHz | 72 train, 36 development and 129 test meetings. The paired challenge comparison covers 80 meetings on two devices each. |
| WOLF | 8 synchronized central channels, 48 kHz | 14 games. No verified speaker-time, ordered coordinates, split or aligned source reference. Spatial descriptors on 532 windows across all games. |

One frozen, locally trained decoupled TA model covered 90,922 reference utterances in 378 recordings with valid speech-time supervision. 208 earlier predictions were reused; the remaining 170 recordings were decoded with the same weights. 166 labeled turns fell outside the available scoring region. The scoring manifest preserves the original split and leakage group.

## Outcomes by corpus and evaluation role

| Cohort | Role | Recordings | Turns | DER | JER | Count MAE |
| --- | --- | --- | --- | --- | --- | --- |
| libricss dev | development | 6 | 544 | 88.1% | 94.2% | 3.67 |
| libricss test | heldout | 54 | 4,479 | 91.3% | 94.5% | 3.06 |
| mcorec dev | selection | 25 | 8,535 | 70.4% | 50.2% | 0.80 |
| mcorec train | fit | 56 | 18,936 | 81.9% | 47.2% | 1.09 |
| notsofar dev | selection | 36 | 10,473 | 94.0% | 95.1% | 0.69 |
| notsofar test | heldout | 129 | 29,777 | 95.3% | 96.9% | 1.52 |
| notsofar train | fit | 72 | 18,178 | 94.0% | 94.1% | 0.74 |

DER pools NIST speaker time at zero collar including overlaps. JER averages recordings. Count is the existence head’s first stop. Training and checkpoint-selection measurements are descriptive. Previously used test sets and the source-utterance reuse on LibriCSS limit independence.

## Beyond DER

| Verification dimension | Status and scope |
| --- | --- |
| Architecture and features | Complete paper reconstruction of the TA/EDA architectures and the loss variants named in the method. Unpublished frontend choices are documented. |
| Trained checkpoint | Local, validated through a held-out forward and NIST scoring. Four 150-epoch checkpoints; the authors’ pretrained weights are unavailable. |
| Real end-to-end inference | Real recordings to speaker activity, session ID mapping, speaker count and errors. The frozen TA scored 90,922 turns in 378 recordings. |
| Local performance | LibriCSS and NOTSOFAR time labels; MCoRec train/dev time labels and test rosters. WOLF lacks a validated time reference. |
| Differences from paper | Local adaptation data comprise 128 training meetings and a distinct development set. The original simulated pretraining initialization and exact feature conventions differ. |
| Training feasibility | Four runs of 2,400 optimizer updates finished. Measured epoch-loop totals ranged from 32.7 to 127.1 minutes. Original-scale initialization needs the predecessor’s approximately 80,000 simulated speech hours or its checkpoint. The local weights can be used for checkpoint-specific analysis. |

Training entry: baselines/beyond_der/train_cached.py. Inference entry: baselines/beyond_der/run.py.

| Corpus | Local status | Evidence or constraint |
| --- | --- | --- |
| LibriCSS | evaluated | All 54 test and six development recordings. Test sessions use nine parent clusters. |
| MCoRec | evaluated | All 56 training and 25 development recordings have time-based diagnostic scores. Test has only target rosters for 67 recordings. |
| NOTSOFAR | evaluated | All 129 test, 36 development and 72 training meetings, one original recording per meeting. Four trained profiles on all test meetings. |
| WOLF | no timed reference | Fourteen games lack verified speaker-time labels and a published local split. |

Implementation verification. 23 passed, 1 warning in 1.00s. Method, tensor contracts and deviations are in docs/specs/beyond_der.md.

## MCA-DCF-DS

| Verification dimension | Status and scope |
| --- | --- |
| Architecture and features | Partial full-system equivalence. NSD-MS2S, IPD, Conformer masks, MVDR, SI-SSD, guided cACGMM, synthesis and distillation have code. The independent RTM teacher is unresolved. |
| Trained checkpoint | 531 weights loaded into the SC predecessor NSD. Locally trained MC, adaptation teacher and student checkpoints exist. No verified final author MC/RTM pair. |
| Real end-to-end inference | Real 7-channel recordings through local MC masks, MVDR separation and re-ASR on selected devices. The 160-device test score covers SC and SC-initialized NSD only. |
| Local performance | LibriCSS and NOTSOFAR stage and local-checkpoint metrics. MCoRec is mono, and WOLF lacks scored speaker activity and matching deployment references. |
| Differences from paper | Full authors’ RTM/MC initialization and adaptation supervision unverified. Word attribution on a shared ASR timeline and re-recognition of separated signals are separate experiments. |
| Training feasibility | Original recipe uses roughly 1,000 + 700 h simulation, 20 training epochs and 5 adaptation epochs per session. Local near-field training ran 240 updates on 12 windows, peaking at 12.92 GiB GPU. Native teacher timing exists. A paired independent teacher and corresponding simulated supervision are still needed for equivalence. |

Training entry: baselines/mca_dcf_ds/train_adaptation.py. Inference entry: experiments/nsd_initialized_spatial.py.

| Corpus | Local status | Evidence or constraint |
| --- | --- | --- |
| LibriCSS | component measured | Spatial and initialization paths on all 60 recordings. Six development recordings and one test recording also have five-epoch adaptation. |
| MCoRec | inapplicable | The central input has one channel. |
| NOTSOFAR | component measured | SC to NSD on all 160 paired challenge devices. Spatial processing, local adaptation and separated-stream scoring on representative real devices. |
| WOLF | no timed reference | The eight-channel array has no validated identities or timed reference for scoring. |

Implementation verification. 51 passed in 2.41s. Method, tensor contracts and deviations are in docs/specs/mca_dcf_ds.md.

## SpatialNet

| Verification dimension | Status and scope |
| --- | --- |
| Architecture and features | Official Small/Large narrow-band and cross-band blocks, separation frontend and supervised pipeline. |
| Trained checkpoint | Task-specific local intermediate Small/Large weights. No validated final author checkpoint for the local LibriCSS task. |
| Real end-to-end inference | Real multichannel mixture to separated streams and original Kaldi decoding. Small at 1,000 updates covered all 4,479 test utterances. The 2,100-update Small has development metrics. |
| Local performance | Full LibriCSS test for the intermediate Small. Other local corpora lack a matched final model or aligned clean targets for original metrics. |
| Differences from paper | Validation-selected average of ten epoch states is missing. Where the stream choice sees the reference transcript, WER is explicitly conditional on that oracle. |
| Training feasibility | Original loader supplies 20,000 mixtures per epoch at batch 2. About 7.0–8.1 additional hours to the first epoch at observed speed from 2,100 updates, excluding validation. A single epoch gives no convergence guarantee. The repository contains the verified source mixer and training/resume path. |

Training entry: baselines/spatialnet/train_streaming.py. Inference entry: baselines/spatialnet/continuous.py.

| Corpus | Local status | Evidence or constraint |
| --- | --- | --- |
| LibriCSS | intermediate measured | Native Kaldi on all 4,479 test utterances. Reference-assisted choice of output stream, with the original single-channel control. |
| MCoRec | inapplicable | Native mono central recording cannot support this array separator. |
| NOTSOFAR | final weights unavailable | Real-meeting final-model performance unavailable. Separate synthetic source-image diagnostics are outside the four-corpus evaluation. |
| WOLF | unscored | No validated final local checkpoint or aligned source/lexical references for these games. |

Implementation verification. 14 passed in 1.81s. Method, tensor contracts and deviations are in docs/specs/spatialnet.md.

## PATSE

| Verification dimension | Status and scope |
| --- | --- |
| Architecture and features | Paper reconstruction of the TIGER backbone, MCFF, DOA encoder, conditioner, extraction and 4 s / 2 s target-preserving session inference. Weight parity with an author PATSE is unknown. |
| Trained checkpoint | Official TIGER precursor and locally supervised PATSE checkpoint (28 updates). Final target-trained weights unavailable. |
| Real end-to-end inference | Measured-coordinate real external recordings processed end to end. LibriReplay transfer used declared direction/geometry assumptions. These are external checks. |
| Local performance | No validated speaker-specific target DOA with synchronized reference in the four requested corpora. No local target-extraction quality score. |
| Differences from paper | Paper omits several optimization and architecture choices. Ordered four-channel geometry and target trajectories/angles are essential. No true local angles were inferred from identities. |
| Training feasibility | Trainer and source mixer exist. Published supervision requires 50 h train, 6 h validation, aligned dry targets, target activity, positions, room responses and noise. An independent room/speaker split and target-domain validation are prerequisites. 71 prepared local extension rooms are preserved; no full 50/6 h equivalence was established. |

Training entry: baselines/patse/train_dialogues.py. Inference entry: baselines/patse/supervised_inference.py.

| Corpus | Local status | Evidence or constraint |
| --- | --- | --- |
| LibriCSS | conditioning unavailable | No verified per-target DOA tied to local channel order. Clean playback stems do not specify this input. |
| MCoRec | inapplicable | One central channel and no synchronized target DOA. |
| NOTSOFAR | conditioning unavailable | Nominal array coordinates do not specify synchronized speaker directions. |
| WOLF | conditioning unavailable | No ordered geometry, target directions or speaker-time references. |

Implementation verification. 26 passed in 2.39s. Method, tensor contracts and deviations are in docs/specs/patse.md.

## PhaseCoder

| Verification dimension | Status and scope |
| --- | --- |
| Architecture and features | Official JAX spatial encoder, geometry embeddings, STFT representation and three localization heads. |
| Trained checkpoint | Official trained encoder restored with all 95 leaves. No local updates were made to the evaluated checkpoint. |
| Real end-to-end inference | Real multichannel audio and ordered geometry to azimuth/elevation/distance distributions and 256-D embeddings. NOTSOFAR dev/test uses nominal array geometry. |
| Local performance | Paired closed-set probe on NOTSOFAR test. No physically calibrated local azimuth/elevation/distance error without source positions. |
| Differences from paper | Supervised encoder training is a paper reconstruction. Simulated corpus, original bin encoding and optimizer details are unavailable. Gemma multimodal tuning is outside this encoder evaluation. |
| Training feasibility | The implemented trainer uses two stages, weighted head cross entropy, 2,000 warm-up steps, cosine decay and AdamW. Full paper training used 4 million labelled snippets, batch 512 and eight TPU v5p. The published weights suffice for inference. A disposable small-batch gradient, resume and stage transition test carries no model-performance claim. |

Training entry: baselines/phasecoder/train.py. Inference entry: baselines/phasecoder/run.py.

| Corpus | Local status | Evidence or constraint |
| --- | --- | --- |
| LibriCSS | geometry unavailable | An ordered coordinate map to this seven-channel recording and target localization references are unverified. |
| MCoRec | inapplicable | Genuinely mono input. |
| NOTSOFAR | embedding measured | All 36 development and 129 test meetings in the registered identity probe, nominal geometry and first-half solo enrollment. Physical DOA error unavailable. |
| WOLF | geometry unavailable | The synchronized eight-channel signal lacks verified channel coordinates and target locations. |

Implementation verification. 7 passed in 0.57s. Method, tensor contracts and deviations are in docs/specs/phasecoder.md.

## ArrayDPS

| Verification dimension | Status and scope |
| --- | --- |
| Architecture and features | Official learned prior, blind room-filter estimation, posterior sampler and reference-channel reconstruction. The released effective and paper parameter profiles are tracked independently. |
| Trained checkpoint | Official anechoic EMA weights. All 434 tensors are restored by name/shape/order checks. |
| Real end-to-end inference | Real LibriCSS speech through 400-step sampling, waveform reconstruction and re-ASR. One registered NOTSOFAR two-speaker crop also completed. |
| Local performance | LibriCSS development overlap components and one NOTSOFAR test crop, conditional on oracle source count and segment. No aligned local clean images for target SI-SDR. |
| Differences from paper | Fixed trial counts remove the released ground-truth SDR-dependent retry. Paper and released parameter settings differ; reconstruction SNR measures mixture consistency. |
| Training feasibility | Official trainer and LibriTTS loader are present. Explicit 8 kHz Hydra config selects the attention waveform U-Net. The default loader requests train-clean-100. Clean prior training from scratch is unnecessary for use of the released EMA. Full retraining and its optimization trajectory have not been verified here. |

Training entry: vendor/arraydps/train.py. Inference entry: baselines/arraydps/run.py.

| Corpus | Local status | Evidence or constraint |
| --- | --- | --- |
| LibriCSS | representative measured | Ten oracle-segmented, overlapping development mixtures from one parent. Same ASR for raw and separated speech. |
| MCoRec | inapplicable | Single central microphone. |
| NOTSOFAR | representative measured | Local real meeting, four-second two-speaker crop. Raw and separated cpWER on identical bandwidth with oracle source count. |
| WOLF | unscored | No validated active source count, aligned clean source images or lexical references for scoring. |

Implementation verification. 8 passed in 1.12s. Method, tensor contracts and deviations are in docs/specs/arraydps.md.

## RAISE

| Verification dimension | Status and scope |
| --- | --- |
| Architecture and features | Paper reconstruction of the semantic router interface, DIRECT, IMAGINE, EXTRACT and verification. Exact prompts/policies are unpublished. |
| Trained checkpoint | Original component model revisions have been exercised. The required GPT-4o-mini routing service is separate. RAISE has no jointly trained task checkpoint. |
| Real end-to-end inference | Real audio through individual branches including external DIRECT QA and registered extraction/imagination paths. Full autonomous original-router E2E is unverified. |
| Local performance | The four local corpora lack the QA prompts, choices and answer keys for original reasoning accuracy. |
| Differences from paper | Designated routes or reconstructed candidate prompts do not establish the original router decisions. Availability of individual component weights does not establish routing accuracy. |
| Training feasibility | RAISE is training-free. A faithful full run requires authorized GPT-4o-mini access, the published component versions, verified routing prompts and a QA evaluation with reference answers. Local speech labels cannot supply these QA answers. |

Training entry: training-free. Inference entry: baselines/raise/pipeline.py.

| Corpus | Local status | Evidence or constraint |
| --- | --- | --- |
| LibriCSS | no task labels | No labeled audio-reasoning questions. |
| MCoRec | no task labels | Speaker rosters and VTTs do not define reasoning QA. |
| NOTSOFAR | no task labels | Meeting transcripts do not define reasoning QA. |
| WOLF | no task labels | No verified reasoning question or answer annotation. |

Implementation verification. 21 passed in 0.28s. Method, tensor contracts and deviations are in docs/specs/raise.md.

## Local word error and inference cost

On 4,479 LibriCSS test utterances, raw WER was 26.45% and the intermediate SpatialNet Small WER was 27.44%. Total measured stage time was 5,099.2 s over 33,749.7 s, RTF 0.151. Output selection used the reference transcript. No final trained-model WER follows from this comparison.

NOTSOFAR native Large-v3 scoring covers 80 meetings on 160 devices. The two recordings of a meeting share the reference. All conditions attribute the same decoded word timeline. Reference-activity attribution uses ground truth.

| Word assignment | Errors | Reference words | Organizer tcpWER |
| --- | --- | --- | --- |
| baseline | 259,172 | 235,740 | 109.94% |
| eda_baseline | 255,042 | 235,740 | 108.19% |
| hybrid_alpha1 | 263,782 | 235,740 | 111.90% |
| hybrid_alpha2 | 259,411 | 235,740 | 110.04% |
| reference_activity | 117,728 | 235,740 | 49.94% |
| single_stream | 274,989 | 235,740 | 116.65% |
| SC_initialized_NSD | see device CSV | 235,740 | 58.94% |
| spectral_clustering | see device CSV | 235,740 | 59.61% |

### ArrayDPS on a real NOTSOFAR overlap

Source count and four-second boundaries were supplied. Same-bandwidth raw speech and both separated outputs were decoded with the same frozen recognizer. Lexical results apply to this crop.

| Signal | Reference words | Word edits | cpWER |
| --- | --- | --- | --- |
| raw | 20 | 10 | 50.00% |
| arraydps | 20 | 19 | 95.00% |

The complete local metric table gives each metric’s unit, cohort size, scope and result path in results/tables/local_baseline_metrics.csv. The operator-level measurements and uncounted operations are itemized in results/tables/native_model_operation_counts.csv. Complete action FLOPs and acoustic hallucination labels are unavailable.
