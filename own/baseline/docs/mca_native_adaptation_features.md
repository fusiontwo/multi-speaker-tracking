# Complete native adaptation frontend, explicitly qualified

All60 LibriCSS source recordings now have native features for every previously rendered Eq14 mixture: **25,026 mixtures,86,455,081 actual FBANK frames and203,704 full800-frame/400-hop training windows**. The audio is reconstructed from the seven original synchronized channels and checked against the saved waveform hash before feature extraction. Reference-channel PCM16 conversion is exact for these source sums; clipping or noninteger conversion raises an error. Original data remain unchanged.

Two enrollment policies are kept separate. The initial per-mixture author frontend was attempted on all2,500development mixtures. It succeeded on2,100; every one of the400mixtures in development recording003 failed because at least one pseudo-speaker had no usable nonoverlap enrollment after the original frontend selection. No zero or fake embedding replaced these missing enrollments. Native failure logs are retained. This is a failure of this particular reconstructed data/frontend interface, not a measured failure of the fully trained MCA model.

The separately named **source-session enrollment** profile uses real original-session iVectors, produced earlier from estimated SC activities. It does not use GT activities, speaker IDs or new simulated embeddings. Each mixture's speaker order is explicitly matched to those measured session embeddings. This enrollment choice is unverified in the MCA text and is not presented as original author training. Every mixture's new waveform still independently passes original `compute-fbank-feats`, `copy-feats` and `apply-cmvn-sliding`; FBANK is not assembled by splicing old features.

`scripts.validate_adaptation_features` checks every data/metadata hash, channel-derived waveform receipt, frame count, binary label, speaker order, three native command results and compressed command logs. All2,100successful independent per-mixture development extractions have **bitwise identical FBANK and activity labels** to the separate session-enrollment profile. The iVectors intentionally differ between policies and are not claimed equal. The complete verification takes130.623s on this machine; timing is not a model performance metric.

The native training window enumeration is independently tested against the original standalone NSD reader. It uses800frames with400-frame hop and a final aligned window, without the inference reader's duplicate-tail convention. Each example has a stable mixture/start ID. Top-four pseudo-active speaker selection and real CHiME training-bank padding are inherited, explicitly qualified local adapter choices. Overlap is removed only from the initialization input; pseudo-label supervision preserves overlap. No unlabeled test reference is synthesized.

`baselines/mca_dcf_ds/train_adaptation.py` now accepts a complete per-recording feature corpus and executes five complete KD epochs, Adam1e-5 and alpha0.005, with no duplicate or missing window allowed. Resume preserves model, optimizer and RNG states. It requires a separately trained teacher checkpoint and a hashed teacher training manifest. Identical checkpoint bytes or identical neural states are rejected. A self-declared manifest is not independent certification of training history. There is no verified original teacher in the environment, so this five-epoch run **has not been executed**, and no adapted-model accuracy is reported.

## Commands and evidence

```bash
.venv/bin/python -m baselines.mca_dcf_ds.adaptation_corpus --split dev --workers 4
.venv/bin/python -m baselines.mca_dcf_ds.adaptation_session_features --split dev --workers 4
.venv/bin/python -m baselines.mca_dcf_ds.adaptation_session_features --split test --workers 6
.venv/bin/python -m scripts.validate_adaptation_features
```

The prepared corpora are under `results/metrics/mca_session_enrolled_features/{dev,test}`; per-mixture attempts and failures under `results/metrics/mca_adaptation_features/dev`. Immutable command/exit receipts, source fingerprints, individual feature NPZ files, JSON metadata, three-command receipts and gzipped native logs are retained. `results/logs/adaptation_features_validation.json` is the complete integrity result. These are240h-scale repeated pseudo-data assets, not independent clean speech or proof of successful original MCA adaptation. The exact generated duration remains240.292h as in the synthesis report; FBANK/window overlap does not increase it.

## Independent training-set simulation teacher reconstruction

The paper describes a teacher trained on simulations formed from single-speaker regions of training recordings. Its learned parameters, exact mix inventory, initialization, training budget and enrollment rules have not been identified. The local teacher uses the original NSD implementation and projected 100-dimensional Kaldi i-vectors. The plan includes every published NOTSOFAR train meeting (72) and a separate development split (36). A seeded Eq. 14 mixture uses actual, annotated exclusive speech from one original 7-channel device per meeting and common offsets on every channel. The original unscaled seven-channel float32 mix is hashed. One common gain is applied only when needed for the 16-bit Kaldi input. Speakers with unavailable exclusive speech or fewer than ten eligible segments are recorded. The local teacher shares the frozen SC initialization with the prospective student and updates its own parameters. Development BCE selects its epoch. The recipe supplies no original RTM or MC weights. [Training configuration](../configs/mca_reconstructed_teacher.json) · [Actual first scene](../results/metrics/mca_reconstructed_teacher_corpus/first_scene.json)

The separate adaptation experiment applies the resulting teacher to the previously prepared LibriCSS pseudo-labels. Each session receives its own five epochs at learning rate 1e-5 and alpha 0.005. Inference reuses the same hashed NSD windows, global IDs, 0.5 activity threshold, 10 ms clock and baseline input. Evaluation retains before/after continuous-time and independent NIST error and every reference turn. The first session optimizer in each split is retained. Other per-session optimizer states are temporary after their SHA256, posteriors, probabilities, commands, epoch losses and evaluation outputs are persisted. The rolling workspace limits storage use. A completion JSON is required before any corresponding scores appear in the reports.

```bash
.venv/bin/python -m experiments.mca_teacher_corpus
.venv-gpu/bin/python -m experiments.mca_reconstructed_teacher
.venv-gpu/bin/python -m experiments.mca_local_kd_workflow --split dev --first
.venv-gpu/bin/python -m experiments.mca_local_kd_workflow --split dev
.venv-gpu/bin/python -m experiments.mca_local_kd_workflow --split test
```
