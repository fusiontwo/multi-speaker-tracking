# ArrayDPS

Official anechoic EMA prior and single-trial sampler. Supply the number of sources and identify its provenance. [Paper](https://proceedings.mlr.press/v267/xu25f.html)

[arraydps at 750ac2b7c](https://github.com/ArrayDPS/ArrayDPS/tree/750ac2b7c75458f4ca5bad203dafda528f575e55)

Registered checkpoint `checkpoints/arraydps/model_ckpt.pt`, SHA-256 `34e10fb3f9e3ac08a15e996a260c8def03063f9f822b8536fe3eebee5af54d24`. PhaseCoder uses a deterministic tree hash. The audit records source, dependencies, training status and observed scores. [Checkpoint provenance](../../results/metrics/final_implementation_audit/checkpoints.json) · [Measured results and limitations](../../docs/final_audit/report.md)

Run `bash baselines/arraydps/test.sh` from the baseline root.

## Executed entry point

```bash
.venv/bin/python -m experiments.arraydps_batch
```

The batch resumes completed corrected cases in `arraydps_overlap_v2`. ASR: `.venv/bin/python -m experiments.arraydps_asr --wait-for-batch`. Superseded mixed-setting results remain archived. Recovery pilot with cACGMM is separate from ArrayDPS reproduction.

## Evidence and environment

- `results/metrics/arraydps_pilot_summary.json`

- `results/metrics/arraydps_recipe_comparison/summary.json`

- `results/metrics/arraydps_guidance_comparison/summary.json`


CPU analysis: `.venv`; PyTorch/CuPy CUDA: `.venv-gpu`; JAX: `.venv-phasecoder`; native Kaldi: `.kaldi`. Dependency snapshots and source/checkpoint hashes are in `results/logs`; the Kaldi Conda environment also has an explicit platform lock. Python inventories are not clean-machine installation locks. Original full training and original-task held-out benchmarks remain incomplete; the PhaseCoder cross-task diagnostic separately covers all eligible dev/test meetings.

Latest complete component evidence: `results/metrics/arraydps_five_trials/summary.json`. See [commands](../../docs/commands.md).

Use `--deterministic-backend` on the regular inference command to request deterministic PyTorch/cuDNN execution and a deterministic cuBLAS workspace. The default preserves the upstream numerical backend settings. Two complete 400-step same-seed deterministic runs on the same LOCATA development input produced bitwise-identical float32 samples for both reference-image and both virtual-source streams. Their RIFF metadata can differ. The same-seed default-backend repeat pair had permutation-matched reference-image correlations of 0.819 and 0.765. This checks one input on this CUDA stack. [Output waveforms and receipts](../../results/metrics/native_compute/deterministic_backend/summary.json) · [Default-backend comparison](../../results/metrics/native_compute/arraydps_repeatability.json)

## Released prior training entry

The 8 kHz attention waveform prior has a native Hydra training entry and an explicit config name in the author's start script. We verified that this config composes on the current Python 3.11 host with Hydra 1.3.2. The release pins Hydra 1.1.1. The dataset loader enables LibriTTS train-clean-100 by default, with automatic downloading disabled. The full prior already exists as a trained EMA. No new prior optimization or online tracking was run.

```sh
(cd vendor/arraydps && PYTHONPATH=../../.runtime/arraydps_training ../../.venv-gpu/bin/python train.py --config-name=conf_libritts_unet1d_attention_8k --cfg job)
```

[Training configuration audit](../../results/metrics/final_implementation_audit/array_train.json) · [Author training entry](../../vendor/arraydps/train.py) · [Data loader](../../vendor/arraydps/src/dataset_libritts.py)

## Release CLI parity and archived runs

The default `official_code` prior now keeps the parameter graph used by the author's EMA loader. DPS differentiates the guidance with respect to the input. An optimizer does not update these weights. On the audited CUDA system, disabling parameter gradients changed the first guidance tensor and the final reference images for an identical random seed. Use `--legacy-frozen-prior` to replay the numerical graph used by version 2. Named paper-hyperparameter ablations retain their archived graph. Each new receipt records the graph and the adapter version. The archived meeting scores belong to the version that emitted their waveforms.

The full release comparison and fixed-roster meeting replay run with `bash scripts/independent_audit.sh array` and `bash scripts/independent_audit.sh array-meetings`. [Audit and exact inputs](../../docs/independent_reproducibility_audit.md)

## Current PyTorch training entry

The registered launcher runs the release UNet and EDM learner on both LibriTTS clean training subsets from Appendix D. The native loader defaults to the 100-hour subset. The launcher uses the standard Python iterator, saves Adam and the scheduler with the EMA, and stops after 840,000 completed updates. A legacy checkpoint can restore its raw and EMA weights with a fresh optimizer. The normal training command below expects the two original subsets under the specified root.

```sh
PYTHONPATH=.runtime/arraydps_training .venv-gpu/bin/python -m baselines.arraydps.train_prior dataset.root=/path/to/parent/of/LibriTTS model_dir=/path/to/new/run log=false
```

The independent restart and EDM checks also run one optimizer step through the registered launcher with two short synthetic WAVs and a fresh release U-Net. The published EMA supplies the audited separation results. [Measured training and restart](../../results/metrics/final_implementation_audit/array_train.json)

## Rebuild verification

**Partially Reproduced.** Fixed 400-step inference with the published EMA and two specified sources. The complete SMS-WSJ benchmark and source separation with unknown count remain open. The verified checkpoint digest is SHA-256 `34e10fb3f9e3ac08a15e996a260c8def03063f9f822b8536fe3eebee5af54d24`. [Measured runs and weight verification](../../docs/rebuild/preserved_models.json) · [Scope and cost](../../docs/rebuild/report.md)
