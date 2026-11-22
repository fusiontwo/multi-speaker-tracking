# Baseline Git archive

The [qualification report](../../observations/six_method_reliability_rechecked.pdf), [model and checkpoint table](../../tables/method_reliability_qualification.csv), [equation-to-code table](../../tables/method_reliability_equation_code.csv), source, configs, scored predictions, logs and figures are versioned in the parent project. The [delivery receipt](../method_reliability_delivery.json) and [recheck checksums](../../metrics/qualification_recheck/SHA256SUMS) identify the measured inputs and outputs.

## Source snapshots

`source_snapshots.bundle` contains the 88 local historical Git snapshot heads and their reachable objects. Each branch has the name of its original directory. To restore the qualification snapshot, run these commands from `own/baseline` in a checkout where the destination does not yet exist.

```bash
bundle=$(realpath results/logs/git_archive/source_snapshots.bundle)
git bundle list-heads "$bundle"
git clone --single-branch --branch four_model_validation "$bundle" results/logs/source_snapshots/four_model_validation
git -C results/logs/source_snapshots/four_model_validation rev-parse HEAD
```

The expected commit for that branch is `8af20089236f712a037621fa865bbbaceb3e6c1f`. The [reproducibility log](../reproducibility.json) lists upstream repositories and source packages.

## Local artifacts

The existing repository conventions keep checkpoints, original audio, vendor checkouts and virtual environments local. The baseline-specific entries in `own/.gitignore` also identify bulk feature arrays, Kaldi binaries, local input downloads and historical snapshot worktrees. Selected acquisition manifests and scored arrays are versioned. Some historical recording paths and symbolic links refer to the original machine or its archive mounts.

`local_artifacts.jsonl.gz` inventories local data, weights and intermediate results in `checkpoints/`, `data_external/` and `results/`, as well as baseline files omitted for size. Each JSON array has five fields in order: path relative to `own/baseline`, type, byte count, SHA-256 and exclusion group. Regular files use their content digest. A symbolic link uses the bytes of its stored target path. The groups distinguish pre-existing Git exclusions from bulk files identified during publication. Python bytecode, historical Git internals, virtual environments and upstream vendor checkouts are outside this inventory. The inventory supports verifying a restored copy of local assets.
