# Nemotron native-card recovery on one GPU

The fixed matrix contains **24 conditions per installation and 48 fresh inference runs**. Each run invokes the release's unmodified `e2e_diarize_speech.py` and then the repository's official RTTM scorer. The prior ≥24 GB script covered AMI SDM and AliMeeting Far at four latencies and included 3,000-second controls. The existing six-channel queue explicitly supplies that reduced feature budget. [Prior hardware launcher](../../../recipes/nemotron_card_e2_24gb.sh) · [Six-channel queue](../../../tools/run_nemo_latencies.py)

| Registered channel | Recording rows | Latencies in seconds |
|---|---:|---|
| AMI Test SDM | 16 | 30.4, 1.04, 0.64, 0.32 |
| AMI Test MHM (IHM mix) | 16 | same four |
| AliMeeting Test Far | 20 | same four |
| AliMeeting Test Near | 20 | same four |
| NOTSOFAR-1 SC | 160 | same four |
| NOTSOFAR-1 MHM | 160 | same four |

The batch is 32 and the native feature-extraction budget defaults to 36,000 seconds. All runs use BF16, synchronous streaming, speaker cache 264, left context zero, and the registered FIFO, chunk, right context and update period for the chosen latency. The official script seeds itself with 42. Scoring includes overlap at zero collar. The archive supplies the prepared waveforms and references used by the historical runs, including the headset mixes. The registration pins each row's original ID, audio and RTTM hashes, duration and order, all 48 source manifests and command hashes, the checkpoint, source revision, scorer and environment locks. [Registration](registration.json)

## Dry verification

Each locked interpreter composed all 24 of its commands through the official Hydra entry point with `--cfg job` and CUDA hidden. The verifier checked the effective values and exercised the existing scorer's argument parser for all 48 destinations. It matched all 158 installed package versions per environment and checked all 787 distributed NeMo files in each installation against commit `9b3fd8024303b2605990f4d07b86a43c204e32bb`. The model SHA-256 is `867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d`. [Resolved commands, version hashes and config digests](dry.json)

The launcher preserved 392 channel-specific recording rows and verified 508 distinct audio/reference paths. A relocation check used a different archive root containing spaces, exposing only `data`, `env`, `models` and `src`. The dry receipt was identical. On another machine, materialize or relink any archive symlinks that point to external audio volumes. The two local Python environments must remain executable at their new paths. [Relocation check](relocation.json)

## Admission on the recovery machine

| Resource | Condition for a GPU job |
|---|---|
| Device capacity | At least **24,000,000,000 bytes**. NVML reads the byte counter directly. The locked PyTorch interpreter checks its device properties in bytes. |
| Currently free VRAM | At least **22,528 MiB (22 GiB)** in both NVML and PyTorch's `cuda.mem_get_info(0)`. The selected UUID must have zero compute clients. |
| CPU and host RAM | At least two idle logical-CPU equivalents summed over a half-second host sample, some idle capacity within the launcher's affinity, and at least 22 GiB `MemAvailable`. The CPU allowance provides one equivalent each for work and capture. Scoring uses the same host check. |
| Disk | Budget 1 GB each on the output and scratch filesystems. On the capture filesystem, reserve 31 GB plus 1,024,000 bytes/s for the stage duration. Combine allowances on shared filesystems and check each distinct filesystem independently. |

The 22 GiB free floor leaves 0.556 GiB above the measured AMI feature peak of 21.444 GiB and 0.494 GiB above the 21.506 GiB native estimate including targets. It lies within the documented practical range of 21.9–22.5 GiB. This is admission headroom for the measured workload. GPU execution and actual scores remain pending on qualifying hardware. [Peak measurements](../README.md) · [Practical range](../../../research_baseline/deep-search-20261201/nemotron.json)

The initial check precedes archive lookup, lease acquisition and output creation. Under both leases the launcher checks both locked runtimes, then measures again for each of the 48 GPU jobs. It samples NVML and process occupancy before opening a CUDA probe and again after the probe exits. Each inference gets a stage receipt, including a refusal if resources have changed. Each CPU score gets a separate host and disk receipt. The default limits of 3,600 seconds per inference and 300 seconds per score require 36.6864 GB and 33.3072 GB respectively when output, scratch and capture share a volume. Use `--infer-seconds` or `--score-seconds` to adjust the timeouts and corresponding capture budgets. Use `--capture-volume` for a separate capture filesystem. [Admission implementation](admission.py) · [Prior capture and RAM budget](../clean-repeat/preregister.md)

The current RTX 5080 reported 16,303 MiB total, 2,902 MiB free and an active compute client. The execution gate returned exit 2 before looking up the archive or taking GPU leases. Nine mock tests cover decimal-capacity acceptance (including exactly 24 GB), one-byte shortfalls, busy devices, resource loss between jobs, and shared/separate capture volumes. The dry run exercised all 48 inference configurations and scoring argument lists with zero CUDA inference launches. [Current refusal](gpu-refusal.json) · [Mock results](mock-tests.txt) · [Test source](test_admission.py)

## Commands

Run from the baseline root. The first command verifies the full matrix with CUDA hidden. The second reports current admission on the selected GPU and host using read-only measurements. Supply the intended results path with `--output` to check its filesystem.

```sh
python3 -IB audit/nemo-phase-followup/card-gpu/launch.py dry
python3 -IB audit/nemo-phase-followup/card-gpu/launch.py gate --gpu 0
```

For a future local run on a qualifying GPU, provide a new result directory. Supply `--archive /path/to/archive` if the archive is elsewhere. The launcher verifies inputs and locked installations, holds both shared GPU leases exclusively, requires the selected device to be free of compute clients, and exposes that single device by UUID. It runs one inference process at a time. A failed cell stops the queue and preserves its log and earlier outputs. Every cell has separate predictions, RTTMs, score, manifest and command receipts.

```sh
python3 -IB audit/nemo-phase-followup/card-gpu/launch.py run --gpu 0 --output /path/to/new-results
```
