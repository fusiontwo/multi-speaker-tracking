# Fixed-4 CUDA resume evidence

The official fixed-4 trainer **does use CUDA AMP**. Its source constructs a CUDA GradScaler and passes it to the accumulated training loop. Under the released config, FP16 autocast is enabled and the scale starts at 1024. The reduced production training log records an enabled scaler and scale restoration at an epoch boundary. The existing eight-step GPU check compares the official and checkpointed computation paths. The previous mid-epoch process-death verification ran on CPU with the scaler disabled. These receipts leave a specific gap for a live CUDA SIGKILL and mid-epoch restore. [Upstream config](../../../.artifacts/src/spatex/configs/spatex_fixed4.json) · [Trainer](../../../.artifacts/src/spatex/src/training/train.py) · [Production training log](../../../.artifacts/outputs/spatex-fixed4-retrain-20261202/run/train.log) · [CUDA path equivalence](../../../evidence/inputs/spatex-fixed4-8step-gpu.json) · [CPU recovery](../README.md)

The new experiment reuses the stored nine-training/three-validation-scene fixture configuration and checks every input digest against the prior delivered-batch trace. It executes two short epochs through the actual trainer, one prefetch worker and activation-checkpoint overlay. The local full recipe and this experiment both use the official FP16 autocast and scaler parameters. The fixture sets the upstream deterministic flag true for exact comparisons, shortens audio and enrollment, reduces worker count and batch size, and exercises the scheduler over two epochs. The model, float32 parameter storage, Adam implementation and losses come from the pinned trainer. [Preregistration](PREREG.md) · [Execution and comparisons](check.py)

The uninterrupted arm and both recovery arms use the same boundary writer. Each interruption is a real SIGKILL, once immediately after an atomic optimizer-boundary commit and once after a subsequent scaled backward with live, nonzero gradients. A new trainer process reloads the committed sidecar and finishes. The trace compares inputs, pre-forward Python/NumPy/Torch RNG states, the loader generator, outputs, losses and autocast. CUDA adds the actual device RNG. All numbered checkpoint fields are recursively compared with raw tensor bytes. Per-boundary state fingerprints include sampler, cursor and generator. Each numbered checkpoint retains model, Adam, scheduler, scaler and metric histories. Final RNG is observed separately because the upstream numbered file omits RNG. The GPU pass condition includes an enabled instance of torch.amp.GradScaler via the trainer's installed torch.cuda.amp subclass, actual scale/unscale/step/update calls and the expected nonempty growth tracker at every commit. [Installed scaler implementation](../../../.artifacts/env/spatex-train-gpu/lib/python3.12/site-packages/torch/cuda/amp/grad_scaler.py)

The user-manager service outlives the chat and publishes its terminal verdict locally. Its state file distinguishes queued, running, passed and failed. GPU work begins after both shared locks and a clean compute-process check. While running, it samples occupancy and stops its own group if an unexpected compute client appears. The 705-second execution timer starts after admission. The queue is independent of this timer. Systemd also runs a terminal publisher if the main process exits unexpectedly. [Service](service.py) · [Live state](status.json) · [Terminal report on completion](RESULT.md)

From the baseline workspace, inspect status or read the terminal result with these commands.

```bash
d=audit/spatex-resume-followup/cuda
cat "$d/status.json"
systemctl --user status spatex-fixed4-cuda-resume-audit.service --no-pager
journalctl --user -u spatex-fixed4-cuda-resume-audit.service -n 15 --no-pager
cat "$d/RESULT.md"
```

The local preflight uses hidden CUDA and a disabled scaler. Its trainer inputs, kills and recovery comparisons exercise the same harness. The queue test uses mocked GPU occupancy and real file-lock contention. To reproduce in a fresh directory, run the following from the baseline workspace. The existing queue launcher checks the frozen code and successful preflight before GPU admission.

```bash
d=$(realpath audit/spatex-resume-followup/cuda)
trial=$(mktemp -d "$d/cpu-replay-XXXXXXXX")
env CUDA_VISIBLE_DEVICES='' MPLCONFIGDIR="$trial/mpl" XDG_CACHE_HOME="$trial/cache" \
  taskset -c 8,9 .artifacts/env/spatex-train-gpu/bin/python -IB "$d/check.py" cpu "$trial"
taskset -c 8,9 python3 -B "$d/test_queue.py"
(cd "$d" && sha256sum -c frozen.sha256)
# Explicitly enqueue a fresh run only when one is wanted.
"$d/enqueue.sh"
```

## Preflight and submission receipt

The CPU preflight passed in 348.79 seconds. The two real SIGKILLs exited with signal 9. The boundary restart replayed zero committed microbatches. The mid-accumulation kill observed 737 tensors with nonzero gradients after microbatch 3, and its restart replayed exactly that microbatch. Both restored trajectories matched all six boundary states, the 749 model and 2,211 Adam tensors in each of two numbered checkpoints, scheduler state, CPU RNG, data order, validation outputs and CSV. The reference and boundary arms delivered 14 forward calls each and the mid-accumulation arm delivered 15. The CPU scaler was disabled. [Preflight comparison](cpu-001/result.json) · [Mid-accumulation kill receipt](cpu-001/mid/kill.json) · [Admission test](queue-preflight.log)

The independent user service was submitted as `spatex-fixed4-cuda-resume-audit.service`, invocation `c7cbe7d1b14b4c7b8e562f83679aed21`. At 02:41:39 KST it was queued on `large-gpu.lock`. The RTX 5080 had an existing 12,866 MiB compute client. The service waits for that lock, then `dicow-second-gpu.lock`, and rechecks GPU occupancy before starting the trainer. [Attempt events](gpu-k2cYDc6U/events.jsonl) · [Current state](status.json)
