# Replayable corrected Gate 3 training

The private dataset shortens a wall-intersecting ray without changing its bearing. On the four training mixtures all native source tensors, geometry, masks, cues and enrollment are byte-identical to the original pairing run. Its activity target extension supplies the enrolled source image separately from the requested extraction target. This permits exactly one training change relative to the archived paired arm. [Dataset preflight](preflight.json) · [Registration](PREREG.md)

The normal entry regenerates training and evaluation scenes through the private dataset and imports the private model under the canonical release module names before importing the official accumulated trainer. Every staged render is checked against the registered tensor hashes. Workers require the shared GPU leases. The corrected model starts from the verified hold3 weights, Adam and scaler. The comparator loads the completed parent paired endpoint. The queue waits for the DiCoW P0 batch and original paired experiment before acquiring a lock, then rechecks under both locks. A failed original paired experiment terminates this dependent comparison. The terminal publisher writes `RESULT.md`, per-stage resources and full control scores. [Worker](worker.py) · [Dependency checks](queue_job.py)

From the repository root, these CPU commands reconstruct the private patched modules and verify a disposable native trainer step. The queued job compares the two-second diagnostic endpoints. The CPU trainer check uses a 1,024-sample crop. The launcher is idempotent.

```sh
d=audit/spatex-full-pair-training/direction/corrected
for part in prepare test_entry; do
    systemd-run --user --scope --quiet -p MemoryMax=5G -p MemorySwapMax=0 -p CPUQuota=200% \
        timeout 180 nice -n 12 taskset -c 0,1 env CUDA_VISIBLE_DEVICES= PRA_NUM_THREADS=2 \
        OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TORIO_USE_FFMPEG_VERSION=5 \
        MPLCONFIGDIR="$PWD/$d/../../cache/mpl" .artifacts/env/spatex-train-gpu/bin/python -B "$d/$part.py"
done
(cd "$d" && sha256sum --quiet -c SHA256SUMS)
"$d/enqueue.sh"
cat "$d/status.json"
```

The readback reports the resolved private dataset and model module paths. The original release source, fixed gate states and previously registered training attempts are read-only inputs. [Geometry regression](../geometry-regression.json) · [Activity regression](../activity-regression.json)
