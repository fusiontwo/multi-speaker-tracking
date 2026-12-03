# §4.3 queued exposure diagnostic

The original nested rotation experiment recorded 12,000 total updates per arm. Historical K8 achieved 14/256 within 10° on known geometries and 34/512 on arbitrary arrays. K16 achieved 15/256 and 42/512 respectively. The saved K8/K16 records contain aggregate histories. Only K2 and K4 had longer exposure-matched endpoints. Each successor therefore replays its own 12k prefix and compares it to its original history before continuing. [Preregistered protocol and budget](PROTOCOL.md)

The queue uses the real DiCoW batch producer unit and the latest batch ledger at or after batch-nsh5zmsc. All 12 Libri3-both/NSF stages must have completed or reused validated output and the unit must be inactive. The waiting loop imports only the Python standard library. After admission it acquires both shared leases, rechecks the dependency, validates disk/host/device resources and launches one 12k chunk. It releases both leases and yields for 30 seconds between chunks. Each hold has a 20-minute wall ceiling. The combined ceiling is 150 lease-minutes. Changes to registered inputs, a replay mismatch, a partial execution failure or an exhausted budget stop the run with local evidence. A temporary resource shortfall before training releases the locks. [Supervisor](queue_job.py) · [Registration hashes](registration.json)

The CPU check sampled four full-size training batches for each K, matched the archived source and label hashes, and verified the nested bank. A separate batch-size-four test ran actual SMALL optimizer steps and recovered identical parameters, AdamW state, RNG streams, next loss and realized per-yaw counts after saving and restoring. It evaluated the full held-out fixture through the native model, independently rescored denominators and exercised the queue and futility rules with simulated receipts. This checks the implementation; the historical 12k GPU prefix comparison happens under the real lease. [CPU receipt](cpu-check.json)

Use the user unit to inspect progress.

```sh
systemctl --user status phasecoder-rotation-exposure-successor.service
journalctl --user -u phasecoder-rotation-exposure-successor.service
```

The registration command is idempotent, with a fixed unit name and an additional job-level mutex.

```sh
bash audit/phasecoder-geometry-followup/exposure/enqueue.sh
```

[Live status](run/status.json) records admission, execution or terminal state. Each lease writes a preflight, training log, sampled device/worker telemetry and charged duration under `run/leases/`. Successful chunks publish an immutable `run/K{8,16}/step-NNNNNN/` directory containing predictions, labels and geometry, azimuth metrics and paired hit changes, actual orientation counts, source/sampler RNG states and the full AdamW checkpoint. At a completed endpoint that directory also contains `final-params.npz`. The terminal `run/outcome.json` records the completed doses, known-bank comparison to K1, held-out scores and any registered K16 futility stop.

As a historical replay control, the previous K2 and K4 extensions matched all five shared trajectory statistics at all 13 archived milestones through 12k. Regenerating the first four arrays of the new nested bank reproduced every archived K4 tensor hash across the first four 128-example batches, including microphone distances and geometry embeddings. [Lineage receipt](prefix-lineage.json)
