# Continuous rotation dispatch

The original one-hour waiter started at 01:29:33 KST on December 3. A detached user systemd service, `phasecoder-continuous-rotation-followup.service`, watches its atomically published status. On a queue-only timeout, it archives the timeout record and waits indefinitely for the primary kernel file lock. If the secondary lock is busy it releases the primary lock before waiting again. The existing producer processes run to completion on their own schedules.

The successor requires the explicit original `queue_expired` status and absence of lease, preflight, launch and output evidence. It holds a singleton lock. Both paths invoke a fresh hold process which creates `attempt-claim.json` exclusively before preflight. A preflight failure, training failure or timed-out execution consumes the sole attempt. The hard execution timeout is 1,196 s with 2 s for termination inside the 1,200 s lease envelope. [One-shot dispatcher](one_shot.py) · [Current status](status.json)

From the baseline directory, this command ensures that the idempotent watcher is active. A scratch-file CPU test covers two competing successors, an occupied lease, the one-attempt claim and terminal failures.

```sh
bash audit/phasecoder-continuous-rotation/ensure_followup.sh
python3 -IB audit/phasecoder-continuous-rotation/test_successor.py
```

The independent CPU collector `phasecoder-continuous-rotation-collect.service` publishes `FIRST_RESULTS.md` at the first 1,000-step evaluation and `RESULTS.md` after successful process exit and CPU verification. It reads the recorded predictions and telemetry. Neither watcher needs a GPU while waiting. [Collector](collect.py) · [CPU input evidence](cpu-equivalence.json)
