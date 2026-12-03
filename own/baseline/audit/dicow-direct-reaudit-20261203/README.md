# Independent DiCoW direct run audit

## Socket-path retry, 3 December

The active CPU audit unit is `dicow-direct-reaudit-20261203-retry.service`. It follows producer invocation `651c6876a2f045e99dd02c224ff6dbbd` in ledger `batch-nsh5zmsc`. Its binding records the producer PID, boot identity, kernel start time, command, and two ledger events matched byte-for-byte to the invocation’s systemd journal. [Retry reports](runs/651c6876a2f045e99dd02c224ff6dbbd/) · [Binding](runs/651c6876a2f045e99dd02c224ff6dbbd/binding.json)

The first oracle A attempt ended after a multiprocessing socket path error. The incident supplement preserves the old ledger, final-report digest, log hash, error line numbers and IPC control. The producer reported a start and never published a result receipt or a complete score table. [Original incident](runs/c76c917f02c94129bee886b4e68bac43/oracle-a-ipc-failure.json)

The retry imported the two verified Libri3Mix drivers. Each import links the original completed ledger event and side-specific receipt to the new reuse event. The audit rechecked the source audio, manifest, RTTMs, masks and commands. New artifacts must match the patched producer SHA and a complete event sequence for a fresh attempt. The original incomplete oracle attempt is excluded before transcript I/O. The retry writes its own numbered reports, then `final.json` and a terminal ledger snapshot on exit. [Retry verifier](retry.py) · [Lineage checks](runs/651c6876a2f045e99dd02c224ff6dbbd/rebind-validation.json) · [Launcher](start-retry.sh)

## Original invocation

The local user unit `dicow-direct-reaudit-20261203.service` follows producer invocation `c76c917f02c94129bee886b4e68bac43` and its `batch-f1h7_mp0` journal. It polls every 20 seconds. Each completed or reused official stage triggers one CPU verification. The producer PID and kernel start time bind the final drain to this invocation even if systemd collects or replaces the producer unit.

## Reports

The run directory contains the binding, one evidence file per verified stage, and numbered report snapshots. The highest numbered snapshot gives current progress. Once the producer exits, `final.json` gives all four conditions, eight decode sides and four driver stages, including producer failures, blocked stages, deferred work, unfinished attempts and audit failures. Each verified decode includes per-session cut IDs, input hashes and word error counts. All outputs use exclusive publication. A second launch for the same invocation cannot replace earlier evidence. [Run directory](runs/c76c917f02c94129bee886b4e68bac43/) · [Initial report](runs/c76c917f02c94129bee886b4e68bac43/report-000.json)

| Dataset | Full sessions | Oracle condition | DiariZen condition |
|---|---:|---|---|
| Libri3Mix both | 3,000 | dicow-4e412db5c1554a88 | dicow-c89526e8f05b76e2 |
| NOTSOFAR-1 Small-SDM | 160 | dicow-a2a6e52b97f9fa67 | dicow-c345fc3ce0ad1d38 |

For each side, the verifier checks the producer receipt against the pinned preflight, official installation, revision, model pins, command and manifest. It hashes the full manifest and recomputes the ordered cut/session roster. Each driver check covers RTTM membership and digest, mask digest, mask roster and speaker-item counts. Each DiariZen decode must bind to its own verified driver. The recorded checkpoint digest and audio provenance come from the master and pinned preflight respectively. The audit reads saved transcripts for scoring.

The decoder table and session directories must each cover the full manifest exactly. Each reference must match the manifest's normalized words, speakers, and times to one microsecond. The independent Python 3.12 installation of MeetEval 0.4.2 reads every saved reference and hypothesis and computes tcpWER with a 5-second collar. The audit checks insertions, deletions, substitutions, total errors and reference word counts against each CSV row and the official log totals. Counts must agree exactly. Rate checks allow absolute differences up to 1e-12 in fractional WER and 1e-10 in receipt percentage points.

Paper comparisons use the unrounded aggregate and the registered 0.1 percentage-point tolerance. Each side reports its paper difference independently. Once both scores verify, the condition also reports the A/B score difference and the number of sessions with differing hashes or counts. A paper miss still has a measured score. A failed receipt check has a reason and no accepted score. Frozen evaluation files are inputs only.

## Validation and operation

The completed Libri3Mix clean oracle control reproduced all 3,000 session counts and 26,420 errors over 164,797 words. The archived one-session NOTSOFAR pilot was rejected at roster validation, with 159 IDs missing. A local journal fixture exercised normal and interrupted exit, a completion arriving on the last poll, failed and blocked stages, missing receipts and exclusive publication. [Scoring controls](controls/validation.json) · [Monitor checks](controls/monitor-checks.json)

From the repository root, these commands inspect the unit and reproduce validation into a fresh directory. Choose a new output name on each rerun.

```bash
systemctl --user status dicow-direct-reaudit-20261203.service
cd audit/dicow-direct-reaudit-20261203
CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  nice -n 15 ../../.artifacts/env/dicow-independent/bin/python -I -B rescore.py --controls controls-repeat
../../.artifacts/env/dicow-independent/bin/python -I -B check_monitor.py controls-repeat/monitor-checks.json
```

The launch command is `./start.sh`. The one-shot unit uses a 3 GiB memory cap, zero swap, one CPU of quota, nice 15, idle I/O and local Unix sockets. Its only stage subprocess runs this directory's verifier. The unit finishes after the bound producer exits and its ledger is drained. Systemd displays a running one-shot unit as `activating (start)`. [Launcher](start.sh) · [Monitor](monitor.py) · [Verifier](rescore.py)
