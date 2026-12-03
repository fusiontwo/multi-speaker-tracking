# SPATEX fixed-4 full-duration paired supervision

The earlier 12-update CPU experiment reported joint handoffs on 4/4 paired versus 1/4 standard training crops and 0/4 paired versus 1/4 standard held-out crops. It used 256 ms windows. The separate two-second level intervention tests frozen checkpoints. This run compares supervision on the complete waveforms. [Prior crop scores](../spatex-paired-12step-cpu/README.md) · [Level intervention](../spatex-level-followup/full-duration/PREREG.md) · [Registered design and timing basis](PREREG.md)

Each arm starts from the same hold3 model, Adam step 2,840 and scaler. Each sees 24 full two-second presentations of the same four scenes over 12 updates. The preregistered comparison changes the requested cue and its matching reverberant target. The prior crop study used hold2, fresh Adam and CPU FP32, so a difference between studies cannot isolate duration alone. [Input, optimizer and replay identities](preflight.json)

CPU readback checked all 96 target routes on 32 bitwise-reconstructed mixtures. All 16 Gate 3 mixture identities matched the archived roster. The independent dev-clean speaker pool and training speaker pool have zero overlap. The native model executed zero forwards during CPU preflight. Each endpoint scores the original and switched targets with requested cues, a shared zero cue, and rotated donor cues, and also scores source 2. All scores and denominators, including the released epoch-85 control, are written at completion. Historical Gate 3 recorded 16/16 original and 2/16 switched hits against a 12/16 requirement for each. [Independent readback](cpu-readiness.json) · [Historical Gate 3 receipt](../../.artifacts/outputs/spatex-fixed4-retrain-20261202/gates/gate3_hold3.json)

Systemd accepted attempt `run-eUXYFuCh` and the scheduler recorded it waiting for the first GPU lock at 02:59 KST on December 3. The first submission stopped during status logging before it acquired any lease. Its receipt records zero GPU seconds. The corrected service passed the private-lock smoke test covering occupied devices, successful stage completion, fair release between stages, failure publication and lease accounting. [First-attempt receipt](run-YtqWXTWj/resources.json) · [CPU queue test](queue-check.json) · [Current status](status.json)

From the repository root, inspect the durable service or verify the frozen inputs and code with these commands.

```sh
cat audit/spatex-full-pair-training/status.json
systemctl --user status spatex-fixed4-full-pair-training.service --no-pager
journalctl --user -u spatex-fixed4-full-pair-training.service -n 20 --no-pager
(cd audit/spatex-full-pair-training && sha256sum --quiet -c frozen.sha256)
```

The terminal publisher writes `RESULT.md` and the attempt's `resources.json`, including GPU lease seconds, worker times, CUDA allocator peaks, sampled device-wide use and worker peak RSS. A complete run also writes per-split control scores and paired contrasts in `comparison.json`, with per-scene predictions' metric values and waveform hashes in the evaluation stage receipts. The service yields both shared locks after each stage and allows 50 cumulative GPU minutes across both arms and all controls. [Queue and resource accounting](service.py) · [Terminal publisher](report.py)
