# Runtime revisions and reproducibility limits

- Experiment protocol JSONs, raw multichannel WAVs, inputs, seeds, native PCM
  arguments, USB submission/completion counters and observed detections are
  retained. No failed recording was overwritten by a successful one.
- Initial native ALSA suite: the nonblocking drain loop did not recognize that
  SETUP already meant drain completion. Six runs therefore logged a cleanup
  timeout despite all intended PCM frames being submitted. Subsequent code
  checks SETUP before repeating drain. The original errors remain in run.json.
- A byte-for-byte source snapshot was not taken before those initial native
  runs. The final reusable source is hashed; do not claim its cleanup behavior
  is identical to that initial version. This limitation does not remove the
  original input/recording/stream-state evidence.
- The first native-rate USBFS C source and executable are preserved under
  `src_revisions/usbfs_v1/`. The reverse-submit control used the added
  `--reverse-submit` option in the current native source. Lower-rate executed
  C sources are preserved under `src_revisions/lower_rate_executed/`.
- The first32k test required a successful GET_CUR and stopped before payload
  transfer on PIPE error. Its gated source is preserved separately. Later32k
  and16k experiments logged that unsupported readback but actually submitted
  payload and evaluated recordings. Do not merge these distinct experiments.
- The first privileged access helper created a root-owned completion directory.
  The unprivileged trial could not write DONE; ACL restoration instead happened
  at its unchanged10-minute automatic deadline. A later helper fixes ownership.
  All restoration confirmations and before/after quiet mixer states are saved.
- Scheduler cancellation, quiet volume enforcement and speech-boundary gates
  were strengthened after the initial trials. Production long-form execution
  is still gated because source isolation, branch compatibility and complete
  speech boundary preservation are not satisfied by the current35-minute data.
- No ASR, separation, diarization, LLM or learned controller was newly evaluated
  during this USB investigation. CPU peak memory and latency distributions beyond
  recorded PCM timings were not instrumented; no such values are fabricated.
