# FINAL AUTONOMOUS DIRECTIVE (2026-12-02) — run state for resumption

Start point: commit 7a7a83c36, tag baseline-4ready-35pass-20261201 (READY 4/8, Strict 35/149). Strict criteria, verdict code
and the 4 READY models are untouched by this directive's work.

## Workstreams
| Stream | What runs | Where | Resume |
|---|---|---|---|
| SPATEX | official released test sets (HF Heiheihaha17/SPATEX-testsets @ e644e84), new inference A then B | `recipes/spatex_official_20261202_gpu.sh`, log `.artifacts/outputs/spatex-official-20261202/logs/gpu.log` | re-run the script (it re-runs everything; ~1 h per installation); labels: `recipes/spatex_official_20261202_labels.sh` (skips existing) |
| LS-EEND | paper-faithful preprocessing + full eval/dev (CPU) | `.artifacts/outputs/lseend-paperfaithful-20261202/`, `evidence/inputs/lseend-paperfaithful-20261202.json` | see PROTOCOL.md blocks of 2026-12-02 |
| Nemotron | remaining free conditions, memory-safe route, latency/RTF/VRAM | `.artifacts/outputs/nemotron-paperfaithful-20261202/`, `evidence/inputs/nemotron-paperfaithful-20261202.json` | see PROTOCOL.md blocks of 2026-12-02 |
| PhaseCoder | 6M paper-faithful eval, 1.5M feasibility/retrain, Gemma system assessment | `.artifacts/outputs/phasecoder-paperfaithful-20261202/`, `evidence/inputs/phasecoder-paperfaithful-20261202.json` | see PROTOCOL.md blocks of 2026-12-02 |

GPU: every GPU step holds `flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock`. Priority: SPATEX > Nemotron
remaining conditions > PhaseCoder.
Download proxy for pip/uv/HF: `python3 tools/wifi_proxy.py 8899 wlp9s0` (not a systemd unit; restart after a reboot).
RECOVER-16 capture (recover16.service) runs 01:00-09:00 nightly: never stop it; MemAvailable > 10 GiB, disk > 60 GB.

## Facts established (2026-12-02)
- SPATEX released sets: 3,500 scenes / 10,500 WAVs, sha list `.artifacts/data/spatex-official-testsets-e644e84/files.sha256`.
- CE1 recovered scenes = released scenes up to 1 LSB PCM16 (`evidence/inputs/spatex-ce1-vs-released-20261202.json`).
- torchaudio 2.8 ffmpeg cannot read 9-ch WAVs; runs use `TORIO_USE_FFMPEG_VERSION=5` (soundfile backend, bit-identical decode).

## Progress log
- 03:41 SPATEX official A/B finished (all exit 0, A = B); collect -> evidence/inputs/spatex-official-20261202.json (commit b71a27815).
- 03:31 LS-EEND paper-faithful finished (agent): S=5 eval 20.993 / dev 21.451, A = B (commit eb6829aa1).
- SPATEX fixed-4 retraining: env/spatex-train-gpu (torch 2.8 + pyroomacoustics 0.9.0); data .artifacts/data/librispeech-spatex-train;
  experiment .artifacts/outputs/spatex-fixed4-retrain-20261202/exp (prepared, not started); throughput probe
  recipes/spatex_fixed4_throughput_20261202.sh queued on the GPU leases.
- Nemotron (agent): queue recipes/nemotron_paperfaithful_20261202_gpu.sh, log .artifacts/outputs/nemotron-paperfaithful-20261202/queue.log.
- PhaseCoder (agent): CPU, outputs .artifacts/outputs/phasecoder-paperfaithful-20261202/.
