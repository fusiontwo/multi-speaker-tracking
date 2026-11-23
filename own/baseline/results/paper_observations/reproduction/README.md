# Reproducing the observation package

Run from the existing baseline checkout. The four original datasets, benchmark vendors, audited weights, ASR assets, saved predictions and the sibling Community-1 checkout must be available on the machine. The source snapshot is 4b18831baaba68acb6fbe43d428528b2e98fce4a. New work is contained in this package. The report, figures and aggregate tables are readable separately from these local prerequisites. No original audio or model weights are copied into the package.

```bash
P=results/paper_observations
dest=$(mktemp -d)
"$P/reproduction/run.sh" --replay "$dest"
.venv/bin/python "$P/reproduction/compare.py" "$dest"
bash results/research_direction/auxiliary_reliability/test_all.sh
```

**Replay** integrates the original reference turns, source posteriors, diarization hypotheses and estimated RTTM; realigns original recognition streams; reconstructs purchase outcomes and costs; reruns the constrained optimization; measures the WOLF windows and case waveforms; and regenerates the figures. Three primary measurements made during this study are read from the release in this mode: the PATSE bearing runs, the 18 four-microphone inference receipts, and the new 384 privileged-input ASR results. The raw predictions remain available in their separate ledgers. The filename and sample clock for every target diagnostic waveform are recorded.

**Raw mode** runs those three measurements again. The original PATSE room plan is replayed through gpuRIR and the frozen extractor. The existing spatial predecessor is run unchanged in a new process for each layout/recording. The original peak-normalizing writer and organizer Whisper are used for each target/slot clip. Short-duration WAVs live in temporary RAM-backed directories. This mode requires CUDA, the original environment and ASR assets; wall times depend on the host and current load. New outputs go to an empty destination in either mode.

```bash
P=results/paper_observations
"$P/reproduction/run.sh" --raw "$(mktemp -d)"
```

**Figure-only rendering** uses measured rows already present in the package. Use `PAPER_OBS_OUT` to point at a replay output to preserve the delivered figures.

```bash
P=results/paper_observations
.venv/bin/python "$P/reproduction/graphics.py"
.venv/bin/python "$P/reproduction/supplement.py"
.venv/bin/python "$P/reproduction/report_pdf.py"
.venv/bin/python "$P/reproduction/validate.py"
```

The first command also accepts individual figure functions such as `speaker`, `spatial`, `microphone` or `recover`. Validation independently reintegrates sample turns by scalar midpoint-and-set arithmetic, checks the stable 64-turn draw, recomputes ASR edit counts, checks source identity constraints and re-rasterizes every figure PDF. The shared resampling unit is a meeting, LibriCSS parent session or simulated room according to the estimate. Seed 20261123 generates 2,000 paired bootstrap draws and the target diagnostic cohort. Recording inference and native decoder calls preserve the original seed 2026. Original configuration files and SHA-256 receipts accompany the inventory. Vector SVGs retain text and cell geometry, including the spectral plates. Rendered PNGs are 360 dpi. Chrome and Poppler are used for report typesetting and PDF validation.

[Source index](../00_inventory/source_index.csv) · [WOLF sample hashes and channel paths](../00_inventory/wolf_sample_ranges.csv) · [Six checkpoint and config hashes](../00_inventory/checkpoints.csv) · [Software and hardware](environment.json) · [Independent checks](validation.json) · [Clean replay file hashes](clean_replay.csv) · [Full regression log](regression.log)
