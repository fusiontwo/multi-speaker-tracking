# Reproducing the observation package

Run from the existing baseline checkout. The four original datasets, benchmark vendors, audited weights, ASR assets, saved predictions and the sibling Community-1 checkout must be available on the machine. The source snapshot is 4b18831baaba68acb6fbe43d428528b2e98fce4a. New work is contained in this package. The report, figures and aggregate tables are readable separately from these local prerequisites. No original audio or model weights are copied into the package.

```bash
P=results/paper_observations
dest=$(mktemp -d)
"$P/reproduction/run.sh" --replay "$dest"
.venv/bin/python "$P/reproduction/compare.py" "$dest"
bash results/research_direction/auxiliary_reliability/test_all.sh
```

**Replay** integrates the original reference turns, source posteriors, diarization hypotheses and estimated RTTM; realigns original recognition streams; reconstructs purchase outcomes and costs; reruns the constrained optimization; measures the WOLF windows and case waveforms; and regenerates the figures. Four primary measurements made during this study are read from the release in this mode: the PATSE bearing runs, the 18 four-microphone inference receipts, the 384 privileged-input ASR results, and the fixed-direction PATSE/PhaseCoder common-clip predictions. The raw predictions remain available in their separate ledgers. The filename and sample clock for every target diagnostic waveform are recorded.

**Raw mode** runs those four measurements again. The original PATSE room plan is replayed through gpuRIR and the frozen extractor. The existing spatial predecessor is run unchanged in a new process for each layout/recording. The original peak-normalizing writer and organizer Whisper are used for each target/slot clip. For Figs. 2–7 it also rereads the original 18 NOTSOFAR crops, verifies the sampled PCM hashes, runs frozen PATSE on two fixed queries, transcribes both outputs with the historical recognizer, and runs the published PhaseCoder head at raw and fixed common-peak gain. Only the compact receipts persist. Short-duration WAVs live in temporary RAM-backed directories. This mode requires CUDA, the original environment and ASR assets; wall times depend on the host and current load. New outputs go to an empty destination in either mode.

```bash
P=results/paper_observations
"$P/reproduction/run.sh" --raw "$(mktemp -d)"
```

**Figure-only rendering** uses measured rows already present in the package. Use `PAPER_OBS_OUT` to point at a replay output to preserve the delivered figures.

```bash
P=results/paper_observations
bash "$P/reproduction/prepare_fonts.sh"
.venv/bin/python "$P/reproduction/core_metrics.py"
.venv/bin/python "$P/reproduction/shared_cohort.py"
.venv/bin/python "$P/reproduction/evidence_view.py"
.venv/bin/python "$P/reproduction/graphics.py"
.venv/bin/python "$P/reproduction/supplement.py"
.venv/bin/python "$P/reproduction/paired_observations.py"
.venv/bin/python "$P/reproduction/shared_figures.py"
.venv/bin/python "$P/reproduction/collection.py"
.venv/bin/python "$P/reproduction/report_pdf.py"
.venv/bin/python "$P/reproduction/validate.py"
```

The font preparation script uses the checksum-verified Microsoft Times New Roman core-font archive and extracts the original TTF files into the ignored project runtime directory. Set `PAPER_TIMES_DIR` to a directory containing the same four verified faces to run offline. No system-wide installation is used. The figures are 7.1 inches wide, with TrueType subsets in the vector PDFs, outlined glyphs in the SVGs and 360-dpi PNGs. Source labels and captions remain editable in Python. The seventeen-page PDF collection contains the standalone vector pages.

Validation checks the stable 64-turn sample, recomputes word edit counts, reintegrates activity intervals, checks the 61-turn cross-model join and physically contained ID windows, rasterizes all seventeen plates and rejects off-page words or font substitutions. The resampling unit is the meeting, LibriCSS parent session or simulated room. Seed 20261123 controls 2,000 paired bootstrap draws and the target-access draw. The original inference and native decoder retain seed 2026.

To repeat just the two new frozen-model probes and their shared recognizer, run the following in the same environment. The archived and independently repeated inference JSON matched byte for byte, including both waveform digests for each of the 18 clips, all transcripts and 576 raw/normalized azimuth decisions.

```bash
P=results/paper_observations
probe_dir=$(mktemp -d)
PAPER_OBS_OUT="$probe_dir" OPENBLAS_NUM_THREADS=1 .venv/bin/python "$P/reproduction/shared_inference.py"
cmp "$P/05_model_complementarity/shared_inference.json" "$probe_dir/05_model_complementarity/shared_inference.json"
```

[Source index](../00_inventory/source_index.csv) · [WOLF sample hashes and channel paths](../00_inventory/wolf_sample_ranges.csv) · [Six checkpoint and config hashes](../00_inventory/checkpoints.csv) · [Software and hardware](environment.json) · [Independent checks](validation.json) · [Clean replay file hashes](clean_replay.csv) · [Full regression log](regression.log)
