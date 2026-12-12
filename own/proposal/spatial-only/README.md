# Spatial-only (S)

This implementation classifies a non-overlapping, oracle-segmented utterance by nearest registered azimuth. It applies a Hann STFT (512 samples, 256 hop at 16 kHz), weights each of the 21 microphone cross-spectra by inverse magnitude, averages their phases across frames, and scans the published planar array manifold on a 1° grid from 300 to 3500 Hz. The reference direction of each enrolled speaker is the circular mean of their three estimates. All inference uses the same fixed sound speed of 343 m/s.

In this directory, install with Python 3.11, run the tests, and run the predictor against the common data and S manifests.

```bash
PYTHON=python3.11 scripts/setup.sh
scripts/download.sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v
scripts/run.sh --mode enroll
scripts/run.sh --mode smoke
scripts/run.sh
.venv/bin/python scripts/score.py
```

`download.sh` retrieves Microsoft's pinned reference geometry for the comparison test. SRP-PHAT has no trained checkpoint. `configs/model.json` fixes the channel order and all analysis parameters. The tests compare every coordinate to the upstream function, recover a known synthetic plane-wave azimuth, check circular wraparound, and reject labels in evaluation input. See the shared manifest guide for the physical recording checks.

`--manifests DIR --data DIR --out DIR` override the default shared locations. Only the projected CSVs and source WAVs are needed to run inference independently. `--mode enroll` reads only enrollment and writes the reference used to freeze the spatial subset. Full inference writes predicted IDs, all candidate distances and each estimated azimuth to `results/`. Per-speaker enrollment angles, deviations and resultant lengths are in `enrollment.json`. Final evaluation joins oracle IDs to measure within-speaker drift. A resultant length near 1 indicates tightly clustered angles. The wall time in each prediction covers the segment read and classification.
