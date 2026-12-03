# Acoustic-only (V)

The frozen SpeechBrain ECAPA-TDNN checkpoint extracts one 192-dimensional vector per oracle utterance on the center microphone (ch0, 16 kHz). Three unit-length enrollment embeddings per speaker are averaged and normalized. Evaluation chooses the largest cosine similarity. The predictor opens only the single channel listed in the V projection and uses fully contained audio samples. It retains short utterances and records exceptions as errors.

```bash
PYTHON=python3.11 scripts/setup.sh
scripts/download.sh
.venv/bin/python -m unittest discover -s tests -v
scripts/run.sh --mode smoke
scripts/run.sh
.venv/bin/python scripts/score.py
```

Run these commands from this directory. The download script reuses the pinned Hugging Face snapshot when available and verifies checkpoint hashes. The environment uses CPU inference with two Torch threads. The tests exercise sub-sample oracle bounds, cosine classification and rejection of evaluation labels. [Official ECAPA checkpoint](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/tree/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286)

Override the default shared locations with `--manifests DIR --data DIR --out DIR`. Inference requires the two V CSVs, the checkpoint and the referenced WAV files. `results/details.jsonl` stores the raw embedding and the cosine score for every enrolled ID. `results/enrollment.json` contains all registration embeddings and their normalized centroids. Prediction wall time includes the waveform read and ECAPA extraction. The standalone scorer takes `--truth` and `--predictions` after inference.
