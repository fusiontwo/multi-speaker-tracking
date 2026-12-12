# Language-only (L)

Qwen/Qwen3-4B-Instruct-2507 receives three labeled reference transcripts per enrolled ID, the last ten available unlabeled transcripts, and the current transcript. The chat template encodes the fixed system instruction and a JSON user message. The only valid completion is one enrolled letter with optional surrounding whitespace. Generated tokens, decoded responses, prompt hashes, batch size and batch time are preserved. The scoring rule counts unknown IDs, malformed responses and exceptions as errors. [Official checkpoint](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)

Run in this directory on Linux x86-64 with Python 3.11 and a BF16-capable NVIDIA GPU supported by the pinned CUDA 12.8 PyTorch wheel.

```bash
PYTHON=python3.11 scripts/setup.sh
scripts/download.sh
.venv/bin/python -m unittest discover -s tests -v
scripts/run.sh --mode smoke
scripts/run.sh
.venv/bin/python scripts/score.py
```

`configs/model.json` fixes the prompt, seed, BF16 precision, single beam, greedy decoding and eight-token limit. `use_model_defaults=False` prevents the checkpoint defaults from enabling sampling. Temperature is recorded as 1.0 and is inactive in greedy decoding. There is no constrained vocabulary or correction of invalid answers.

The measured backend runs the original Transformers decoder blocks one at a time on CUDA and stores weights and KV state in host RAM between blocks. Each microbatch has its own KV tensors, mask, positions and model inputs. This fits alongside other GPU workloads. The code uses PyTorch's functional call with full checkpoint weights. A regression test compares padded, multistep greedy generations against a fully GPU-resident tiny Qwen3 model with identical weights. The measured batch size is 24, with a 900-token microbatch budget. The reported seconds per utterance are batch wall seconds divided by actual batch size. GPU memory limits and model placement are in the config.

`--manifests DIR --out DIR` select alternative projected input and output locations. Inference requires only the L enrollment and evaluation CSVs and the checkpoint. All waveform paths, oracle IDs, numeric times, durations and other model outputs are absent from the prompt. `results/predictions.csv` preserves input order. Join `details.jsonl` by meeting and utterance IDs to inspect the raw response.
