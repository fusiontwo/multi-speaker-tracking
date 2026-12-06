# SPATEX native 9–10-microphone dITD

Completed and verified on CPU at 16:09 KST on 2026-12-03. The independent native mean was **6.907639 µs** across all 1,000 scenes. The released lag scorer agreed on all 40,500 enhanced and target pairs. On the released fixed-four positive control, the CPU scores match all 500 public author scene scores and average **5.000000 µs**. [Full results](RESULTS.md) · [Verification checksums](SHA256SUMS)

This audit addresses the variable-array epoch-85 row of Table 1. The paper prints **6.89 µs** for the pooled unmatched 9–10-mic condition. The two earlier local runs of the released evaluator return **7.930556 µs** for nine mics and **6.777778 µs** for ten, or **7.354167 µs** across 1,000 scenes. The absolute difference is 0.464167 µs (6.74% of the printed value). The two local exports agree on every scene. [Paper, Tables 1 and 3](https://arxiv.org/abs/2611.03119v1) · [Previous cell audit](../../evidence/inputs/spatex-paperfaithful-tolerance-20261202.json)

The [per-scene comparison](scenes.csv) covers the full roster. Every CPU score is populated. Each row distinguishes the paper aggregate, the public author scene score where one exists, local A/B evaluator scores, the FP32 prediction digest and any retained local WAV. [Measured progress and ETA](progress.json) · [Retained WAV inventory](retained.csv)

## Evidence and interpretation

| Source | What it supplies |
| --- | --- |
| Pinned public test set | Original 8 kHz mixture, reverberant target, enrollment and geometry/azimuth. The two unmatched native subsets each contain 500 scenes with 16,000 samples and 9 or 10 valid channels. All three audit archives were verified against their LFS hashes, and the input manifest against the archive members. [Dataset revision](https://huggingface.co/datasets/Heiheihaha17/SPATEX-testsets/tree/e644e8496c99e74b259bc01e1f098553ae0d0ef9) |
| Pinned release | The variable-array weights, inference code and evaluator. The checkpoint SHA-256 is `99d873350c1346f6ded2bb1fc45c055381412b8f2d1bf1f2e4f2f7324896d815`. Strict loading uses the original config on four mics. For native 9/10 the only config change raises the input validation cap from 8 to 10. Each forward receives the actual channel count and geometry. [Inference](https://github.com/Wenanzhi/SPATEX/blob/9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05/pact/inference.py) |
| Pinned public author results | The archived variable-array per-scene CSVs cover fixed four, 2–8 matched and 2–8 unmatched. The archived Table 1 row called `4_var_unmatch` belongs to 2–8 microphones. The archive has no author per-scene scores or enhanced outputs for the 1,000-scene native condition. Table 3's fixed-four variable-array control has 500 author scores averaging 5.00000044 µs, printed as 5.00. [Per-scene archive](https://github.com/Wenanzhi/SPATEX/tree/9f9f2b5fe55ddbe15522a45d574526f368a05c48/results/per_scene/pact_full) · [Archived Table 1](https://github.com/Wenanzhi/SPATEX/blob/9f9f2b5fe55ddbe15522a45d574526f368a05c48/results/table1.csv) |
| Local experiments | Installations A and B ran the released evaluator with CUDA AMP and batch eight. This follow-up uses CPU FP32, batch one, and scores the unquantized enhancement. The joins use subset and six-digit scene ID. Every record binds the three input files and the interleaved float32 output with SHA-256. [Source hashes](provenance.json) · [Preregistration](PLAN.md) |

### Scoring contract

The supplied direction is the target cue. Waveform channel index and coordinate index stay aligned from input to output. The model receives the mixture, geometry and azimuth. The scorer receives the enhanced and target waveforms. It uses every valid unordered microphone pair, including pairs that exclude microphone zero. Each selected scene is valid over its full two seconds, with an all-valid microphone mask. There is no VAD or time-frequency mask in this evaluation metric. [Release evaluator](https://github.com/Wenanzhi/SPATEX/blob/9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05/src/training/network_TACDeFTAN2.py#L542-L566)

For each pair the independent NumPy implementation uses a 32,768-point real FFT in float64, PHAT with the release float32 epsilon, and the first maximum of signed real correlation on lags −8 through +8. There is no interpolation. The absolute difference of the enhanced and target lags is multiplied by 125 µs per sample. The scene score is the mean over 36, 45 or 6 pairs. The pooled paper comparison weights all 1,000 scene means equally. Both scorers also run a known +1-sample delay and an inverted impulse with a weaker positive peak at −3 samples. [Release GCC-PHAT](https://github.com/Wenanzhi/SPATEX/blob/9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05/src/helpers/utils.py#L443-L479) · [Independent implementation](score.py)

A direct check on archived fixed-four estimates holds waveforms fixed across the earlier evaluator CSV, the unmodified release CPU scorer and the new NumPy scorer. Its saved outputs came from a separate batch-two run on regenerated inputs. It uses that run's exact targets and reports how often the decoded targets equal the released recordings. The primary 1,500-scene experiment uses the pinned original release throughout. [Same-waveform check](control.py)

The fixed-four same-waveform control recovered all 500 saved scene scores and all 500 public author scores at the integer-lag resolution, averaging **5.000000 µs**. All 500 decoded targets differ from the corresponding original release WAV by at most one PCM16 step. Substituting the released targets with the enhanced audio held fixed changed zero of 3,000 reference-pair lags and zero scene scores. [Control receipt](control.json)

Without native paper-era per-scene scores or bound enhanced waveforms, the pooled paper figure cannot identify which scenes differ or distinguish a historical data, checkpoint or execution difference. Counts of nearly equal correlation peaks describe the current outputs. The prior 30/31 classification used a disclosed post-hoc rule, with native dITD outside its 0.166006 µs tolerance. This audit concerns the simulated benchmark. LOCATA generalization is a separate question.

The retained CLI WAVs cover every twentieth scene in all three subsets. The restart validated each waveform against the earlier signed pair-lag record and the pinned inputs. Seven completed fresh predictions had identical interleaved float32 hashes. The other 68 WAVs supplied the predictions directly. All 75 WAVs are local CPU outputs. [Retained waveforms and hashes](retained.csv)

## Reproduction

Run from this directory on the offline host. For attended or unattended use, `bash launch.sh` starts or reattaches the two restart-on-failure user units. User lingering is enabled on this host. The collector runs without an attached terminal, publishes the per-scene CSV, and writes the final report and checksums after the independent verification. The following commands can also rebuild the evidence directly. `run.sh` resumes completed scene records and locks against a duplicate run. Use `wc -l rows/*.jsonl` for live counts and `journalctl --user -u spatex-ditd-fullscene-cpu` for the service log. The two workers use CPU pairs 2–3 and 4–5. The live unit uses nice 10, 400% CPU quota, a 6 GiB memory high watermark, an 8 GiB limit and zero swap.

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
py=../../.artifacts/env/spatex/bin/python
"$py" -IB provenance.py
"$py" -IB control.py
bash run.sh
python3 -IB summarize.py
python3 -IB summarize.py --verify
```

The final summary requires exactly 500 unique IDs in each subset. In the raw records, `pred` and `ref` contain signed lags in lexicographic upper-triangle pair order. `lag` is NumPy float64 and `native_lag` is the released PyTorch implementation. `near` counts top-two relative gaps below 1%. The full comparison can be rebuilt with Python's standard library from the shipped records and scene CSV using `--verify`.
