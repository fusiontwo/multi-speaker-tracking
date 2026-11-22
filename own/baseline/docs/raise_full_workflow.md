# RAISE full-cohort execution and remaining external requirements

This extension implements a durable full-agent runner, not a claim that the
original RAISE benchmark has completed. It uses the original GPT-4o-mini,
Qwen2-Audio, Stable Audio Open 1.0 and SAM-Audio-large backends. Existing DIRECT
benchmark outputs are not relabeled as full-agent predictions.

## Implemented path

`baselines/raise/benchmark.py` separates preparation, inference and grading. The
MMAR and public MMAU test-mini plans contain all 1,000 items each. Only question,
choices, waveform identity and duration enter inference. Four MMAR questions
contain an empty published option; it is preserved in the original position.
Only the grading command opens answer annotations, after verifying the complete
prediction cohort and source hashes. Both strict option accuracy and unchanged
author scoring are retained. A partial or component cohort cannot acquire a
full-benchmark completion flag.

`durable.py` saves routing, validation, every generated reference, extraction and
final reasoning separately. Successful stages are reused only under the same
protocol/input signatures and intact result/audio hashes. All actual attempts
are retained. Network errors, missing dependencies, OOM and nonfinite signals
stop the run rather than counting as algorithmic DIRECT fallbacks. Candidate
rejection and finite extracted RMS below 0.01 remain explicit fallbacks. No
claim is made that a process killed between an API response and durable storage
can never require a repeated request.

`scripts/run_raise_benchmark.py` explicitly joins the original backend dependency
overlays and saves effective paths and package versions. This fixes reliance on
an earlier interactive shell's `PYTHONPATH`. The first structured IMAGINE run's
missing-package failure is preserved; resumption retains its successful Qwen
candidate response. That initial Qwen stage used the base NumPy environment;
subsequent generated-audio stages use the explicitly recorded combined overlay.
Full new-cohort runs should use the launcher from the start.

## Candidate interface correction

The paper requests candidate realizability/description checking; it does not
require JSON. The previous local adapter rejected a complete four-candidate Qwen
response solely because it used Python list/dictionary syntax. The new
`structured_candidates.py` accepts JSON or a bounded Python literal list through
`ast.literal_eval`, never `eval`. Descriptions in objects are accepted only if
each object contains exactly `sound` and `description`, and its sound matches
the corresponding published choice in the original order. It invents no missing
description and still rejects incomplete, ambiguous, reordered or NONE output.

The original prompts/model outputs remain unchanged. This syntax policy is a
local integration correction motivated by an already exposed software fixture,
not an original author prompt or a held-out method improvement. The old strict
JSON three-question run and prior failed IMAGINE fixture remain separate.
Their original source snapshot is recorded in
`results/logs/raise_benchmark_v1_source_snapshot.json`.

The real generated references use 50 steps, CFG 7 and five seconds at 44.1 kHz.
Full original FLOAT waveforms are preserved. SAM codec tail padding is saved,
but only the measured padding is removed before Qwen reasoning. Input clips
retain the previously disclosed 30-second prefix policy. RMS, exact prompts,
SAM variant/settings, model variants and MMAU paper partition remain original
reproduction uncertainties.

## Commands

Prepared current plans: `results/metrics/raise_full_mmar_v2` and
`results/metrics/raise_full_mmau_v2`. Preparation is not inference. After local
API setup, run from the workspace root:

```bash
.venv/bin/python -m scripts.configure_openai
.venv/bin/python -m scripts.with_openai_key -- .venv-gpu/bin/python -m scripts.run_raise_benchmark --output results/metrics/raise_full_mmar_v2
.venv/bin/python -m baselines.raise.benchmark score --output results/metrics/raise_full_mmar_v2
.venv/bin/python -m scripts.with_openai_key -- .venv-gpu/bin/python -m scripts.run_raise_benchmark --output results/metrics/raise_full_mmau_v2
.venv/bin/python -m baselines.raise.benchmark score --output results/metrics/raise_full_mmau_v2
```

The key helper is only needed if a key is not already configured. Repeating an
inference command resumes verified stages. Each full run requires actual router
access and enough persistent space for its generated/extracted audio; current
free space does not guarantee that both full runs can finish. The runner stops
before a new question if less than 128 MiB remains. It does not delete raw data
or earlier results. Some original weights are still on volatile `/dev/shm`.

Software component commands and actual return codes are in
`results/logs/raise_imagine_*receipt.json`. These explicitly requested branches
do not execute or replace the semantic router. Grading of any exposed fixture
is a case record, not dataset accuracy or a new research Observation.

## Current release checks

`results/logs/remaining_assets_renewed/audit.json` records a renewed bounded
search of 14 primary/public endpoints, response hashes and local requirements.
The checked [SpatialNet repository](https://github.com/Audio-WestlakeU/NBSS) has
no release entry; its [checkpoint-request issue](https://github.com/Audio-WestlakeU/NBSS/issues/43)
does not supply weights. The [PhaseCoder repository](https://github.com/google-deepmind/phasecoder)
still points to the same six-commit history and checkpoint release, without a
new label/preprocessing clarification in the checked issues. The public
[DCF-DS files](https://huggingface.co/ruoyu/DCF-DS/tree/main) still distinguish
SC_DCF_DS and MIMO_SE; the latter is invoked by the author's `multi_decode_sc_mimo_se`
script and is not evidence of trained MCA. No missing target checkpoint was
verified by these checks. Search absence is not proof that none exists.

The [official SMS-WSJ recipe](https://github.com/fgnt/sms_wsj) requires original
WSJ0/WSJ1 inputs; the local evaluation data do not supply that benchmark. The
previous complete official NOTSOFAR simulation archive listing totals
5,273,668,362,240 bytes. A bounded-storage streaming training implementation would
need its own faithful data-order, target-alignment and resume validation; merely
creating synthetic repetitions or starting a process does not complete the
original 1,700-hour MCA training recipe. The other requirements in
`remaining_reproduction_requirements.md` remain in force.
