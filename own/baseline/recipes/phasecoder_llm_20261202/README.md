# PhaseCoder spatial LLM — SUBSTITUTE LLM (Granite Speech 3.3 2B), reduced-scale retrain (PLLM, 2026-12-02)

Snapshot of the scripts that run in `.artifacts/outputs/phasecoder-llm-20261202/scripts/` (the working copy; `.artifacts` is not
under git). This is NOT PhaseCoder's Gemma system (Gemma gated: HTTP 403, licence not accepted). Registration: PROTOCOL.md
"Registered 2026-12-02 12:14 KST: PhaseCoder spatial LLM, substitute system (PLLM)". plan.json = the sizing fixed before training.

Run from `.artifacts/outputs/phasecoder-llm-20261202/` (paths in the scripts are relative to `scripts/`):
- train / resume: `setsid nohup bash scripts/run_train.sh >> logs/train-driver.log 2>&1 < /dev/null &` (continues from ckpt/resume.pt)
- evaluate: `setsid nohup bash scripts/run_eval.sh baseline:test baseline:rsl sft:test sft:rsl >> logs/eval.log 2>&1 < /dev/null &`
- score: `cd scripts && for s in test rsl; do ../../../env/dixtral/bin/python -I -B pllm_score.py $s baseline sft && python3 -I -B pllm_score_independent.py $s baseline sft; done && python3 -I -B pllm_record.py`
