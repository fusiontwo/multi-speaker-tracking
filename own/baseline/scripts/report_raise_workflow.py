"""Execution follow-up from actual RAISE receipts; no new population Observation."""
import json
from pathlib import Path


def raise_workflow_followup(r):
    proof=json.loads(Path('results/logs/raise_workflow_validation.json').read_text())
    r.h('RAISE durable execution and actual IMAGINE integration')
    r.p('This follow-up closes an execution-interface gap, not the full-agent benchmark. '
        'The prior parser rejected a complete four-candidate Qwen response solely because it used Python literal syntax. '
        'The paper does not mandate JSON. A bounded, non-executing literal parser now accepts complete descriptions '
        'while requiring object names to match the published choices in order. Missing, reordered, ambiguous and NONE '
        'candidates remain rejected. No prompt, answer key or candidate description is substituted.')
    r.table(['Actual execution','Result','Scope'],[
        ['Strict-format prefix cohort','3 / 3 fell back to DIRECT','Three previously exposed software inputs; retained'],
        ['Structured producing fixture','4 generated references; 5 Qwen audio inputs','Original 50 steps / CFG7 / 5 s generator'],
        ['Final joint answer',f"{proof['strict_correct']} / 1 correct",'Incorrect; not a benchmark accuracy estimate'],
        ['Stage work / GPU allocation',f"{proof['measured_stage_seconds']:.3f} s / {proof['peak_gpu_allocated_bytes']/1024**3:.3f} GiB",'Includes stage model loads and one failed attempt; excludes shared preflight/score overhead'],
        ['Cached resumption',f"{proof['cached_resume_byte_identical_files']} files byte-identical",'No repeated model/API stages'],
        ['Full-agent MMAR + MMAU','2,000 inputs prepared; 0 full-agent predictions','Actual preflight blocked by missing API authentication']],
        [133,165,195])
    r.p('The joint model answers Heart rate monitor while the released fixture reference is Lie detector. '
        'This exposed integration fixture previously appeared in DIRECT/EXTRACT checks. The valid IMAGINE path '
        'does not establish a quality gain, acoustic hallucination, an original-paper result or a new research Observation. '
        'A missing-package failure is retained and was resolved by an explicit dependency-path launcher; the successful '
        'candidate stage survived resumption. Complete FLOAT waveforms, raw descriptions, all five-audio reasoning '
        'inputs, failed attempts, stage costs and original model identities are auditable.')
    r.p(f"Verification: {proof['unit_tests']} unit tests passed at that earlier stage. "
        'The full-cohort runner separates answer-free '
        'inference plans from post-completion grading, preserves published empty options, checks source/weight/output '
        'hashes on resume, and stops on network/OOM/backend failures. It does not convert such execution failures '
        'into algorithmic DIRECT fallback. Both full plans remain unexecuted. Original prompts, energy convention, '
        'SAM settings, additional LLM variants and the paper MMAU partition still limit fidelity. The other six '
        'baseline training/protocol requirements remain unchanged. Evidence: results/logs/raise_workflow_validation.json; '
        'commands and current primary-source release checks: docs/raise_full_workflow.md.')
