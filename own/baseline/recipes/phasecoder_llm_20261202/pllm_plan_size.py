"""Size the reduced curriculum before training (rule fixed in the registration): sec/token from the smoke training steps
(logs/smoke.jsonl, steps 2-3; step 1 includes warm-up), tokens per example from the training specs (tokenizer + audio-token
formula), validation passes = 6 x 128 forward-only examples at 1/3 of a training example's cost, plus 2 min per segment for
loading. Choose the largest scale (step 0.005) with expected GPU time <= BUDGET_H. Writes plan.json via pllm_train.make_plan."""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pllm_common as C  # noqa: E402
import pllm_model as M   # noqa: E402
import pllm_train as T   # noqa: E402

BUDGET_H = float(sys.argv[1]) if len(sys.argv) > 1 else 3.5


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(M.VIEW_DIR))
    steps = [json.loads(l) for l in (C.OUT / 'logs/smoke.jsonl').read_text().splitlines()]
    steps = [s for s in steps if s.get('event') == 'step'][-2:]
    spt = sum(s['sec'] for s in steps) / sum(s['tokens'] for s in steps)
    peak = max(s['peak_gib'] for s in steps)
    ntok = {}
    scenes = {}
    for line in (C.OUT / 'data/specs-train.jsonl').read_text().splitlines():
        sc = json.loads(line)
        scenes[sc['id']] = sc
    def tokens(sid, qi):
        k = (sid, qi)
        if k not in ntok:
            sc = scenes[sid]
            q = sc['qa'][qi]
            mel = sc['n_samples'] // 160 + 1
            na = math.ceil((mel // 2) / 15) * 3
            ntok[k] = len(M.prompt_ids(tok, C.PROMPTS[q['task']]['system'], q['user'], na, True)) + \
                len(M.answer_ids(tok, q['answer']))
        return ntok[k]
    P = {t: [] for t in ('T1', 'T2', 'T3', 'T4')}
    for sid, sc in scenes.items():
        for qi, q in enumerate(sc['qa']):
            P[q['task']].append((sid, qi))
    rng = np.random.default_rng(0)
    sample = {t: [tokens(*v[i]) for i in rng.choice(len(v), 300, replace=False)] for t, v in P.items()}
    mean_tok = {t: float(np.mean(v)) for t, v in sample.items()}
    best = None
    for s in np.arange(0.02, 0.5, 0.005):
        plan = T.make_plan(round(float(s), 3))
        tot_tok = 0.0
        for st in plan['stages']:
            n = st['steps'] * T.ACCUM
            tot_tok += sum(st['share'][t] * n * mean_tok[t] for t in mean_tok)
        train_h = tot_tok * spt / 3600
        val_h = 6 * 128 * np.mean(list(mean_tok.values())) * spt / 3 / 3600
        seg = math.ceil((train_h + val_h) / (53 / 60))
        total_h = train_h + val_h + seg * 2 / 60
        if total_h <= BUDGET_H:
            best = (round(float(s), 3), plan, train_h, val_h, seg, total_h)
    s, plan, train_h, val_h, seg, total_h = best
    plan['sizing'] = dict(rule=f'largest scale (0.005 grid) with expected GPU time <= {BUDGET_H} h', sec_per_token=spt,
                          smoke_peak_gib=peak, mean_tokens_per_example=mean_tok, expected_train_h=train_h,
                          expected_val_h=val_h, segments=seg, expected_total_h=total_h)
    (C.OUT / 'plan.json').write_text(json.dumps(plan, indent=1))
    print(json.dumps(dict(scale=s, steps=[st['steps'] for st in plan['stages']], total_steps=plan['total_steps'],
                          visits=plan['total_steps'] * T.ACCUM, **plan['sizing'])))


if __name__ == '__main__':
    main()
