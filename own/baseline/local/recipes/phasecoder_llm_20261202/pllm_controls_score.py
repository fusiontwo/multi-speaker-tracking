"""Score the PLLM spatial-information controls (registered 2026-12-02 18:58) with scorer A and the independent scorer B.

Run: env/dixtral/bin/python -I -B pllm_controls_score.py   -> controls/controls-summary.json
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pllm_common as C                    # noqa: E402
import pllm_score as A                     # noqa: E402
import pllm_score_independent as B         # noqa: E402

CD = C.OUT / 'controls'


def specs(name):
    return {json.loads(l)['id']: json.loads(l) for l in (C.OUT / f'data/specs-{name}.jsonl').read_text().splitlines()}


def rows(cond, split):
    p = CD / f'{cond}-{split}sub.jsonl'
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else None


def headline(sc):
    out = {}
    if 'T1' in sc:
        out.update(T1_az=sc['T1']['primary']['mae_az_deg'], T1_el=sc['T1']['primary']['mae_el_deg'],
                   T1_dist=sc['T1']['primary']['mae_dist_m'], T1_cov=sc['T1']['primary']['coverage'],
                   T1_count_acc=sc['T1']['primary'].get('count_accuracy'), T1_az_best=sc['T1']['best_assignment']['mae_az_deg'])
    if 'T2' in sc:
        out['T2_acc'] = sc['T2']['accuracy_pct']
    if 'T3' in sc:
        out.update(T3_wer_mean=sc['T3']['wer']['wer_mean_pct'], T3_wer_median=sc['T3']['wer']['wer_median_pct'],
                   T3_az=sc['T3']['primary']['mae_az_deg'], T3_el=sc['T3']['primary']['mae_el_deg'],
                   T3_dist=sc['T3']['primary']['mae_dist_m'])
    if 'T4' in sc:
        out.update(T4_acc=sc['T4']['accuracy_pct'], T4_wer_mean=sc['T4']['wer']['wer_mean_pct'],
                   T4_wer_median=sc['T4']['wer']['wer_median_pct'])
    return out


def ab_diff(a, b):
    fa, fb = B.flat(a), B.flat(b)
    common = set(fa) & set(fb)
    return max((abs(fa[k] - fb[k]) for k in common), default=None), len(common)


def separation(rs, scenes):
    """T1 scenes with two audible speakers: predicted vs true angular separation."""
    pairs, two, small = [], 0, 0
    n = 0
    for r in rs:
        if r['task'] != 'T1':
            continue
        P = [s for s in scenes[r['id']]['sources'] if not s['dropped']]
        if len(P) != 2:
            continue
        n += 1
        f = C.parse_fields(r['prediction'])
        a1, a2 = f.get(('azimuth_degrees', 1)), f.get(('azimuth_degrees', 2))
        true_sep = C.circ_diff(P[0]['az'], P[1]['az'])
        if isinstance(a1, float) and isinstance(a2, float):
            two += 1
            ps = C.circ_diff(a1, a2)
            pairs.append((true_sep, ps))
            small += int(ps < 10 and true_sep > 30)
    if not pairs:
        return dict(two_speaker_scenes=n, outputs_with_two_sources=0)
    t, p = np.array(pairs).T
    big = int(np.sum(t > 30))
    return dict(two_speaker_scenes=n, outputs_with_two_sources=two, share_two_sources=two / n,
                pearson_r_separation=float(np.corrcoef(t, p)[0, 1]) if len(t) > 2 else None,
                mae_separation_deg=float(np.mean(np.abs(t - p))),
                share_pred_sep_lt10_when_true_gt30=small / big if big else None, true_sep_gt30=big)


def main():
    res = {'registration': 'PROTOCOL.md "Registered 2026-12-02 18:58 KST: PLLM spatial-information controls" (block appended ~18:53)',
           'label': 'SUBSTITUTE LLM (Granite SFT checkpoint) reference experiment; not the Gemma system'}
    for split in ('test', 'rsl'):
        orig, rot = specs(f'{split}sub'), specs(f'{split}sub-rot90')
        R = {}
        for cond in ('sft', 'zero', 'shuffle', 'rotate90'):
            rs = rows(cond, split)
            if rs is None:
                continue
            truth = rot if cond == 'rotate90' else orig
            sa, sb = A.score(rs, truth), B.score(rs, truth)
            d, n = ab_diff(sa, sb)
            R[cond] = dict(examples=len(rs), headline=headline(sa), scorer_A=sa, ab_max_abs_diff=d, ab_compared=n,
                           separation=separation(rs, truth))
            if cond == 'rotate90':
                # secondary: the same outputs against the ORIGINAL truth (T2 references swapped back to the original answers)
                orig_ans = {(sc_id, q['task'], q['user']): q['answer'] for sc_id, sc in orig.items() for q in sc['qa']}
                rs_o = [dict(r, reference=orig_ans[(r['id'], r['task'], r['user'])]) for r in rs]
                R[cond]['vs_original_truth'] = headline(A.score(rs_o, orig))
        # T2 items whose answer changes under the rotation (informative subset)
        rot_ans = {(i, q['user']): q['answer'] for i, sc in rot.items() for q in sc['qa'] if q['task'] == 'T2'}
        changed = {(i, q['user']) for i, sc in orig.items() for q in sc['qa'] if q['task'] == 'T2'
                   and rot_ans.get((i, q['user'])) not in (None, q['answer'])}
        def t2acc(rs, use_rot):
            ok = []
            for r in rs or []:
                if r['task'] == 'T2' and (r['id'], r['user']) in changed:
                    ref = rot_ans[(r['id'], r['user'])] if use_rot else [q['answer'] for q in orig[r['id']]['qa'] if q['user'] == r['user']][0]
                    w = C.norm_text(r['prediction']).split()
                    ok.append(bool(w) and w[0] == ref)
            return (100 * float(np.mean(ok)), len(ok)) if ok else (None, 0)
        R['t2_rotation_changed_items'] = dict(
            n=len(changed), sft_vs_original=t2acc(rows('sft', split), False),
            rotate90_vs_rotated=t2acc(rows('rotate90', split), True), rotate90_vs_original=t2acc(rows('rotate90', split), False))
        # identity of mono input and prompt across conditions
        ident = {}
        base = {(r['id'], r['qa']): (r['mono_sha'], r['prompt_sha']) for r in (rows('sft', split) or [])}
        for cond in ('zero', 'shuffle', 'rotate90'):
            rs = rows(cond, split) or []
            ident[cond] = all(base.get((r['id'], r['qa'])) == (r['mono_sha'], r['prompt_sha']) for r in rs)
        R['mono_and_prompt_identical_to_sft'] = ident
        res[split] = R
    # leak checks
    pr = C.PROMPTS
    leak = {}
    for split in ('test', 'rsl'):
        sc = specs(f'{split}sub')
        users = {t: [q['user'] for s in sc.values() for q in s['qa'] if q['task'] == t] for t in ('T1', 'T2', 'T3', 'T4')}
        leak[split] = dict(
            t1_t3_prompts_are_fixed_variations=all(u in pr[t]['user']['all'] for t in ('T1', 'T3') for u in users[t]),
            t1_t3_prompts_without_digits=not any(re.search(r'\d', u) for t in ('T1', 'T3') for u in users[t]),
            t2_prompts_with_numbers=sum(bool(re.search(r'\d', u)) for u in users['T2']),
            t4_prompts_with_numbers=sum(bool(re.search(r'\d', u)) for u in users['T4']),
            note='T2 thresholds and T4 location/distance questions are question parameters by design (paper Appendix D), not answers')
    leak['system_prompts'] = 'one fixed Appendix D system prompt per task (pllm_common.PROMPTS), identical for every example'
    leak['mono_input'] = ('evaluation mono = mean of all channels (+10 dB); no spatial token is derived from it; the zero control '
                          'measures what mono audio + prompt alone yield')
    res['leak_checks'] = leak
    (CD / 'controls-summary.json').write_text(json.dumps(res, indent=1))
    for split in ('test', 'rsl'):
        for cond, v in res[split].items():
            if isinstance(v, dict) and 'headline' in v:
                print(split, cond, {k: (round(x, 2) if isinstance(x, float) else x) for k, x in v['headline'].items()},
                      'AB', v['ab_max_abs_diff'], 'sep', {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v['separation'].items()})
                if 'vs_original_truth' in v:
                    print('   rotate90 vs ORIGINAL truth', {k: (round(x, 2) if isinstance(x, float) else x) for k, x in v['vs_original_truth'].items()})
        print(split, 'T2 rotation-changed', res[split]['t2_rotation_changed_items'], 'identical', res[split]['mono_and_prompt_identical_to_sft'])
    print(json.dumps(leak))


if __name__ == '__main__':
    main()
