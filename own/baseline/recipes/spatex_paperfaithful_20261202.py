"""SPATEX final cell audit + PAPER-FAITHFUL tolerance protocol (PROTOCOL.md "Registered 2026-12-02 10:28 KST").

Reads (no inference): research_baseline/paper_faithful/spatex_official_20261202.csv (31 variable-array cells, A and B),
master_evaluation.csv (read only: the 11 fixed-array paper cells), the per-scene exports of installation A, the dITD second
execution .artifacts/outputs/spatex-ditd-20261202/gpu-fp32-b1-<subset>.jsonl (fallback: CPU fp32 pact.infer sample).
Writes evidence/inputs/spatex-paperfaithful-tolerance-20261202.json. The Strict criteria are not touched.
"""
import csv
import json
import math
import os
from pathlib import Path

import numpy as np

BASE = Path('/home/yereum/proj/multi-speaker/own/baseline')
ART = Path('/home/yereum/speech-official-XyMSS1/outputs')
CSV = BASE / 'research_baseline/paper_faithful/spatex_official_20261202.csv'
OUT = BASE / 'evidence/inputs/spatex-paperfaithful-tolerance-20261202.json'
EXPORT = ART / 'spatex-official-20261202/eval-A/per_scene/seg_2s/{s}/{e}/per_sample.csv'
EXP = {'9ch_match': 'spatex_variable_budget9', '9ch_unmatch': 'spatex_variable_budget9',
       '10ch_match': 'spatex_variable_budget10', '10ch_unmatch': 'spatex_variable_budget10'}
DITD = ART / 'spatex-ditd-20261202'

# printed precision of the paper value (arXiv main.tex); None = Figure 2 (authors' CSV value, no printed number)
PRINTED = {
    ('4ch fixed', 'Table 3', 'reference_scale_invariant_signal_noise_ratio_i'): ('12.90', 0.01),
    ('4ch fixed', 'Table 3', 'delta_IPD_mean'): ('0.614', 0.001),
    ('4ch fixed', 'Table 3', 'delta_ITD_gccphat_mean'): ('5.00', 0.01),
}
PRINTED_T1 = {  # Table 1/2 rows "Shared (SPATEX)" and Table 2
    'reference_scale_invariant_signal_noise_ratio_i': 0.01, 'reference_signal_noise_ratio_i': 0.01, 'pesq_nb': 0.01,
    'stoi': 0.001, 'delta_IPD_mean': 0.001, 'delta_ITD_gccphat_mean': 0.01, 'delta_ILD_mean': 0.001,
    'DOA_drift_deg': 0.001, 'Pres_at_5_percent': 0.1}
RULE_B = {'pesq_nb': 0.10, 'delta_IPD_mean': 0.010, 'delta_ILD_mean': 0.010, 'Pres_at_5_percent': 1.0}
SUBSETS = {'4ch fixed': ['1_4ch_fixed'], '2-8 matched': ['3_var_match'], '9-10 unmatched': ['9ch_unmatch', '10ch_unmatch']}


def export(s):
    return {r['sample_id']: r for r in csv.DictReader(open(str(EXPORT).format(s=s, e=EXP.get(s, 'spatex_variable'))))}


def ditd_dispersion(cond):
    """D = per-scene dITD(official GPU AMP b8 export) - dITD(second execution); returns sd(D), N, basis."""
    d = []
    basis = 'GPU fp32 batch-1 execution, all scenes'
    n_cond = 0
    for s in SUBSETS[cond]:
        ex = export(s)
        n_cond += len(ex)
        f = DITD / ('gpu-fp32-b1-%s.jsonl' % s)
        if f.exists():
            rows = [json.loads(x) for x in open(f)]
            assert len(rows) == len(ex), (s, len(rows))
        else:
            f = DITD / ('cpu-fp32-pactinfer-%s.jsonl' % s)
            rows = [json.loads(x) for x in open(f)]
            basis = 'tolerance estimated from 25-scene samples (CPU fp32 pact.infer)'
        for r in rows:
            d.append(float(ex[r['sample_id']]['delta_ITD_gccphat_mean']) - r['delta_ITD_gccphat_mean'])
    d = np.asarray(d)
    sd = float(d.std(ddof=1))
    return {'sd_D_us': sd, 'n_D': int(d.size), 'mean_D_us': float(d.mean()), 'scenes_D_nonzero': int((np.abs(d) > 1e-3).sum()),
            'N_condition': n_cond, 'three_sd_over_sqrtN_us': 3 * sd / math.sqrt(n_cond), 'basis': basis}


def main():
    rows = list(csv.DictReader(open(CSV)))
    assert len(rows) == 31
    cells = []
    disp = {}
    for r in rows:
        cond, table, metric = r['condition'], r['paper_table'], r['metric']
        paper, A, B = float(r['paper']), float(r['A']), float(r['B'])
        reg = float(r['registered_tolerance']) if r['registered_tolerance'] else None
        if (cond, table, metric) in PRINTED:
            printed, q = PRINTED[(cond, table, metric)]
        elif table == 'Figure 2':
            printed, q = None, None
        else:
            q = PRINTED_T1[metric]
            printed = ('%.' + str(max(0, -int(round(math.log10(q))))) + 'f') % paper
        if reg is not None:
            tol, basis, judgment = reg, '(a) registered Strict tolerance', False
        elif metric in RULE_B:
            tol, basis, judgment = RULE_B[metric], '(b) 10 display units of the printed value', False
        else:
            assert metric == 'delta_ITD_gccphat_mean'
            if cond not in disp:
                disp[cond] = ditd_dispersion(cond)
            tol = max(10 * q, disp[cond]['three_sd_over_sqrtN_us'])
            basis = '(c) max(10 display units, 3 sd(D)/sqrt(N)); ' + disp[cond]['basis']
            judgment = True
        inside_a = abs(A - paper) <= tol + 1e-12
        inside_b = abs(B - paper) <= tol + 1e-12
        cells.append({
            'condition_id': r['condition_id'], 'condition': cond, 'paper_table': table, 'metric': metric,
            'subsets': r['subsets'], 'model': 'released variable-array 85.pt (spatex_variable.pt)',
            'paper': paper, 'paper_printed': printed, 'display_unit': q, 'A': A, 'B': B,
            'abs_diff_A': abs(A - paper), 'abs_diff_B': abs(B - paper), 'signed_diff_A': A - paper,
            'rounds_to_printed_value_A': (abs(A - paper) <= q / 2 + 1e-12) if q else None,
            'strict_registered_tolerance': reg, 'strict_inside_A': (abs(A - paper) <= reg) if reg is not None else None,
            'strict_inside_B': (abs(B - paper) <= reg) if reg is not None else None,
            'pf_tolerance': tol, 'pf_basis': basis,
            'pf_word_A': 'PF-INSIDE' if inside_a else 'PF-OUTSIDE', 'pf_word_B': 'PF-INSIDE' if inside_b else 'PF-OUTSIDE',
            'judgment_dependent': bool(judgment and inside_a and inside_b)})
    conds = {}
    for c in cells:
        k = (c['condition_id'], c['condition'])
        conds.setdefault(k, []).append(c)
    cond_out = []
    for (cid, cname), cs in conds.items():
        allin = all(c['pf_word_A'] == 'PF-INSIDE' and c['pf_word_B'] == 'PF-INSIDE' for c in cs)
        cond_out.append({'condition_id': cid, 'condition': cname, 'cells': len(cs),
                         'paper_faithful': 'PAPER-FAITHFUL PASS' if allin else 'PAPER-FAITHFUL NOT PASS',
                         'judgment_dependent_cells': [c['metric'] for c in cs if c['judgment_dependent']],
                         'strict_unchanged': 'Strict criteria unchanged; this word is not a Strict result'})
    fixed = []
    with open(BASE / 'master_evaluation.csv') as fh:
        for r in csv.DictReader(fh):
            if r['model'] == 'spatex' and r['paper_row'] == 'SPATEX fixed-4':
                fixed.append({'condition_id': r['condition_id'], 'paper_table': r['paper_table'],
                              'cell': r['paper_column'], 'paper': float(r['published_score']),
                              'needs': "the authors' fixed-array-trained checkpoint (archived pact_fixed4 97.pt, unreleased)",
                              'status': 'not evaluable with released assets; the variable-array 85.pt is never used for it'})
    out = {
        'created_by': 'recipes/spatex_paperfaithful_20261202.py',
        'registration': 'PROTOCOL.md "Registered 2026-12-02 10:28 KST: SPATEX PAPER-FAITHFUL tolerance protocol"',
        'post_hoc': 'yes: all 31 values were known before this protocol was registered (disclosed in the registration)',
        'strict_unchanged': 'Strict criteria, registered tolerances, verdict code, master_evaluation.csv: not changed; no Strict PASS',
        'source_record': 'evidence/inputs/spatex-official-20261202.json (A = B on every value)',
        'cells_variable_array': cells,
        'conditions_variable_array': cond_out,
        'ditd_dispersion': disp,
        'cells_fixed_array': fixed,
        'model_requirement': {
            'variable_array_85pt': '31 cells: Table 1 "Shared (SPATEX)" rows (2-8 matched, 9-10 unmatched; 9 metrics each), Table 2 '
                                   'SPATEX row (4 SI-SNRi cells; 2-8 matched / 9-10 unmatched SI-SNRi shared with Table 1), Table 3 '
                                   '"SPATEX (variable-array)" row (SI-SNRi, dIPD, dITD), Figure 2 variable-array curve (offset 0 '
                                   'SI-SNRi and DOA drift; cue errors 5/10/15 deg x 2)',
            'fixed_array_97pt': '11 cells: Table 3 "SPATEX (fixed-4)" row (SI-SNRi 13.22, dIPD 0.627, dITD 4.75), Figure 2 fixed-array '
                                'curve (offset 0 SI-SNRi 13.2384 / drift 2.0696; cue errors 5/10/15 deg x 2). Checkpoint unreleased; '
                                'never evaluated with 85.pt. An independent reduced-scale retrain is reported separately '
                                '(evidence/inputs/spatex-fixed4-retrain-20261202.json), never as these cells.'},
        'earlier_audit_findings': {
            'source': 'audit/reaudit-spatex/VERDICT.json (2026-12-01, NOT VERIFIED; 4 Major)',
            'SPX-M1': {'finding': 'cue-error SI-SNRi rests on a command amendment written after the CE1 values were known',
                       'status': 'PARTLY RESOLVED: on the released data eval_doa_preservation --offsets was registered before any '
                                 'inference (PROTOCOL.md 01:42 item 3; Outcome 03:42) and entered as post hoc '
                                 '(research_baseline/paper_faithful/post_hoc_decisions_20261202.json id spatex-cue-error-command, '
                                 'result_known_before: yes, CE1). User adoption for Strict is still open; Strict unchanged.'},
            'SPX-M2': {'finding': 'verdict code cannot PASS a condition with un-toleranced rows (PESQ, dIPD, dITD, dILD, Pres@5)',
                       'status': 'UNCHANGED FOR STRICT by user decision (2026-12-01: no tolerance added afterwards; 2026-12-02: '
                                 'verdict code untouched). Addressed only in this separate PAPER-FAITHFUL protocol (PROTOCOL.md '
                                 '10:28), which never changes Strict.'},
            'SPX-M3': {'finding': 'scene-identity label overstated (recovered-rule scenes, only demo scenes compared)',
                       'status': 'RESOLVED: the authors released the test sets (HF Heiheihaha17/SPATEX-testsets @ e644e84); all '
                                 'paper-faithful numbers use the released WAVs directly (PROTOCOL.md 01:42; '
                                 'evidence/inputs/spatex-ce1-vs-released-20261202.json shows CE1 = released up to 1 LSB).'},
            'SPX-M4': {'finding': 'post-hoc decisions not in the registers',
                       'status': 'RESOLVED FOR THE PAPER-FAITHFUL TRACK: research_baseline/paper_faithful/'
                                 'post_hoc_decisions_20261202.json (spatex-cue-error-command, spatex-released-9-10-loader-budget, '
                                 'spatex-soundfile-backend, spatex-9-10-pooling) + PROTOCOL.md 01:42/01:45/10:28. The frozen Strict '
                                 'register research_baseline/post_hoc_decisions.json and approved_scope.json are unchanged (no '
                                 'Strict PASS is claimed).'},
            'SPX-m3': {'finding': "4ch-fixed dITD: the authors' export matches CUDA eval batch 2, not the default 8",
                       'status': 'CONFIRMED AND EXPLAINED in evidence/inputs/spatex-ditd-20261202.json (batch composition is one of '
                                 'the execution-numerics sources of whole-lag flips); batch 8 (release default) is kept.'}},
        'summary': {
            'cells': len(cells),
            'registered_tolerance_cells': sum(c['strict_registered_tolerance'] is not None for c in cells),
            'registered_inside_A_and_B': sum(bool(c['strict_inside_A'] and c['strict_inside_B']) for c in cells
                                             if c['strict_registered_tolerance'] is not None),
            'pf_inside_A_and_B': sum(c['pf_word_A'] == 'PF-INSIDE' and c['pf_word_B'] == 'PF-INSIDE' for c in cells),
            'pf_outside': [(c['condition'], c['metric'], round(c['abs_diff_A'], 4), c['pf_tolerance']) for c in cells
                           if c['pf_word_A'] != 'PF-INSIDE' or c['pf_word_B'] != 'PF-INSIDE'],
            'judgment_dependent': [(c['condition'], c['metric']) for c in cells if c['judgment_dependent']],
            'conditions_pf_pass': [c['condition'] for c in cond_out if c['paper_faithful'] == 'PAPER-FAITHFUL PASS'],
            'fixed_array_cells': len(fixed)},
    }
    OUT.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out['summary'], indent=1))
    print(json.dumps(disp, indent=1))
    for c in cells:
        print('%-16s %-9s %-46s paper %-8s A %.4f |d| %.4f reg %-5s PF %.4f %s %s' % (
            c['condition'], c['paper_table'], c['metric'], c['paper_printed'] or '%.4f' % c['paper'], c['A'],
            c['abs_diff_A'], c['strict_registered_tolerance'], c['pf_tolerance'], c['pf_word_A'],
            'J' if c['judgment_dependent'] else ''))


if __name__ == '__main__':
    main()
