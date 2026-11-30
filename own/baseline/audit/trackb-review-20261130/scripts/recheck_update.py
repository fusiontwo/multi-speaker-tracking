"""Reviewer re-check after commit 1498d65cc (PROTOCOL.md 'Correction 2026-11-30 14:11 KST' and the two record keys):
updates VERDICT.json in place, keeping the initial verdicts and findings."""
import json
from pathlib import Path
A = Path('/home/yereum/proj/multi-speaker/own/baseline/audit/trackb-review-20261130')
V = json.loads((A / 'VERDICT.json').read_text())
pc, sp = V['phasecoder'], V['spatex']
recheck_common = [
    'Commit 1498d65cc changes only PROTOCOL.md (+26 lines, new correction block), appends one key to each record '
    '(phasecoder adoption_2026_11_30, spatex independent_review) and adds this audit folder; no recipe, tool, official tree or '
    'output changed (no file under outputs/phasecoder-trackb-20261130, outputs/spatex-trackb-20261130 or '
    'outputs/phase-directions-release newer than 12:50; metrics/npz/manifest hashes still equal the records; runners 8ef2d9e6 / '
    '442a1f08 / spatex recipe unchanged; src/spatex clean).',
]
pc['initial_verdict'] = pc['verdict']
pc['verdict'] = 'VERIFIED'
pc['verdict_parts']['adopted_amendment_as_written'] = (
    'VERIFIED after the 14:11 correction: the basis now cites the release twin and the reviewer\'s official-package re-run '
    '(signed 2.81, colab 172.40, colab+180 7.60 deg) instead of the modified-model run; adoption recorded in the record')
pc['verdict_scope'] = ('Registered result and all numbers verified; the post-hoc signed-grid adoption now rests on admissible '
                       'score-independent evidence (paper Appendix B eq. 7/11/12 as an inference plus the synthetic control '
                       'reproduced with the unmodified official package). Never a Strict PASS; not Table 1.')
status = {'PC-1': 'RESOLVED (correction block PC-1; record adoption_2026_11_30.score_independent_basis); residual wording: see PC-9',
          'PC-2': 'RESOLVED (disclosed in correction block; the 12:02 text itself still says Appendix A, superseded)',
          'PC-3': 'RESOLVED (record key adoption_2026_11_30; the older record keys and the run\'s posthoc files keep the pre-decision note, disclosed)',
          'PC-4': 'DISCLOSED', 'PC-5': 'DISCLOSED', 'PC-6': 'DISCLOSED as a limitation', 'PC-7': 'DISCLOSED', 'PC-8': 'DISCLOSED'}
for f in pc['findings']:
    f['status'] = status[f['id']]
if not any(f['id'] == 'PC-9' for f in pc['findings']):
    pc['findings'].append(dict(
        id='PC-9', severity='Minor', status='OPEN (wording only; does not block)',
        evidence=('The correction block and adoption_2026_11_30.score_independent_basis describe .artifacts/outputs/phase-directions-release '
                  'as "(unmodified official package)". That folder was produced on 2026-11-26 by the release-layout runtime '
                  '(layout.json: model text 14cf4db2 = working tree with the release jnp.repeat hunk restored, still carrying the '
                  'float32 pe cast; loader 8b34195, the patched loader), not by the pristine export (77ea50be / 27a6956b). Its posteriors '
                  'are bit-identical to the reviewer\'s re-run with the unmodified official package '
                  '(audit/trackb-review-20261130/out/pc-direction-control-official.json). The 12:02 amendment\'s "registered at 12:0x" '
                  '(for the 11:38 registration) is not corrected.'),
        consequence=('The numbers cited are exactly the official-package numbers, so nothing changes; for provenance the evidence to cite '
                     'is the reviewer\'s official-package re-run file, with the 11-26 folder as its bit-identical twin.')))
for f in sp['findings']:
    f['status'] = 'DISCLOSED (correction block; record independent_review)'
V['recheck_2026_11_30'] = dict(
    trigger='coordinator message after commit 1498d65cc (PROTOCOL.md "Correction 2026-11-30 14:11 KST: Track B outcomes after the independent review")',
    checks=recheck_common + [
        'PhaseCoder adoption_2026_11_30 numbers (MAE 12.0005, Acc@10 0.5963, Munkres 8.86 / 0.8944) equal the reviewer\'s recomputation.',
        'SPATEX independent_review entries match the review (verdict, disclosed items, pinned CPU control 13.470877 dB).',
        'Correction block numbers (SPATEX 13.204623 / 14.403841 / 13.460454; release twin 2.81 / 172.40 / 7.60; x10 gain 49 % / 10.08 deg; 2167 files; dITD 12.31 vs 13.79) equal the review outputs.'],
    final=dict(spatex='VERIFIED', phasecoder='VERIFIED'))
(A / 'VERDICT.json').write_text(json.dumps(V, indent=1, ensure_ascii=False) + '\n')
print(json.dumps(V['recheck_2026_11_30']['final']), [(f['id'], f['severity'], f['status'][:10]) for f in pc['findings']])
