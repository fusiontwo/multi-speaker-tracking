"""Compare the 8-process and one-process simulation outputs of launcher_sim_trainer.py.

    python3 launcher_sim_compare.py OUTDIR N [N ...]
For each N: single-process pairs are the natural ones ((0,1), (2,3), ..., [N-1] alone if N is odd). Reports, for the items the
release's metric code keeps (first occurrence of the gathered predictions), every item whose partner or padded width differs
from the one-process batch, whether the kept order equals 0..N-1, how many duplicates the truncation/first-occurrence removed,
and the per-rank batch lists of the last step.
"""
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
report = {}
for n in map(int, sys.argv[2:]):
    d = json.loads((out/f'ddp8-{n}.json').read_bytes())
    ranks = [json.loads((out/f'ddp8-{n}.json.rank{r}.json').read_bytes()) for r in range(8)]
    single = {}
    for b in range(0, n, 2):
        items = list(range(b, min(b+2, n)))
        for i in items:
            single[i] = [j for j in items if j != i][0] if len(items) > 1 else -1
    kept = d['kept']
    order_ok = [r[0] for r in kept] == list(range(n))
    diff = [dict(item=r[0], partner_8=r[1], partner_1=single[r[0]]) for r in kept if r[1] != single[r[0]]]
    last_step = [rk['batches'][-1] for rk in ranks]
    report[n] = dict(n=n, parity='odd' if n % 2 else 'even', gathered=d['n_gathered'], kept=len(kept),
                     kept_order_is_natural=order_ok, dropped_by_first_occurrence=len(d['dropped_duplicates']),
                     truncated_by_gather_for_metrics=8*len(ranks[0]['batches'])*2 - d['n_gathered'],
                     items_with_other_partner_than_one_process=diff, last_step_batches_per_rank=last_step,
                     steps_per_rank=[len(rk['batches']) for rk in ranks], view=ranks[0]['view'],
                     versions=dict(transformers=d['transformers'], accelerate=d['accelerate'], torch=d['torch'], python=d['python']))
    print(n, report[n]['parity'], 'kept', len(kept), 'natural order', order_ok, 'differing partners', diff,
          'dropped dup', len(d['dropped_duplicates']), 'truncated', report[n]['truncated_by_gather_for_metrics'],
          'last step', last_step)
(out/'compare.json').write_text(json.dumps(report, indent=1)+'\n')
