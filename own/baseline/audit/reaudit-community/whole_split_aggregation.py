"""Compare global and equal-recording aggregation on two saved 490-recording in-memory reports."""
import csv
import hashlib
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
INPUTS = BASE / 'evidence/inputs'

def recompute(run):
    folder = BASE / '.artifacts/outputs' / run
    score = json.loads((folder / 'score.json').read_bytes())
    path = folder / score['official_csv']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == score['csv_sha256']
    with path.open() as f:
        rows = [r for r in csv.reader(f) if r[0].isdigit()]
    registered = json.loads((INPUTS/'msdwild-reference-releases.json').read_bytes())
    assert len(rows) == len({r[0] for r in rows}) == 490
    assert {r[0] for r in rows} == {r['uid'] for r in registered['rows']}
    sec = {key:math.fsum(float(r[i]) for r in rows)
           for key,i in [('reference',2), ('false_alarm',5), ('miss',7), ('confusion',9)]}
    errors = sum(sec[k] for k in ('false_alarm','miss','confusion'))
    macro = math.fsum(float(r[1]) for r in rows) / len(rows)
    micro = 100 * errors / sec['reference']
    assert math.isclose(micro,score['DER_percent'],abs_tol=1e-9)
    return dict(recordings=len(rows), seconds=sec, micro_DER=micro, macro_DER=macro,
                macro_minus_paper_pp=macro-22.8, official_csv_sha256=score['csv_sha256'])

if __name__ == '__main__':
    runs = ['community-benchmark-msdwild','community-benchmark-independent-msdwild']
    print(json.dumps({r:recompute(r) for r in runs}, indent=2))
