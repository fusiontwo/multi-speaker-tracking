"""Locate count errors in the full AliMeeting headset run relative to the shortest input."""
from collections import defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
manifest = json.loads((root / 'data/nemotron-eval/ali-mhm.json').read_text())
run = root / 'outputs/nemo-ali-near-30.4'
official_counts = json.loads((base / 'evidence/inputs/nemo-speaker-counting.json').read_text())[run.name]
expected = {r['uid']: r for r in official_counts['recordings']}


def intervals(path):
    tracks = defaultdict(list)
    for line in path.read_text().splitlines():
        f = line.split()
        start = Decimal(f[3])
        tracks[f[7]].append((start, start + Decimal(f[4])))
    return tracks


rows = []
for item in manifest:
    uid = item['session']
    source = Path(item['ref'])
    output = run / 'rttm' / (uid + '.rttm')
    assert hashlib.sha256(source.read_bytes()).hexdigest() == item['reference_sha256']
    assert hashlib.sha256(output.read_bytes()).hexdigest() == expected[uid]['raw_hyp_sha256']
    ref, hyp = intervals(source), intervals(output)
    assert (len(ref), len(hyp)) == (expected[uid]['reference'], expected[uid]['prediction'])
    tail_start = min(h['frames'] for h in item['headsets']) / 16000
    row = dict(uid=uid, reference_speakers=len(ref), output_speakers=len(hyp),
               shortest_headset_sec=tail_start, padded_tail_sec=item['tail_zero_pad_samples']/16000,
               raw_hyp_sha256=expected[uid]['raw_hyp_sha256'], reference_sha256=item['reference_sha256'])
    if len(hyp) > len(ref):
        matrix = np.asarray([[sum(max(0, min(b, d) - max(a, c)) for a, b in r for c, d in h)
                              for h in hyp.values()] for r in ref.values()], dtype=float)
        _, chosen = linear_sum_assignment(matrix, maximize=True)
        row['unassigned_hypothesis'] = {
            name: [[float(start), float(end)] for start, end in turns]
            for index, (name, turns) in enumerate(hyp.items()) if index not in chosen
        }
    rows.append(row)
assert len(rows) == len(expected) == 20
report = dict(run=run.name, SCA_percent=official_counts['released_function_SCA_percent'],
              speaker_count_MAE=official_counts['released_function_MAE'], rows=rows)
(base / 'evidence/inputs/nemo-ali-near-count-timing.json').write_text(json.dumps(report, indent=2) + '\n')
