"""Compare the reviewer's unmodified abb1e53 re-run (installation B interpreter, exported tree) with the stored logits of
both scored runs, and with the equivalence record. Parses the release's printed test/preliminary_DER."""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/home/yereum/speech-official-XyMSS1')
BASE = Path('/home/yereum/proj/multi-speaker/own/baseline')
scratch, out = Path(sys.argv[1]), Path(sys.argv[2])
eq = json.loads((BASE / 'evidence/inputs/lseend-unmodified-release-equivalence-full.json').read_text())
res = {}
for split in ('test', 'dev'):
    run = scratch / 'unmod' / split
    preds = {p.stem: p for p in run.glob('outputs/data/*/preds/*.npy')}
    stored = {k: {r['uid']: r for r in json.loads((ROOT / 'outputs' / d / 'recordings.json').read_text())}
              for k, d in (('A', f'lseend-native-{split}'), ('B', f'lseend-native-independent-{split}'))}
    per = {}
    for uid in sorted(stored['A']):
        if uid not in preds:
            per[uid] = 'missing'
            continue
        h = hashlib.sha256(preds[uid].read_bytes()).hexdigest()
        d = {k: h == stored[k][uid]['native_npy_sha256'] for k in stored}
        d['equivalence_record'] = h == eq['splits'][split]['per_recording'][uid]['sha256']
        if not all(d.values()):
            a = np.load(ROOT / 'outputs' / f'lseend-native-{split}' / stored['A'][uid]['native_npy'])
            b = np.load(preds[uid])
            d['max_abs'] = float(np.abs(a - b).max()) if a.shape == b.shape else f'shape {a.shape} vs {b.shape}'
        per[uid] = d
    log = (run / 'run.log').read_text(errors='replace')
    m = re.search(r"'test/preliminary_DER': (?:tensor\()?([0-9.eE+-]+)", log)
    rss = re.search(r'Maximum resident set size \(kbytes\): (\d+)', log)
    ex = re.search(r'Exit status: (\d+)', log)
    res[split] = dict(recordings=len(per), extra=sorted(set(preds) - set(stored['A'])),
                      all_bit_identical_to_A=all(isinstance(v, dict) and v['A'] for v in per.values()),
                      all_bit_identical_to_B=all(isinstance(v, dict) and v['B'] for v in per.values()),
                      all_equal_equivalence_record=all(isinstance(v, dict) and v['equivalence_record'] for v in per.values()),
                      printed_preliminary_DER=m.group(1) if m else None,
                      equivalence_record_printed=eq['splits'][split]['printed_test_preliminary_DER'],
                      device_line=next((line for line in log.splitlines() if line.startswith('GPU available')), None),
                      checkpoint_load_line=next((line for line in log.splitlines() if line.startswith('Load from checkpoint')), None),
                      max_rss_kb=int(rss.group(1)) if rss else None, exit_status=int(ex.group(1)) if ex else None,
                      per_recording=per)
(out / 'unmodified_rerun_compare.json').write_text(json.dumps(res, indent=1) + '\n')
print(json.dumps({s: {k: v for k, v in r.items() if k != 'per_recording'} for s, r in res.items()}, indent=1))
