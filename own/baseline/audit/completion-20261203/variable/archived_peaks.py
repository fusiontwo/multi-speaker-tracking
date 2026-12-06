"""Join frozen scene scores to the existing one-percent CPU GCC-PHAT peak counts."""
import csv
import hashlib
import json
import os
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / 'spatex-ditd-followup'
SUBSETS = {'9ch_unmatch': 36, '10ch_unmatch': 45}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def bins(field, pairs):
    value = Fraction(field) * pairs / 125
    n = round(value)
    if abs(value - n) > Fraction(1, 1000):
        raise ValueError('Stored floating result is off the integer GCC-PHAT lag grid')
    return n


def main():
    signed = {name: sha for sha, name in (s.split() for s in (SOURCE/'SHA256SUMS').read_text().splitlines())}
    table = SOURCE/'scenes.csv'
    assert digest(table) == signed[table.name] == '0ce35253adb8e1b9179ad5102f93ce5b7600fcda427ed8130e66f6c69b5eb08a'
    seen = {s: set() for s in SUBSETS}
    cells = {}
    with table.open() as stream:
        for row in csv.DictReader(stream):
            s = row['subset']
            if s not in seen:
                continue
            uid = row['scene']
            assert uid not in seen[s]
            seen[s].add(uid)
            pairs = int(row['pairs'])
            cpu = int(row['steps'])
            amp = bins(row['local_A_us'], pairs)
            assert pairs == SUBSETS[s] and amp == bins(row['local_B_us'], pairs)
            assert cpu == int(row['release_steps']) == bins(row['ditd_us'], pairs)
            assert int(row['pred_lag_disagreements']) == int(row['ref_lag_disagreements']) == 0
            for marker in ('pred_near', 'ref_near'):
                count = int(row[marker])
                assert 0 <= count <= pairs
                key = (s, marker, 'any' if count else 'none')
                cell = cells.setdefault(key, dict(scenes=0, changed=0, greater=0, lower=0, near_pairs=0, signed_steps=0))
                cell['scenes'] += 1
                cell['changed'] += amp != cpu
                cell['greater'] += amp > cpu
                cell['lower'] += amp < cpu
                cell['near_pairs'] += count
                cell['signed_steps'] += amp - cpu
    assert all(ids == {f'{i:06d}' for i in range(500)} for ids in seen.values())
    assert len(cells) == 8
    for (s, marker, band), cell in cells.items():
        cell['fraction_changed'] = str(Fraction(cell['changed'], cell['scenes']))
        cell['contribution_to_pooled_us'] = str(Fraction(125 * cell['signed_steps'], SUBSETS[s] * 1000))
    pooled = {}
    for marker in ('pred_near', 'ref_near'):
        pooled[marker] = {}
        for band in ('none', 'any'):
            parts = [cells[s, marker, band] for s in SUBSETS]
            pooled[marker][band] = {k: sum(p[k] for p in parts) for k in ('changed','scenes','greater','lower')}
            pooled[marker][band]['contribution_to_pooled_us'] = str(sum(Fraction(p['contribution_to_pooled_us']) for p in parts))
    changed = sum(p['changed'] for p in pooled['pred_near'].values())
    total = sum(Fraction(p['contribution_to_pooled_us']) for p in pooled['pred_near'].values())
    assert changed == 263 and total == sum(Fraction(p['contribution_to_pooled_us']) for p in pooled['ref_near'].values())
    out = dict(source_sha256=signed[table.name], registration_sha256=digest(HERE/'archived-peak-registration.md'),
               definition='CPU peak gap strictly below one percent of absolute winning peak, any microphone pair in scene',
               cells=[dict(subset=s, marker=marker, band=band, **v) for (s, marker, band),v in sorted(cells.items())],
               pooled=pooled, amp_minus_cpu_us_exact=str(total), amp_minus_cpu_us=float(total),
               scope='Archived scene summary; AMP pair identities, crossed device/precision effects and author waveforms unavailable here.')
    dest = HERE/'archived-peaks.json'
    temp = dest.with_suffix('.tmp')
    temp.write_text(json.dumps(out,indent=1)+'\n')
    os.replace(temp, dest)
    print(json.dumps(pooled), str(total))


if __name__ == '__main__':
    main()
