"""Compare each recorded pipeline stage for the same AliMeeting audio in two environments."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--current', type=Path, default=root/'outputs/community-ali-cpu-probe')
parser.add_argument('--historical', type=Path, default=root/'outputs/community-september-2025-ali-cpu-probe')
parser.add_argument('--report', type=Path, default=base/'evidence/inputs/community-dependency-probe.json')
parser.add_argument('--source-control',action='store_true',help='Compare dated Git sources in one fixed dependency environment.')
parser.add_argument('--dataset',choices=('alimeeting','msdwild'),default='alimeeting')
args = parser.parse_args()
folders = [args.current, args.historical]
records = [json.loads((folder / 'recordings.json').read_text()) for folder in folders]
a, b = records
assert (a['audio'], a['raw_sha256']) == (b['audio'], b['raw_sha256'])
if args.source_control:
    assert a['python'] == b['python'] and a['versions'] == b['versions']
    assert set(a['source_files']) == set(b['source_files'])
    for name in a['source_files']:
        assert a['source_files'][name]['revision'] != b['source_files'][name]['revision']
else:
    assert a['python'] != b['python']
assert a['versions']['pyannote.audio'] == b['versions']['pyannote.audio'] == '4.0.0'
assert a['versions']['torch'] == b['versions']['torch'] and list(a['stages']) == list(b['stages'])
rows = []
for name in a['stages']:
    arrays = []
    for folder, run in zip(folders, records):
        with np.load(folder / (name + '.npz'), allow_pickle=False) as data:
            value = data['data']
        assert hashlib.sha256(value.tobytes()).hexdigest() == run['stages'][name]['sha256']
        arrays.append(value)
    left, right = arrays
    hashes = [r['stages'][name]['sha256'] for r in records]
    if left.shape != right.shape or left.dtype != right.dtype:
        rows.append(dict(stage=name, shapes=[list(x.shape) for x in arrays], dtypes=[str(x.dtype) for x in arrays],
                         raw_sha256=hashes, byte_identical=False, unequal_values=None,
                         differing_nan_positions=None, max_finite_absolute_difference=None))
        continue
    different = different_nans = 0
    max_finite = 0.
    for start in range(0, left.size, 1 << 18):
        x = left.reshape(-1)[start:start+(1 << 18)]
        y = right.reshape(-1)[start:start+(1 << 18)]
        x_nan, y_nan = np.isnan(x), np.isnan(y)
        different += int(((x != y) & ~(x_nan & y_nan)).sum())
        different_nans += int((x_nan != y_nan).sum())
        finite = np.isfinite(x) & np.isfinite(y)
        if finite.any():
            max_finite = max(max_finite, float(abs(x[finite].astype(float)-y[finite].astype(float)).max()))
    rows.append(dict(stage=name, shape=list(left.shape), dtype=str(left.dtype), raw_sha256=hashes,
                     byte_identical=hashes[0] == hashes[1], unequal_values=different,
                     differing_nan_positions=different_nans, max_finite_absolute_difference=max_finite))
rttms = []
for folder, run in zip(folders, records):
    data = (folder / (run['audio'] + '.rttm')).read_bytes()
    assert hashlib.sha256(data).hexdigest() == run['output_sha256']
    rttms.append(data)
report = dict(recording=a['audio'], audio_sha256=a['raw_sha256'],
              runtimes=[dict(python=r['python'], versions=r['versions']) for r in records], stages=rows,
              rttm_sha256=[r['output_sha256'] for r in records], rttm_byte_identical=rttms[0] == rttms[1])
if args.source_control:
    report['scope'] = 'Source revision control on one complete raw recording using the same installed dependencies.'
    report['source_files'] = [r['source_files'] for r in records]
primary = root / ('outputs/community-' + args.dataset)
roster = json.loads((primary / 'recordings.json').read_text())
assert len(roster) == len({r['uri'] for r in roster}) == {'alimeeting':20,'msdwild':490}[args.dataset]
entry = next(r for r in roster if r['uri'] == a['audio'])
assert entry['input_sha256'] == a['raw_sha256']
raw_primary = (primary / (a['audio'] + '.rttm')).read_bytes()
assert hashlib.sha256(raw_primary).hexdigest() == entry['output_sha256']
report['full_split_recording_rttm'] = dict(sha256=entry['output_sha256'], turns=len(raw_primary.splitlines()),
                                           matches_each_probe=[raw_primary == r for r in rttms])
args.report.write_text(json.dumps(report, indent=2) + '\n')
print([(r['stage'], r['unequal_values']) for r in rows], report['rttm_byte_identical'])
