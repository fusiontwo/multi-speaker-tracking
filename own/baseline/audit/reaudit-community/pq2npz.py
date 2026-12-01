"""Convert the authors' calibration parquet (posteriors + reference frame targets) into per-file npz (dv env, pyarrow)."""
import sys, json
import numpy as np
import pyarrow.parquet as pq
src, out, cols_out = sys.argv[1], sys.argv[2], [c for c in sys.argv[3].split(',') if c]
f = pq.ParquetFile(src)
names = f.schema_arrow.names
uri = f.read(columns=['uri']).column('uri').to_numpy(zero_copy_only=False)
# contiguous blocks per uri
change = np.flatnonzero(uri[1:] != uri[:-1]) + 1
starts = np.r_[0, change]; ends = np.r_[change, len(uri)]
blocks = [(str(uri[s]), int(s), int(e)) for s, e in zip(starts, ends)]
assert len({b[0] for b in blocks}) == len(blocks), 'uri not contiguous'
data = {}
for c in ['uem'] + cols_out + [n for n in names if n.startswith('ref_')]:
    a = f.read(columns=[c]).column(c).to_numpy(zero_copy_only=False)
    if c.startswith('ref_'):
        a = np.where(np.isnan(a), -1, a).astype(np.int8)
    elif c == 'uem':
        a = a.astype(np.int8)
    else:
        a = a.astype(np.float32)
    data[c] = a
for u, s, e in blocks:
    np.savez_compressed(f'{out}/{u}.npz', **{k: v[s:e] for k, v in data.items()})
json.dump(dict(source=src, rows=len(uri), files=[b[0] for b in blocks], rows_per_file={b[0]: b[2]-b[1] for b in blocks}), open(f'{out}/index.json', 'w'), indent=1)
print(len(blocks), len(uri))
