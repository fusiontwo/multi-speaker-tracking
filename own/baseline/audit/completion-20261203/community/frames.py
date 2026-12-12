"""Split public frame rows by URI in bounded memory, preserving published row order."""
from pathlib import Path
import json
import numpy as np
import pyarrow.parquet as pq

base = Path(__file__).resolve().parents[3]/'.artifacts/outputs/community-published-msdwild-20261203'
file = next((base/'sources').glob('*.parquet'))
parquet = pq.ParquetFile(file)
columns = [n for n in parquet.schema_arrow.names if n == 'uem' or n.startswith(('ref_', 'out_'))]
saved = {}
buffers = {}
last = None

def flush():
    if last is None:
        return
    assert last not in saved and Path(last).name == last
    data = {k:np.concatenate(v) for k,v in buffers.items()}
    assert len(data['uem']) % 293 == 0
    path = base/'frames'/(last+'.npz')
    np.savez(path, **data)
    saved[last] = len(data['uem'])
    buffers.clear()

for batch in parquet.iter_batches(batch_size=65536, columns=['uri',*columns], use_threads=False):
    uris = batch.column('uri').to_numpy(zero_copy_only=False)
    breaks = np.r_[0,np.flatnonzero(uris[:-1] != uris[1:])+1,len(uris)]
    arrays = {}
    for name in columns:
        a = batch.column(name).to_numpy(zero_copy_only=False)
        if name.startswith('ref_'):
            a = np.where(np.isnan(a),-1,a).astype(np.int8)
        arrays[name] = a
    for left,right in zip(breaks[:-1],breaks[1:]):
        uri = str(uris[left])
        if uri != last:
            flush()
            last = uri
        for key,a in arrays.items():
            buffers.setdefault(key,[]).append(a[left:right].copy())
flush()
assert sum(saved.values()) == parquet.metadata.num_rows
(base/'frames'/'index.json').write_text(json.dumps(saved,indent=1)+'\n')
print(len(saved),sum(saved.values()),columns)
