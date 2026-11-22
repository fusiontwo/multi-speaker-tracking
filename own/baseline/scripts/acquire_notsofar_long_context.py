"""Read original 12.8 s validation crops from six held-out NOTSOFAR simulation shards."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from evaluation.io import digest
from scripts.acquire_notsofar_simulation_crops import INFO,REV,subset

OUT=Path('data_external/notsofar_long_context')


def main():
    OUT.mkdir(exist_ok=True)
    trees=[json.loads((INFO/f'notsofar_sim1000_tree_page{i}.json').read_text())['data'] for i in (1,2)]
    val=sorted([r for tree in trees for r in tree if r['path'].endswith('.tar') and Path(r['path']).parent.name=='val'],key=lambda r:r['path'])
    selected=val[3:9]
    if len(selected)!=6:raise ValueError('Expected six previously unused validation shards')
    pilot=json.loads(Path('data_external/notsofar_simulation_ranges/receipt.json').read_text())
    if {p['path'] for p in selected}&{r['shard'] for r in pilot['records']}:raise ValueError('Pilot shard reuse')
    spec=dict(revision=REV,selection='Original validation shard indices 3 to 8 (zero-based, sorted path). First scene in each and windows at 1/4 and 3/4 of the allowed start range. Hold model weights and original channel order fixed. Compare a common central 3 s region with context 3 or 12.8 s for learned TF masks and spatial covariances.',samples=204800,
        shards=[s['path'] for s in selected],reader_sha256=digest('scripts/acquire_notsofar_simulation_crops.py'),script_sha256=digest(__file__))
    lock=OUT/'protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=spec:raise ValueError('Frozen validation study changed')
    lock.write_text(json.dumps(spec,indent=2)+'\n')
    with ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(subset,shard,'val',OUT,samples=spec['samples']) for shard in selected]
        rows=[row for job in jobs for row in job.result()]
    if len(rows)!=12 or any(not row['within_quantization_bound'] for row in rows):raise ValueError('Incomplete original crop reconstruction')
    (OUT/'receipt.json').write_text(json.dumps(dict(records=rows,protocol_sha256=digest(lock)),indent=2)+'\n')


if __name__=='__main__':
    main()
