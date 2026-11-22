"""Acquire pinned 12.8 s training contexts for supervised joint NSD/MC, with per-shard recovery."""
import json
from pathlib import Path
from evaluation.io import digest
from scripts.acquire_notsofar_simulation_crops import INFO, REV, subset
from scripts.serial_experiments import save

OUT=Path('data_external/mca_joint_context')
VAL=Path('data_external/notsofar_long_context/receipt.json')


def main():
    OUT.mkdir(exist_ok=True)
    trees=[json.loads((INFO/f'notsofar_sim1000_tree_page{i}.json').read_text())['data'] for i in (1,2)]
    shards=sorted([r for t in trees for r in t if r['path'].endswith('.tar') and Path(r['path']).parent.name=='train'],key=lambda r:r['path'])[3:9]
    if len(shards)!=6:raise ValueError('Different native simulation inventory')
    rows=[]
    for item in shards:
        name=OUT/(Path(item['path']).stem+'.json')
        if not name.exists():
            obtained=subset(item,'train',OUT,samples=204800)
            save(name,dict(shard=item['path'],revision=REV,rows=obtained))
        record=json.loads(name.read_text())
        if record['shard']!=item['path'] or record['revision']!=REV:raise ValueError('Changed split or revision')
        rows.extend(record['rows'])
    val=json.loads(VAL.read_text())['records']
    if set(r['source'] for r in rows)&set(r['source'] for r in val):raise ValueError('Train and validation overlap')
    for r in rows+val:
        if r['frames']!=204800 or not r['within_quantization_bound'] or digest(r['arrays'])!=r['arrays_sha256']:
            raise ValueError('Corrupt native crop')
    save(OUT/'receipt.json',dict(revision=REV,selection='First scene from official train and validation shards 3 through 8, two 12.8 s contexts each, at quarter and three-quarter offsets.',records=rows+val,validation_sha256=digest(VAL),source_sha256=digest(__file__)))


if __name__=='__main__':
    main()
