"""Verify the complete local 460-hour source inventory independent of the training reader."""
import hashlib
import json
from pathlib import Path
import time
from evaluation.io import digest
from scripts.acquire_librispeech460_local import EXPECTED, ROOT


def main():
    master=json.loads((ROOT/'librispeech_inventory.json').read_text())
    reports=[]
    for subset,(expected_md5,total) in EXPECTED.items():
        tic=time.perf_counter()
        prefix=ROOT/f'librispeech_{subset}_local.json'
        rec=json.loads(prefix.read_text())
        if rec['md5']!=expected_md5 or rec['flac_files']!=total:raise ValueError('Original archive did not validate')
        index=Path(rec['file_inventory'])
        manifest={r['id'] for r in master['rows'] if r['subset']==f'train-clean-{subset}'}
        seen=set();size=0;volatile=0;fingerprint=hashlib.sha256()
        with index.open() as f:
            for line in f:
                r=json.loads(line);p=Path(r['path'])
                if p.suffix!='.flac':continue
                if p.stem in seen or p.stem not in manifest or p.stat().st_size!=r['bytes'] or digest(p)!=r['sha256']:
                    raise ValueError(f'Original source file differs: {p}')
                seen.add(p.stem);size+=r['bytes'];volatile+=str(p.resolve()).startswith(('/dev/shm/','/run/user/'))
                fingerprint.update((p.stem+' '+r['sha256']+'\n').encode())
        if seen!=manifest or len(seen)!=total:raise ValueError('Incomplete local original speech')
        reports.append(dict(subset=subset,files=len(seen),volatile_files=volatile,flac_bytes=size,
            local_file_fingerprint=fingerprint.hexdigest(),receipt_sha256=digest(prefix),manifest_sha256=digest(index),
            archive_md5=rec['md5'],archive_sha256=rec['sha256'],seconds=time.perf_counter()-tic))
        print(subset,len(seen),'original audio hashes checked',flush=True)
    out=Path('results/logs/spatialnet_complete_source_integrity.json')
    temp=out.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(subsets=reports,files=sum(r['files'] for r in reports),validator_sha256=digest(__file__)),indent=2)+'\n')
    temp.replace(out)


if __name__=='__main__':main()
