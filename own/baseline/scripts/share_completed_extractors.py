"""Share identical derived read-only Kaldi networks across completed LibriCSS runs."""
from pathlib import Path
import json
import os

from evaluation.io import digest
from scripts.serial_experiments import save


def main():
    root=Path('results/metrics')
    files=[]
    for split,count in [('dev',6),('test',54)]:
        runs=root/('espnet_libricss_sc_'+split)
        for i in range(count):
            where=runs/f'{i:03d}'
            meta=json.loads((where/'metadata.json').read_text())
            if meta['status']!='completed' or not (where/'prediction.rttm').is_file():
                raise ValueError('Incomplete SC run')
            path=where/'extract.raw'
            if path.is_symlink() or not path.is_file():raise ValueError('Expected a regular generated network')
            files.append(path)
    hashes={str(p):digest(p) for p in files}
    if len(set(hashes.values()))!=1:raise ValueError('Derived extractors differ')
    anchor=files[0];size=anchor.stat().st_size;before=len({p.stat().st_ino for p in files})
    for p in files[1:]:
        if p.samefile(anchor):continue
        pending=p.with_name('extract.shared.pending')
        if not pending.exists():os.link(anchor,pending)
        if not pending.samefile(anchor) or digest(p)!=hashes[str(p)]:raise ValueError('Concurrent modification')
        pending.replace(p)
    if {str(p):digest(p) for p in files}!=hashes:raise ValueError('Content changed')
    save(Path('results/logs/host_incident_20261122/shared_extractors.json'),dict(
        files=hashes,bytes_per_network=size,distinct_inodes_before=before,distinct_inodes_after=len({p.stat().st_ino for p in files}),
        scope='Generated nnet3-copy output only, all 60 completed SC runs. The original rerun entry point requires a new empty output directory. Entire file SHA256 checked before and after replacement.'))


if __name__=='__main__':main()
