"""Retain the SHA-verified downloaded speech in both user-owned volatile storage tiers."""
import argparse
import os
from pathlib import Path
import shutil

from evaluation.io import digest,read_jsonl,write_jsonl

PRIMARY=Path('/dev/shm/multispeaker_librispeech460')
ARCHIVE=Path('data_external/spatialnet_original/librispeech_100_files.jsonl')
RECEIPT=Path('results/logs/spatialnet_full_source_workflow/volatile_placement.jsonl')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserve-mib", type=int, default=1536)
    parser.add_argument("--target-mib", type=int, default=1536)
    args = parser.parse_args()
    if args.reserve_mib < 512 or args.target_mib <= 0:
        parser.error("A positive cache target and at least 512 MiB of session space are required")
    secondary=Path(os.environ['XDG_RUNTIME_DIR'])/'multispeaker_librispeech460'
    secondary.mkdir(exist_ok=True)
    entries=[]
    size=0
    for item in read_jsonl(ARCHIVE):
        p=Path(item['physical_path'])
        if p.suffix!='.flac' or not p.is_relative_to(PRIMARY):continue
        dest=secondary/p.relative_to(PRIMARY)
        if shutil.disk_usage(secondary).free < item['bytes']+args.reserve_mib*1024**2 and not dest.exists():break
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            temp=dest.with_suffix('.partial')
            shutil.copyfile(p,temp)
            if digest(temp)!=item['sha256']:raise IOError('Copy differs from source inventory')
            temp.replace(dest)
        if digest(dest)!=item['sha256'] or digest(p)!=item['sha256']:raise IOError('Source integrity check failed')
        if not p.is_symlink():
            link=p.with_suffix('.secondary');link.symlink_to(dest);link.replace(p)
        entries.append(dict(original=p.as_posix(),cache=dest.as_posix(),sha256=item['sha256'],bytes=item['bytes']))
        size+=item['bytes']
        if size>=args.target_mib*1024**2:break
    write_jsonl(RECEIPT,entries)
    print(len(entries),size,'original bytes accessible through the same inventory paths',flush=True)


if __name__=='__main__':
    main()
