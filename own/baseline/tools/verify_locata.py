"""Recover the LOCATA NAO subset from Zenodo or verify a local original against its ZIP directory."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zlib
from remotezip import RemoteZip

parser=argparse.ArgumentParser()
parser.add_argument('out',type=Path)
parser.add_argument('--local',type=Path)
args=parser.parse_args()
rows=[]
for split in ('dev','eval'):
    url=f'https://zenodo.org/records/3630471/files/{split}.zip'
    with RemoteZip(url,initial_buffer_size=4<<20,support_suffix_range=False,timeout=60) as archive:
        for entry in archive.infolist():
            parts=Path(entry.filename).parts
            if entry.is_dir() or 'benchmark2' not in parts or not {'task1','task2'}.intersection(parts) or '__MACOSX' in parts:
                continue
            task=next(i for i,k in enumerate(parts) if k in ('task1','task2'))
            rel=Path(split,*parts[task:])
            if any(k in ('..','.') for k in rel.parts) or len(rel.parts)!=5 or rel.parts[-2]!='benchmark2':continue
            out=args.out/rel
            out.parent.mkdir(exist_ok=True,parents=True)
            if not out.exists():
                if args.local:out.symlink_to((args.local/rel).resolve(strict=True))
                else:
                    with archive.open(entry) as src,out.open('xb') as f:
                        shutil.copyfileobj(src,f)
            size=0
            crc=0
            h=hashlib.sha256()
            with out.open('rb') as f:
                for block in iter(lambda:f.read(1<<20),b''):
                    size+=len(block)
                    crc=zlib.crc32(block,crc)
                    h.update(block)
            if size!=entry.file_size or crc!=entry.CRC:
                raise ValueError(f'LOCATA mismatch at {rel}')
            rows.append(dict(file=str(rel),bytes=size,crc32=f'{crc:08x}',sha256=h.hexdigest()))
assert len(rows)==424 and len({r['file'] for r in rows})==424
(args.out/'manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
print(len(rows),'official members verified')
