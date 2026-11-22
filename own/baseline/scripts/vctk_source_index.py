"""Acquire the official ZIP directory and its transcript members with ZIP CRC validation."""
import gzip
import io
import json
from pathlib import Path
import zipfile
import requests
from scripts.fetch_locata import RangeReader
from evaluation.io import digest

URL='https://datashare.ed.ac.uk/server/api/core/bitstreams/535f4286-e54c-4038-838c-a02285e32cb2/content'
SIZE=11747302977
ROOT=Path('data_external/vctk_reference_index')


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    r=RangeReader(URL,SIZE)
    with zipfile.ZipFile(r) as z:
        print('Official ZIP directory',len(z.infolist()),flush=True)
        info={f.filename:f for f in z.infolist()}
        txt=[f for f in info.values() if 'txt' in Path(f.filename).parts and f.filename.endswith('.txt')]
        if len(txt)<40000:raise ValueError(f'Incomplete official transcript directory ({len(txt)}). Entries: {list(info)[:8]}')
        order=sorted(txt,key=lambda f:f.header_offset)
        groups=[]
        for f in order:
            end=f.header_offset+len(f.filename.encode())+f.compress_size+256
            if not groups or f.header_offset-groups[-1][1]>65536 or end-groups[-1][0]>8*1024**2:
                groups.append([f.header_offset,end,[f.filename]])
            else:
                groups[-1][1]=end;groups[-1][2].append(f.filename)
        print('transcripts',len(txt),'groups',len(groups),'range bytes',sum(b-a for a,b,_ in groups),flush=True)
        records={}
        for a,b,names in groups:
            r.preload(a,b)
            for name in names:
                records[Path(name).stem]=z.read(name).decode('utf-8',errors='strict').strip()
        (ROOT/'transcripts.json.gz').write_bytes(gzip.compress(json.dumps(records,ensure_ascii=False).encode(),mtime=0))
        members={name:[f.header_offset,f.compress_size,f.file_size,f.CRC] for name,f in info.items() if name.endswith('.flac')}
        (ROOT/'flac_members.json.gz').write_bytes(gzip.compress(json.dumps(members).encode(),mtime=0))
    (ROOT/'receipt.json').write_text(json.dumps(dict(url=URL,size=SIZE,official_doi='10.7488/ds/2645',
        transcript_count=len(records),flac_members=len(members),zip_members_verified_by_crc=len(records),
        transcript_sha256=digest(ROOT/'transcripts.json.gz'),index_sha256=digest(ROOT/'flac_members.json.gz'),
        ranges=[(a,b) for a,b,_ in groups],whole_archive_sha256_verified=False),indent=2))
    print('Acquired official transcript index',flush=True)


if __name__=='__main__':
    main()
