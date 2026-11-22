"""Inspect the original local Wolf game archives for released reference segmentations."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
from evaluation.io import digest

BASE=Path('/home/yereum/proj/multi-speaker/wolf-dataset')
OUT=Path('results/metrics/wolf_archive_annotations')
MEDIA={'.wav','.avi','.mpg','.mp4','.rm','.mpeg','.smil'}


def inspect(file):
    path=OUT/(file.name+'.json')
    metadata=file.stat()
    if path.exists():
        value=json.loads(path.read_text())
        if (value['source_bytes'],value['mtime_ns'])==(metadata.st_size,metadata.st_mtime_ns):return value
    members=[];candidates=[]
    with gzip.open(file,'rb') as gz:
        with tarfile.open(fileobj=gz,mode='r|',bufsize=1024*1024) as archive:
            for m in archive:
                if not m.isfile():continue
                entry=dict(name=m.name,bytes=m.size);members.append(entry)
                if Path(m.name).suffix.lower() not in MEDIA:
                    entry['possible_annotation']=True
                    if m.size<16*1024**2:
                        payload=archive.extractfile(m).read()
                        if len(payload)!=m.size:raise ValueError('Truncated candidate')
                        entry['sha256']=hashlib.sha256(payload).hexdigest()
                    candidates.append(entry)
        while gz.read(1024**2):pass
    result=dict(archive=str(file),source_bytes=metadata.st_size,mtime_ns=metadata.st_mtime_ns,
        gzip_crc_valid=True,members=members,candidates=candidates)
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(file.name,len(members),len(candidates),flush=True)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    files=sorted(BASE.glob('wolf_*.tar.gz'))
    if len(files)!=14:raise ValueError('Expected 14 local original game archives')
    with ThreadPoolExecutor(4) as pool:verified=list(pool.map(inspect,files))
    summary=dict(archives=len(verified),regular_members=sum(len(x['members']) for x in verified),
        non_media_candidates=[dict(archive=x['archive'],**m) for x in verified for m in x['candidates']],
        compressed_bytes=sum(x['source_bytes'] for x in verified),receipts={f.name:digest(OUT/(f.name+'.json')) for f in files},
        paper='https://publications.idiap.ch/publications/show/1914',release='https://zenodo.org/records/4633635',
        limits='The paper reports one manually segmented minute for an eight-player game. This audit enumerates all local archive members. Filename screening alone cannot certify the content or reference clock of a potential annotation. The publisher distribution requires authorized access.')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    main()
