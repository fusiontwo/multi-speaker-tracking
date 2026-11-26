"""Obtain complete reference impulse responses from the start of the publisher's RIR archive."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import time
import zlib

import requests

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
folder = root/'data/sms-wsj-room-release'
record = 'https://zenodo.org/api/records/3517889'
part = 'sms_wsj.tar.gz.partaa'
size = 2**21


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def get_prefix(destination):
    if destination.is_file():
        assert destination.stat().st_size == size
        return destination.read_bytes()
    url = f'https://zenodo.org/records/3517889/files/{part}'
    for attempt in range(4):
        try:
            with requests.get(url,headers={'Range':f'bytes=0-{size-1}','Accept-Encoding':'identity'},
                              stream=True, timeout=(20,90)) as response:
                response.raise_for_status()
                assert response.status_code == 206 and response.headers['Content-Range'] == f'bytes 0-{size-1}/10737418240'
                sample = response.raw.read(size+1)
                if len(sample) != size:
                    raise IOError('Incomplete publisher archive range')
            pending=destination.with_suffix('.pending')
            pending.write_bytes(sample)
            pending.replace(destination)
            return sample
        except (requests.RequestException,OSError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def main():
    folder.mkdir(exist_ok=True)
    info = folder/'zenodo.json'
    if not info.is_file():
        response = requests.get(record, timeout=(20,60))
        response.raise_for_status()
        payload=response.json()
        assert str(payload['id']) == '3517889'
        info.write_bytes(response.content)
    member, = [r for r in json.loads(info.read_bytes())['files'] if r['key'] == part]
    assert member['checksum'] == 'md5:1174168b15023db578cfb38e02d80db7' and member['size'] == 10737418240
    prefix = get_prefix(folder/'archive-first-2097152.bin')
    decoded = zlib.decompressobj(31).decompress(prefix)
    with tarfile.open(fileobj=io.BytesIO(decoded),mode='r:') as tar:
        entries={}
        for item in tar:
            if item.isdir():
                continue
            expected = {f'./cv_dev93/459/h_{s}.wav' for s in range(4)}
            assert item.name in expected and item.name not in entries and item.size==393336
            content=tar.extractfile(item).read()
            assert len(content)==item.size
            path=folder/Path(item.name).name
            if path.exists():
                assert path.read_bytes()==content
            else:
                path.write_bytes(content)
            entries[item.name]=dict(bytes=len(content),sha256=sha(content))
            if len(entries)==4:
                break
    assert len(entries)==4
    out=dict(record_url=record,doi='10.5281/zenodo.3517889',part=part,part_bytes=member['size'],
             published_part_checksum=member['checksum'],downloaded_bytes=size,prefix_sha256=sha(prefix),
             scope='One validation room, four source positions. The whole archive part was not downloaded.',
             files=entries)
    (base/'evidence/inputs/arraydps-sms-room-publisher.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['doi'],len(entries),sum(r['bytes'] for r in entries.values()),flush=True)


if __name__ == '__main__':
    main()
