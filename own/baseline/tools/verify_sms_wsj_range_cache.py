"""Measure compressed requests and check exact filter recovery across a split archive and restart."""
from collections import Counter
import gzip
import io
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

import stream_sms_wsj_test_rirs as scanner


def main():
    sys.path.insert(0,str(scanner.root/'env/sms-wsj-archive-py313'))
    import indexed_gzip
    assert indexed_gzip.__version__=='1.10.3'
    evidence=scanner.base/'evidence/inputs'
    release=scanner.read(evidence/'arraydps-sms-room-publisher.json')
    waves=[(scanner.reference/f'h_{i}.wav').read_bytes() for i in range(4)]
    digests=[scanner.sha(w) for w in waves]
    assert digests==[release['files'][f'./cv_dev93/459/h_{i}.wav']['sha256'] for i in range(4)]
    archive=io.BytesIO()
    with gzip.GzipFile(fileobj=archive,mode='wb',compresslevel=1,mtime=0) as stream:
        with tarfile.open(fileobj=stream,mode='w|') as tar:
            for i in range(256):
                member=tarfile.TarInfo(f'./cv_dev93/{i//4}/h_{i%4}.wav')
                member.size=len(waves[i%4])
                tar.addfile(member,io.BytesIO(waves[i%4]))
    data=archive.getvalue()
    cut=(47<<20)+503
    parts={'fixture-aa':memoryview(data)[:cut],'fixture-ab':memoryview(data)[cut:]}
    files=[dict(size=len(blob),links={'self':name}) for name,blob in parts.items()]

    def test(capacity,restart):
        calls=Counter()
        def fetch(url,size,start,end):
            assert len(parts[url])==size and 0<=start<=end<size
            calls[url,start,end]+=1
            return bytes(parts[url][start:end+1])
        def opened():
            raw=scanner.ArchiveParts(files,data[:2<<20],cache_blocks=capacity)
            return indexed_gzip.IndexedGzipFile(fileobj=io.BufferedReader(raw,buffer_size=1<<20),
                    spacing=16<<20,readbuf_size=1<<20,buffer_size=1<<20,drop_handles=False)
        n=0
        offset=0
        filters=[]
        with TemporaryDirectory() as temp,patch.object(scanner,'fetch_range',fetch):
            index=str(Path(temp)/'first.gzidx')
            for phase in range(2 if restart else 1):
                with opened() as source:
                    if phase:
                        source.import_index(filename=index)
                        source.seek(offset)
                    with tarfile.open(fileobj=source,mode='r:') as tar:
                        for member in tar:
                            assert member.name==f'./cv_dev93/{n//4}/h_{n%4}.wav' and member.size==len(waves[n%4])
                            # Skip and extract exactly as the scanner does when only selected rooms belong to the target set.
                            if n//4 in (0,31,63):
                                digest=scanner.sha(tar.extractfile(member).read())
                                assert digest==digests[n%4]
                                filters.append([member.name,digest])
                            n+=1
                            if restart and phase==0 and n==64:
                                source.export_index(filename=index)
                                offset=tar.offset
                                break
        assert n==256 and len(filters)==12
        return dict(members=n,filters=filters,requests=sum(calls.values()),distinct_ranges=len(calls),
                    max_requests_for_one_range=max(calls.values()),
                    remote_bytes=sum((end-start+1)*count for (_,start,end),count in calls.items()),
                    restart_after_member=64 if restart else None)
    old=test(1,False)
    new=test(8,False)
    resumed=test(8,True)
    assert old['filters']==new['filters']==resumed['filters'] and old['remote_bytes']>10*new['remote_bytes']
    assert new['requests']==new['distinct_ranges'] and new['remote_bytes']==len(data)-(2<<20)
    record=dict(publisher_sha256=digests,compressed_fixture_sha256=scanner.sha(data),compressed_bytes=len(data),
                cut_bytes=cut,library=indexed_gzip.__version__,single_block=old,eight_blocks=new,
                eight_blocks_restart=resumed,scope='Two local transport parts made from four publisher validation filters. Transfer behavior and restart only.')
    (evidence/'arraydps-sms-range-cache-control.json').write_text(json.dumps(record,indent=2)+'\n')
    print([(r['requests'],r['remote_bytes']) for r in (old,new,resumed)])


if __name__=='__main__':
    main()
